# Copyright 2026 STARGA, Inc.
"""Each check of a proposal reads the text that the op writes, and a check of a file does not punish what was there before."""

from __future__ import annotations

import os
import tarfile
from pathlib import Path
from typing import Any

import pytest

from mind_mem import landed_text, write_ids
from mind_mem.apply_create import live_texts
from mind_mem.apply_text_ops import op_text
from mind_mem.contradiction_detector import _payload_blocks, _proposal_claims, check_proposal_contradictions

TEXT = "[D-20261226-901]\nDate: 2026-12-26\nStatus: active\nStatement: the text that lands\n"
COVER = "none here"


@pytest.mark.parametrize("name", ["append_block", "insert_after_block"])
def test_a_harmless_field_beside_the_patch_hides_nothing(name: str) -> None:
    op = {"op": name, "patch": TEXT, "new_block": COVER}
    assert op_text(op) == TEXT
    assert [block["Statement"] for block in _payload_blocks({"Ops": [op]})] == ["the text that lands"]


def test_a_supersede_reads_its_new_block_first() -> None:
    assert op_text({"op": "supersede_decision", "new_block": TEXT, "patch": COVER}) == TEXT
    assert op_text({"op": "supersede_decision", "patch": TEXT}) == TEXT and op_text({"op": "append_block"}) == ""


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        (None, ([], [])),
        ({"Status": "Active", "Date": "2026-12-26", "Statement": "The text  that lands"}, (["D-20261226-901"], [])),
        ({"Status": "active", "Date": "2026-12-26", "Statement": "another text"}, ([], ["D-20261226-901"])),
        ({"Status": "superseded", "Date": "2026-12-26", "Statement": "the text that lands"}, ([], [])),
    ],
    ids=["free id", "own text", "other text", "not served"],
)
def test_live_texts_tells_the_own_text_from_another(stored: dict[str, Any] | None, expected: tuple[list[str], list[str]]) -> None:
    class Store:
        def get_by_id(self, _bid: str) -> dict[str, Any] | None:
            return stored

    assert live_texts(Store(), {"Ops": [{"op": "append_block", "patch": TEXT}]}) == expected


def test_the_write_ids_of_a_file_are_read_one_time(monkeypatch: pytest.MonkeyPatch) -> None:
    reads: list[str] = []
    monkeypatch.setattr(write_ids, "sidecar_path", lambda path: path)
    monkeypatch.setattr(write_ids, "read", lambda path: reads.append(path) or {f"D-{n}": f"w{n}" for n in range(500)})
    noted = {f"D-{n}": ("digest", f"w{n}") for n in range(500)} | {"D-7": ("digest", "older"), "D-gone": ("", "")}
    kept = landed_text._still_ours("DECISIONS.md", noted)
    assert reads == ["DECISIONS.md"] and len(kept) == 500 and "D-7" not in kept and kept["D-gone"] == ""


@pytest.mark.skipif(os.name != "posix", reason="links")
def test_a_linked_member_in_the_target_is_blocked_and_the_rest_is_restored(tmp_path: Path) -> None:
    from mind_mem.backup_restore import backup_workspace, restore_workspace

    ws, target, outside = tmp_path / "ws", tmp_path / "target", tmp_path / "outside.md"
    for root in (ws, target):
        (root / "memory").mkdir(parents=True)
        (root / "decisions").mkdir()
    (ws / "memory" / "2026-12-26.md").write_text("a note\n", encoding="utf-8")
    (ws / "decisions" / "DECISIONS.md").write_text(TEXT, encoding="utf-8")
    archive = tmp_path / "b.tar.gz"
    backup_workspace(str(ws), str(archive))
    with tarfile.open(archive) as tar:
        assert any(name.endswith("2026-12-26.md") for name in tar.getnames()), "positive control"
    outside.write_text("mine", encoding="utf-8")
    (target / "memory" / "2026-12-26.md").symlink_to(outside)
    restore_workspace(str(target), str(archive), force=True)
    assert outside.read_text(encoding="utf-8") == "mine"
    assert "the text that lands" in (target / "decisions" / "DECISIONS.md").read_text(encoding="utf-8")


LIVE = "The billing service must use the plan nine tariff for every customer."
AGAINST = "The billing service must not use the plan nine tariff for every customer."
LONG = " ".join(f"unrelated{n} words{n} about{n} gardens{n}" for n in range(60))


@pytest.fixture
def corpus(tmp_path: Path) -> str:
    (tmp_path / "decisions").mkdir()
    (tmp_path / "decisions" / "DECISIONS.md").write_text(
        f"[D-20250101-001]\nDate: 2025-01-01\nStatus: active\nStatement: {LIVE}\n", encoding="utf-8"
    )
    return str(tmp_path)


def _record(bid: str, statement: str) -> str:
    return f"[{bid}]\nDate: 2026-12-26\nStatus: active\nStatement: {statement}\n"


@pytest.mark.parametrize(
    "proposal",
    [
        {"Ops": [{"op": "append_block", "patch": _record("D-20261226-901", AGAINST)}]},
        {"Statement": "innocent words", "Ops": [{"op": "append_block", "patch": _record("D-20261226-901", AGAINST)}]},
        {"Ops": [{"op": "append_block", "patch": _record("D-20261226-901", LONG) + "\n" + _record("D-20261226-902", AGAINST)}]},
        {"Ops": [{"op": "update_field", "target": "D-20250101-777", "field": "Statement", "value": AGAINST}]},
        {
            "Ops": [
                {"op": "update_field", "target": "D-20250101-001", "field": "Tags", "value": "billing"},
                {"op": "append_block", "patch": _record("D-20261226-901", AGAINST)},
            ]
        },
        {
            "Ops": [
                {"op": "update_field", "target": "D-20250101-001", "field": "Statement", "value": f"{LIVE} It was read again."},
                {"op": "append_block", "patch": _record("D-20261226-901", AGAINST)},
            ]
        },
    ],
    ids=["control", "unwritten field", "long record beside it", "changed field", "other field of the record", "same claim of the record"],
)
def test_no_other_text_hides_a_contradiction(corpus: str, proposal: dict[str, Any]) -> None:
    report = check_proposal_contradictions(corpus, proposal)
    assert report["has_contradictions"] and report["conflicts"][0]["block_id"] == "D-20250101-001", report["summary"]


def test_a_change_of_a_record_does_not_contradict_the_text_that_it_replaces(corpus: str) -> None:
    change = {"Ops": [{"op": "update_field", "target": "D-20250101-001", "field": "Statement", "value": AGAINST}]}
    assert _proposal_claims(change) == {AGAINST: frozenset({"D-20250101-001"})}
    assert not check_proposal_contradictions(corpus, change)["has_contradictions"]


def test_the_review_shows_a_field_that_no_op_writes(corpus: str) -> None:
    from mind_mem.review_queue import _build

    item = _build({"ProposalId": "P-1", "Type": "edit", "Statement": "innocent words", "_line": 3, "Ops": []}, "x.md")
    assert dict(item.extra) == {"Statement": "innocent words"} and item.to_dict()["other_fields"] == {"Statement": "innocent words"}


def _packed(tmp_path: Path, files: dict[str, str]) -> tuple[Path, Path]:
    from mind_mem.backup_restore import backup_workspace

    ws, archive = tmp_path / "ws", tmp_path / "b.tar.gz"
    for name, text in {"decisions/DECISIONS.md": TEXT, **files}.items():
        (ws / name).parent.mkdir(parents=True, exist_ok=True)
        (ws / name).write_text(text, encoding="utf-8")
    backup_workspace(str(ws), str(archive))
    target = tmp_path / "target"
    target.mkdir()
    return archive, target


@pytest.mark.parametrize("change", ["link", "other text"])
def test_a_corpus_file_that_was_exchanged_in_the_archive_is_refused(tmp_path: Path, change: str) -> None:
    import io

    from mind_mem.archive_members import ArchiveRefused
    from mind_mem.backup_restore import restore_workspace

    archive, target = _packed(tmp_path, {})
    other = tmp_path / "other.tar.gz"
    with tarfile.open(archive) as old, tarfile.open(other, "w:gz") as new:
        for info in old.getmembers():
            if info.name != "decisions/DECISIONS.md":
                new.addfile(info, old.extractfile(info) if info.isfile() else None)
                continue
            planted = tarfile.TarInfo(info.name)
            if change == "link":
                planted.type, planted.linkname = tarfile.SYMTYPE, "x"
            else:
                planted.size = 5
            new.addfile(planted, io.BytesIO(b"other"))
    with pytest.raises(ArchiveRefused, match="decisions/DECISIONS.md"):
        restore_workspace(str(target), str(other))
    assert not (target / "decisions").exists()


def test_a_file_that_a_restore_leaves_out_does_not_stop_it(tmp_path: Path) -> None:
    from mind_mem.backup_restore import restore_workspace

    archive, target = _packed(tmp_path, {"memory/sub/.mind-mem-aside/x.md": "x", "memory/2026-12-26.md": "a note\n"})
    with tarfile.open(archive) as tar:
        assert "memory/sub/.mind-mem-aside/x.md" in tar.getnames(), "positive control"
    reply = restore_workspace(str(target), str(archive))
    assert any(".mind-mem-aside" in name for name in reply["left_out"])
    assert (target / "memory" / "2026-12-26.md").exists() and not (target / "memory" / "sub" / ".mind-mem-aside").exists()


@pytest.mark.parametrize("sealed", [False, True], ids=["plain", "sealed copy"])
def test_an_id_that_was_doubled_before_the_apply_does_not_stop_its_rollback(
    tmp_path: Path, sealed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from mind_mem import record_undo, sealed_text

    live, copy = tmp_path / "decisions" / "D.md", tmp_path / "intelligence" / "applied" / "s1" / "decisions" / "D.md"
    for path in (live, copy):
        path.parent.mkdir(parents=True)
    double = "[D-1]\nStatement: one\n\n[D-1]\nStatement: two\n"
    live.write_text(double + "\n[D-2]\nStatement: a\n\n[D-2]\nStatement: b\n", encoding="utf-8")
    copy.write_text("MMENC" if sealed else double, encoding="utf-8")
    if sealed:
        monkeypatch.setattr(sealed_text, "text_of", lambda _path: double)
    journal: Any = SimpleNamespace(snap_id="s1", records={(str(live), "D-9"): None})
    assert record_undo._doubled_elsewhere(str(tmp_path), journal) == {"D-2": "duplicate_id"}
