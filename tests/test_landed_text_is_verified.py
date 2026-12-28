# Copyright 2026 STARGA, Inc.
"""The verifier compares the corpus with the text that each admitted write left, and a rollback with the state that its apply sealed.

Each case changes one thing after a governed write, by hand or in an archive,
and asserts that the change is found. Each legitimate path (a second governed
write, a delete, a rollback, a failed apply, a restore, a compaction, a killed
apply that had committed) is a control: the verifier stays green after it.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tarfile
from typing import Any

import pytest
from test_apply_rollback_rows import _propose_mode, _stage
from test_undo_journal_crash_points import CHILD, _env

from mind_mem import apply_engine
from mind_mem.apply_engine import apply_proposal, rollback
from mind_mem.backup_restore import backup_workspace, restore_workspace
from mind_mem.block_create import create_block
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init
from mind_mem.storage import get_block_store
from mind_mem.verify_cli import EXIT_OK, EXIT_TEXT, verify_workspace

OLD, OTHER = "D-20261201-001", "D-20261201-002"
CORPUS = os.path.join("decisions", "DECISIONS.md")


@pytest.fixture
def ws(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    _propose_mode(path)
    for bid, statement in ((OLD, "The alpha service uses plan 1."), (OTHER, "The bravo service uses plan 2.")):
        _write(path, bid, statement)
    return path


def _write(path: str, bid: str, statement: str) -> None:
    fields = {"Date": "2026-12-01", "Status": "active", "Type": "decision", "Scope": "global", "Rationale": "seed", "Supersedes": "none"}
    with get_gate(path).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
        create_block(get_block_store(path), {"_id": bid, "Statement": statement, **fields, "Tags": "seed", "Sources": ["seed"]})


def _apply(path: str) -> tuple[str, str]:
    pid, new_id = _stage(path, OLD, "alpha")
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_proposal(path, pid)
    assert ok, message
    return os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].split(";")[0].strip())), new_id


def _text(path: str) -> str:
    with open(os.path.join(path, CORPUS), encoding="utf-8") as handle:
        return handle.read()


def _edit(path: str, old: str, new: str) -> None:
    text = _text(path)
    assert old in text, "positive control: the text to change is not there"
    with open(os.path.join(path, CORPUS), "w", encoding="utf-8") as handle:
        handle.write(text.replace(old, new))


def _row(path: str) -> dict[str, Any]:
    return verify_workspace(path).details["landed_text"]


def _green(path: str) -> None:
    report = verify_workspace(path)
    assert report.ok, report.messages
    assert report.details["landed_text"]["compared"] > 0, "nothing was compared"


def test_a_changed_statement_of_an_approved_decision_is_found(ws: str) -> None:
    _apply(ws)
    _green(ws)
    _edit(ws, "now uses plan nine", "now uses plan ten")
    report = verify_workspace(ws)
    assert not report.ok and report.exit_code == EXIT_TEXT
    assert _row(ws)["changed"] == 1 and _row(ws)["missing"] == 0


def test_a_record_that_was_cut_from_the_file_is_found(ws: str) -> None:
    _snap, new_id = _apply(ws)
    text = _text(ws)
    at = text.index(f"[{new_id}]")
    with open(os.path.join(ws, CORPUS), "w", encoding="utf-8") as handle:
        handle.write(text[:at])
    assert not verify_workspace(ws).ok and _row(ws)["missing"] == 1


def test_a_second_text_under_an_approved_id_is_found(ws: str) -> None:
    for where in (CORPUS, os.path.join("tasks", "TASKS.md")):
        with open(os.path.join(ws, where), encoding="utf-8") as handle:
            before = handle.read()
        with open(os.path.join(ws, where), "a", encoding="utf-8") as handle:
            handle.write(f"\n[{OTHER}]\nStatement: Another text under this id.\nStatus: active\n")
        assert not verify_workspace(ws).ok and _row(ws)["changed"] == 1, where
        with open(os.path.join(ws, where), "w", encoding="utf-8") as handle:
            handle.write(before)
    _green(ws)


def test_spaces_at_a_line_end_and_a_separator_are_no_change(ws: str) -> None:
    _edit(ws, "The bravo service uses plan 2.", "The bravo service uses plan 2.  ")
    _green(ws)


def test_every_governed_way_to_change_a_record_stays_green(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    snap, new_id = _apply(ws)
    _green(ws)
    with contextlib.redirect_stdout(io.StringIO()):
        assert rollback(ws, snap, reason="test of the rollback")
    _green(ws)
    assert get_block_store(ws).get_by_id(new_id) is None
    with get_gate(ws).admit_delete(OTHER, rationale="test of the delete", actor="test"):
        assert get_block_store(ws).delete_block(OTHER)
    _green(ws)
    _write(ws, OTHER, "The bravo service is back.")
    _green(ws)


def test_a_failed_apply_that_was_undone_stays_green(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    real, calls = apply_engine.check_preconditions, []

    def post_check_fails(path: str) -> tuple[bool, list[str]]:
        calls.append(path)
        return real(path) if len(calls) == 1 else (False, ["FAIL: planted post-check failure"])

    monkeypatch.setattr(apply_engine, "check_preconditions", post_check_fails)
    pid, new_id = _stage(ws, OLD, "alpha")
    with contextlib.redirect_stdout(io.StringIO()):
        assert not apply_proposal(ws, pid)[0]
    assert get_block_store(ws).get_by_id(new_id) is None
    _green(ws)


@pytest.mark.parametrize("point", ["between_ops", "after_status"])
def test_a_killed_apply_is_recorded_when_it_is_settled(ws: str, point: str) -> None:
    from mind_mem.wal_resolve import wal_replay

    pid, new_id = _stage(ws, OLD, "alpha")
    child = subprocess.run([sys.executable, CHILD, ws, point, pid, "apply"], env=_env(), capture_output=True, encoding="utf-8", timeout=120)
    assert child.returncode == 17, child.stderr[-2000:]
    assert wal_replay(ws)[0]
    assert (get_block_store(ws).get_by_id(new_id) is None) is (point == "between_ops")
    row = _row(ws)
    assert (row["changed"], row["missing"], row["altered_states"]) == (0, 0, 0), row
    _edit(ws, "The alpha service uses plan 1.", "The alpha service uses plan 7.")
    assert _row(ws)["changed"] == 1


def _sealed(ws: str, snap: str) -> str:
    return os.path.join(ws, "intelligence", "applied", snap, "APPLIED_STATE.json")


def test_a_rollback_refuses_a_sealed_state_that_was_changed(ws: str) -> None:
    snap, _new_id = _apply(ws)
    with open(_sealed(ws, snap), encoding="utf-8") as handle:
        text = handle.read()
    assert "uses plan 1." in text, "positive control"
    with open(_sealed(ws, snap), "w", encoding="utf-8") as handle:
        handle.write(text.replace("uses plan 1.", "uses plan 666."))
    before = _text(ws)
    report = verify_workspace(ws)
    assert not report.ok and report.exit_code == EXIT_TEXT and _row(ws)["altered_states"] == 1
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert not rollback(ws, snap, reason="test of the rollback")
    assert "changed after the apply" in out.getvalue() and _text(ws) == before


def test_a_rollback_of_an_apply_with_no_recorded_digest_still_runs(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """An apply of an older release named no digest: its rollback is not taken away."""
    from mind_mem import governance_gate

    monkeypatch.setattr(governance_gate, "text_metadata", lambda *_a: {})
    snap, _new_id = _apply(ws)
    monkeypatch.undo()
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    with contextlib.redirect_stdout(io.StringIO()):
        assert rollback(ws, snap, reason="test of the rollback")


def test_the_operator_admits_a_change_after_a_look(ws: str, capsys: pytest.CaptureFixture[str]) -> None:
    from mind_mem import mm_cli

    _edit(ws, "The bravo service uses plan 2.", "The bravo service uses plan 3.")
    capsys.readouterr()
    assert mm_cli.main(["anchor", ws]) == 0
    assert f"changed  {OTHER}" in capsys.readouterr().out
    assert not verify_workspace(ws).ok, "the listing alone admitted the change"
    assert mm_cli.main(["anchor", ws, "--apply"]) == 0
    assert not verify_workspace(ws).ok, "--apply admitted a changed record"
    assert mm_cli.main(["anchor", ws, "--accept-changed"]) == 0
    _green(ws)
    assert "uses plan 3." in _text(ws)


def test_the_operator_admits_a_removal_after_a_look(ws: str) -> None:
    from mind_mem import mm_cli

    text = _text(ws)
    with open(os.path.join(ws, CORPUS), "w", encoding="utf-8") as handle:
        handle.write(text[: text.index(f"[{OTHER}]")])
    assert _row(ws)["missing"] == 1
    assert mm_cli.main(["anchor", ws, "--accept-changed"]) == 0
    _green(ws)


def _changed_archive(source: str, target: str, old: bytes, new: bytes | None) -> None:
    changed = 0
    with tarfile.open(source) as src, tarfile.open(target, "w:gz") as dst:
        for info in src.getmembers():
            data = src.extractfile(info).read() if info.isfile() else b""
            if info.name == "decisions/DECISIONS.md":
                changed += data.count(old)
                if new is None:
                    continue
                data = data.replace(old, new)
                info.size = len(data)
            dst.addfile(info, io.BytesIO(data) if info.isfile() else None)
    assert changed == 1, "positive control"


@pytest.mark.parametrize("new", [b"The bravo service uses plan 666.", None], ids=["changed", "gone"])
def test_a_changed_archive_is_refused_before_anything_is_written(ws: str, tmp_path: Any, new: bytes | None) -> None:
    from mind_mem.archive_members import ArchiveRefused

    good, bad = str(tmp_path / "good.tar.gz"), str(tmp_path / "bad.tar.gz")
    backup_workspace(ws, good)
    _changed_archive(good, bad, b"The bravo service uses plan 2.", new)
    before = _text(ws)
    with pytest.raises(ArchiveRefused, match="decisions/DECISIONS.md"):
        restore_workspace(ws, bad, force=True)
    assert _text(ws) == before
    assert restore_workspace(ws, good, force=True)["digests"] == "verified"
    _green(ws)


def test_a_restore_records_the_text_that_it_put_back(ws: str, tmp_path: Any) -> None:
    archive = str(tmp_path / "old.tar.gz")
    backup_workspace(ws, archive)
    _apply(ws)
    restore_workspace(ws, archive, force=True)
    _green(ws)
    _edit(ws, "The alpha service uses plan 1.", "The alpha service uses plan 7.")
    assert _row(ws)["changed"] == 1


def test_a_restore_that_skips_a_file_does_not_admit_the_change_in_it(ws: str, tmp_path: Any) -> None:
    archive = str(tmp_path / "old.tar.gz")
    backup_workspace(ws, archive)
    _edit(ws, "The bravo service uses plan 2.", "The bravo service uses plan 3.")
    restore_workspace(ws, archive)
    assert _row(ws)["changed"] == 1


def test_an_archive_of_an_older_release_still_restores(ws: str, tmp_path: Any) -> None:
    good, old = str(tmp_path / "good.tar.gz"), str(tmp_path / "old.tar.gz")
    backup_workspace(ws, good)
    with tarfile.open(good) as src, tarfile.open(old, "w:gz") as dst:
        for info in src.getmembers():
            if not info.name.endswith("backup-digests.json"):
                dst.addfile(info, src.extractfile(info) if info.isfile() else None)
    assert restore_workspace(ws, old, force=True)["digests"] == "absent"


def test_a_rewind_records_the_text_that_it_put_back(ws: str) -> None:
    snap_dir = apply_engine.create_snapshot(ws, "20261226-030303")
    _write(ws, "D-20261201-003", "The charlie service uses plan 3.")
    apply_engine.rewind_snapshot(ws, snap_dir)
    assert get_block_store(ws).get_by_id("D-20261201-003") is None
    _green(ws)


def test_an_archived_record_stays_green(ws: str) -> None:
    from mind_mem.compaction import archive_completed_blocks

    fields = {"Title": "an old task", "Status": "done", "Date": "2020-01-01", "Priority": "low"}
    with get_gate(ws).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
        create_block(get_block_store(ws), {"_id": "T-20200101-001", **fields})
    assert archive_completed_blocks(ws, 30)
    _green(ws)


def test_the_row_never_names_a_record(ws: str) -> None:
    _edit(ws, "The bravo service uses plan 2.", "The bravo service uses plan 3.")
    assert OTHER not in json.dumps(verify_workspace(ws).as_dict())


def test_a_workspace_with_no_recorded_text_is_counted_and_passes(ws: str, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import governance_gate

    monkeypatch.setattr(governance_gate, "text_metadata", lambda *_a: {})
    path = str(tmp_path / "older")
    os.makedirs(path)
    init(path)
    _write(path, OLD, "The alpha service uses plan 1.")
    report = verify_workspace(path)
    assert report.exit_code == EXIT_OK and report.details["landed_text"]["not_compared"] >= 1
