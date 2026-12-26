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
from mind_mem.contradiction_detector import _payload_blocks

TEXT = "[D-20261226-901]\nDate: 2026-12-26\nStatus: active\nStatement: the text that lands\n"
COVER = "none here"


@pytest.mark.parametrize("name", ["append_block", "insert_after_block"])
def test_a_harmless_field_beside_the_patch_hides_nothing(name: str) -> None:
    op = {"op": name, "patch": TEXT, "new_block": COVER}
    assert op_text(op) == TEXT
    assert [block["Statement"] for block in _payload_blocks({"Ops": [op]})] == ["the text that lands"]


def test_a_supersede_reads_its_new_block_first() -> None:
    assert op_text({"op": "supersede_decision", "new_block": TEXT, "patch": COVER}) == TEXT
    assert op_text({"op": "supersede_decision", "patch": TEXT}) == TEXT and op_text({"op": "append_block", "patch": ["x"]}) == ""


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
