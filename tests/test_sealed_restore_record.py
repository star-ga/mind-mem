# Copyright 2026 STARGA, Inc.
"""The evidence record of a forced restore says the same for a sealed archive as for the same one in plain text.

The record counted the blocks of a sealed member as none, so it named every live block as withdrawn: a statement about
each decision of the workspace that was not true.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from _sealed_ws import GOOD, SEALED, backup, make, read, text
from test_restore_is_gated_at_the_seam import restore_rows

from mind_mem.backup_restore import restore_workspace
from mind_mem.encryption import EncryptionManager

NEWER = "\n[D-20260102-00{0}]\nDate: 2026-01-02\nStatus: active\nStatement: a later plank\n"


@pytest.fixture(params=[False, True], ids=["plain", "sealed"])
def sealed(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> bool:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    return request.param


def _make(root: Path, word: str, sealed: bool) -> Path:
    """The small workspace with no plain daily log: each block stands in a file that is sealed when *sealed* is set."""
    (make(root, word, sealed=sealed) / "memory" / "2026-01-01.md").unlink()
    return root


def _write(ws: Path, rel: str, data: bytes, sealed: bool) -> None:
    (ws / rel).write_bytes(data)
    if sealed:
        EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / rel))


def _record(ws: Path) -> dict[str, Any]:
    rows = restore_rows(str(ws))
    assert len(rows) == 1, rows
    return rows[0]["metadata"]


def test_the_archive_of_the_same_state_withdraws_nothing(tmp_path: Path, sealed: bool) -> None:
    ws = _make(tmp_path / "ws", "first", sealed)
    restore_workspace(str(ws), backup(ws), force=True)
    said = _record(ws)
    assert (said["reinstated_count"], said["withdrawn_count"], said["withdrawn_block_ids"]) == (1, 0, [])


def test_only_a_block_that_is_newer_than_the_archive_is_withdrawn(tmp_path: Path, sealed: bool) -> None:
    ws = _make(tmp_path / "ws", "first", sealed)
    archive = backup(ws)
    _write(ws, SEALED[0], text(SEALED[0], "second") + NEWER.format(1).encode(), sealed)
    restore_workspace(str(ws), archive, force=True)
    said = _record(ws)
    assert (said["reinstated_count"], said["withdrawn_block_ids"]) == (1, ["D-20260102-001"])
    assert read(ws, SEALED[0]) == text(SEALED[0], "first")


def test_a_restore_with_other_keys_counts_the_blocks_of_both(tmp_path: Path, sealed: bool) -> None:
    ws, other = _make(tmp_path / "ws", "first", sealed), _make(tmp_path / "other", "other", sealed)
    _write(ws, SEALED[1], NEWER.format(2).encode(), sealed)
    restore_workspace(str(ws), backup(other), force=True)
    said = _record(ws)
    assert (said["reinstated_count"], said["withdrawn_block_ids"]) == (1, ["D-20260102-002"])


@pytest.mark.parametrize("rel", ["decisions/DECISIONS.md", "tasks/TASKS.md", "memory/2026-01-01.md"])
def test_a_live_file_that_does_not_open_never_stops_a_forced_restore(tmp_path: Path, monkeypatch, rel: str) -> None:
    """The record cannot name the blocks of that file, so the reply names the file."""
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    ws = make(tmp_path / "ws", "first")
    if rel not in SEALED:
        EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / rel))
    archive, whole = backup(ws), (ws / rel).read_bytes()
    broken = whole[:60] + bytes([whole[60] ^ 1]) + whole[61:]
    (ws / rel).write_bytes(broken)
    got = restore_workspace(str(ws), archive, force=True)
    assert got["closed_here"] == [rel] and (Path(got["moved_aside"]) / rel).read_bytes() == broken
    assert read(ws, rel) == text(rel, "first") and _record(ws)["withdrawn_block_ids"] == []
