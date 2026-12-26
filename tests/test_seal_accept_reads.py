# Copyright 2026 STARGA, Inc.
"""``mm seal`` says of a file only what it read, and names each path that it could not read."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from _sealed_ws import KEYS
from test_sealed_list import DECISIONS, IDS, TASKS, _ids, ws  # noqa: F401 - the fixture

from mind_mem.mm_cli import main as mm
from mind_mem.sealed_list import LIST

not_root = pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads every folder")


def _mm(*argv: str) -> int:
    try:
        return mm(list(argv))
    except SystemExit as exc:
        return int(exc.code or 0)


def test_a_key_folder_above_a_sealed_file_is_named_and_the_file_stays_listed(ws: Path, capsys) -> None:  # noqa: F811
    keys = ws / "tasks" / KEYS
    keys.mkdir()
    (keys / "salt").write_bytes(bytes(32))
    before = (ws / LIST).read_bytes()
    assert _mm("seal", "check") == 1 and "tasks/TASKS.md" in capsys.readouterr().out
    assert _mm("seal", "accept") == 1
    said = capsys.readouterr()
    assert "plain text" not in said.out and "tasks/TASKS.md" in said.err and f"tasks/{KEYS} away" in said.err
    assert (ws / LIST).read_bytes() == before


@not_root
@pytest.mark.parametrize("mode", [0o000, 0o644])
@pytest.mark.parametrize("action", ["check", "accept"])
def test_a_folder_that_cannot_be_read_is_a_refusal_with_its_name(ws: Path, capsys, action: str, mode: int) -> None:  # noqa: F811
    before, shut = (ws / LIST).read_bytes(), ws / "tasks"
    shut.chmod(mode)
    try:
        assert _mm("seal", action) == 1
    finally:
        shut.chmod(0o755)
    said = capsys.readouterr()
    assert "workspace_unreadable" in said.err and "tasks" in said.err and "plain text" not in said.out
    assert (ws / LIST).read_bytes() == before and _ids(ws) >= {IDS[DECISIONS], IDS[TASKS]}
