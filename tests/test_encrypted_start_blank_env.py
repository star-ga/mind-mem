# Copyright 2026 STARGA, Inc.
"""``mm lineage flag`` and ``mm wal-status`` take the workspace from the door, when ``MIND_MEM_WORKSPACE`` is blank.

The ``mm`` resolver reads a blank value as unset (the current folder). A body
that read the variable with a second rule would serve a folder named by the
blanks while the door started another one. Each case runs the verb in a child.
"""

from __future__ import annotations

import json
import os

import pytest
from _f6_sites import TOKEN, build
from _f6_sweep import call_child, cli_refusal, copy, fill, no_leak, snapshot
from test_encrypted_start_entry_sweep import ENTRIES

BLANK = "   "


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    return build(str(tmp_path_factory.mktemp("f6-blank-env")), "backend")


def _run(entry: str, ws: str, template: dict, tmp_path, cwd: str) -> tuple[dict, dict]:
    kind, target, argv = ENTRIES[entry]
    answer, seen = call_child(kind, target, [fill(a, ws, template["staged"]) for a in argv], ws, tmp_path, cwd=cwd)
    return json.loads(answer), seen


def _away(tmp_path) -> str:
    os.makedirs(tmp_path / "away")
    return str(tmp_path / "away")


@pytest.mark.parametrize("entry", ["sub:mm lineage flag", "sub:mm wal-status"])
def test_a_blank_variable_serves_the_workspace_that_the_door_started(template, tmp_path, monkeypatch, entry) -> None:
    ws = copy(template, "sealed", tmp_path, monkeypatch, None)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", BLANK)
    cwd = ws if entry == "sub:mm lineage flag" else _away(tmp_path)  # lineage flag has no root argument
    got, _seen = _run(entry, ws, template, tmp_path, cwd)
    assert got["rc"] == 0, got["err"][-400:]
    assert BLANK not in os.listdir(cwd), f"{entry} served a folder named by the blank value"  # Windows strips end spaces in a path
    assert not os.path.exists(os.path.join(cwd, ".mind-mem-keys")) or cwd == ws


@pytest.mark.parametrize("entry", ["sub:mm lineage flag", "sub:mm wal-status"])
def test_a_blank_variable_and_a_failed_start_refuse_for_the_workspace(template, tmp_path, monkeypatch, entry) -> None:
    ws = copy(template, "unsealed", tmp_path, monkeypatch, "backend:short-passphrase")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", BLANK)
    cwd = ws if entry == "sub:mm lineage flag" else _away(tmp_path)
    before = snapshot(ws)
    got, seen = _run(entry, ws, template, tmp_path, cwd)
    assert [f for _p, f in seen["opens"] if f != "<index>"] == [] and snapshot(ws) == before
    assert cli_refusal(json.dumps(got), "passphrase_too_short", os.path.realpath(ws)) is None, got["err"][-400:]
    assert no_leak(json.dumps(got), ws, TOKEN) is None and BLANK not in os.listdir(cwd)
