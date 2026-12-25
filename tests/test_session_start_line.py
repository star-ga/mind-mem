# Copyright 2026 STARGA, Inc.
"""The line of the session-start hook holds typed values of the state file: a known mode, a date and a count."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
HOOK = ROOT / "hooks" / "session-start.sh"
HEAD = "SessionStart:compact mind-mem health:"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None or os.name == "nt", reason="needs bash on a POSIX host")


def _line(tmp_path: pathlib.Path, state: object) -> str:
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "intel-state.json").write_text(json.dumps(state), encoding="utf-8")
    env = {**os.environ, "MIND_MEM_WORKSPACE": str(tmp_path)}
    done = subprocess.run(["bash", str(HOOK)], env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0, done.stderr
    return done.stdout.rstrip("\n")


@pytest.mark.parametrize("scan", ["2026-09-02", "2026-09-02T10:11:12Z", "2026-09-02 10:11:12.123456+00:00", "2026-09-02T10:11:12"])
def test_typed_values_are_printed(tmp_path: pathlib.Path, scan: str) -> None:
    line = _line(tmp_path, {"governance_mode": "enforce", "last_scan": scan, "counters": {"contradictions_open": 12}})
    assert line == f"{HEAD} mode=enforce last_scan={scan} contradictions=12"


def test_a_new_workspace(tmp_path: pathlib.Path) -> None:
    state = json.loads((ROOT / "src" / "mind_mem" / "templates" / "intel-state.json").read_text(encoding="utf-8"))
    assert _line(tmp_path, state) == f"{HEAD} mode=detect_only last_scan=never contradictions=0"


@pytest.mark.parametrize(
    ("change", "end"),
    [
        ({"counters": {"contradictions_open": "0 and some free text"}}, "last_scan=2026-09-02 contradictions=unknown"),
        ({"counters": {"contradictions_open": True}}, "last_scan=2026-09-02 contradictions=unknown"),
        ({"counters": ["some free text"]}, "last_scan=2026-09-02 contradictions=unknown"),
        ({"last_scan": "2026-09-02\nsome free text"}, "last_scan=unknown contradictions=1"),
        ({"last_scan": "2026-09-02\n"}, "last_scan=unknown contradictions=1"),
        ({"last_scan": {"text": "some free text"}}, "last_scan=unknown contradictions=1"),
    ],
)
def test_text_in_a_typed_field_is_printed_as_unknown(tmp_path: pathlib.Path, change: dict, end: str) -> None:
    state = {"governance_mode": "propose", "last_scan": "2026-09-02", "counters": {"contradictions_open": 1}, **change}
    assert _line(tmp_path, state) == f"{HEAD} mode=propose {end}"


@pytest.mark.parametrize("field", ["governance_mode", "self_correcting_mode"])
def test_a_mode_that_is_not_known_is_printed_as_unknown(tmp_path: pathlib.Path, field: str) -> None:
    line = _line(tmp_path, {field: "some free text", "last_scan": "2026-09-02", "counters": {"contradictions_open": 1}})
    assert line == f"{HEAD} mode=unknown last_scan=2026-09-02 contradictions=1"


def test_a_state_that_is_no_object(tmp_path: pathlib.Path) -> None:
    assert _line(tmp_path, ["some free text"]) == f"{HEAD} mode=unknown last_scan=unknown contradictions=unknown"
