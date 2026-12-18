# Copyright 2026 STARGA, Inc.
"""The shell files of the package: the legacy validation engine refuses a failed start before its first read and write.

Each shell file that the package ships is an entry here or has a row with its
reason. The legacy engine (``validate.sh.pre-forwarder``) runs the one CLI door
through the interpreter after its ``mind-mem.json`` check: on a failed start it
exits non-zero with the ``ERROR:`` line and the cause, makes no report file,
prints no ``TOTAL:`` line and no token, and leaves the workspace bytes as they
were, through the forwarder (``MIND_MEM_VALIDATE_BASH=1 validate.sh``) and run
directly. The open hook of Python does not see a read by a shell tool, so the
order is a text pin: the door line comes before the first read and first write.
"""

from __future__ import annotations

import os
import subprocess

import pytest
from _f6_sites import TOKEN, build
from _f6_sweep import SELECTION, cause_code, copy, snapshot

from mind_mem import __file__ as _pkg

PKG = os.path.dirname(os.path.realpath(_pkg))
LEGACY = os.path.join(PKG, "validate.sh.pre-forwarder")
#: Each shell file of the package: how the sweep runs it, or why it is not an entry.
SHELL_FILES: dict[str, str] = {
    "validate.sh": "entry: the forwarder, which runs the legacy engine with MIND_MEM_VALIDATE_BASH=1",
    "validate.sh.pre-forwarder": "entry: the legacy engine, run directly",
    "_task_status_literals.sh": "sourced constants of the legacy engine: no command, no workspace",
    "smoke_test.sh": "a self-test that makes its own temporary workspace and never takes one",
}
WAYS = {
    "forwarder": lambda ws: (["bash", os.path.join(PKG, "validate.sh"), ws], {"MIND_MEM_VALIDATE_BASH": "1"}),
    "direct": lambda ws: (["bash", LEGACY, ws], {}),
}


def test_every_shell_file_of_the_package_is_an_entry_or_has_a_reason() -> None:
    shipped = sorted(n for n in os.listdir(PKG) if n.endswith(".sh") or ".sh." in n)
    assert shipped == sorted(SHELL_FILES)


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    return build(str(tmp_path_factory.mktemp("f6-shell")), "backend")


@pytest.mark.parametrize("state", ["sealed", "unsealed"])
@pytest.mark.parametrize("case", SELECTION)
@pytest.mark.parametrize("way", sorted(WAYS))
def test_the_legacy_engine_refuses_a_failed_start_before_it_reads_or_writes(template, tmp_path, monkeypatch, way, case, state) -> None:
    ws = copy(template, state, tmp_path, monkeypatch, case)
    before = snapshot(ws)
    argv, extra = WAYS[way](ws)
    env = {**os.environ, **extra}
    proc = subprocess.run(argv, env=env, cwd=str(tmp_path), capture_output=True, text=True, encoding="utf-8", timeout=120)  # noqa: S603
    assert proc.returncode != 0
    assert any(line.startswith("ERROR:") and f"cause: {cause_code(case)}" in line for line in proc.stderr.splitlines()), proc.stderr[-400:]
    assert "TOTAL:" not in proc.stdout and TOKEN not in proc.stdout + proc.stderr
    assert not os.path.exists(os.path.join(ws, "maintenance", "validation-report.txt")) or snapshot(ws) == before
    assert snapshot(ws) == before


def test_the_door_line_is_before_the_first_read_and_the_first_write_of_the_engine() -> None:
    with open(LEGACY, encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    door = next(i for i, line in enumerate(lines) if "from mind_mem.storage.corpus_files import cli_door" in line)
    first_write = next(i for i, line in enumerate(lines) if 'cat > "$REPORT"' in line or 'mkdir -p "$REPORT_DIR"' in line)
    first_read = next(i for i, line in enumerate(lines) if "decisions/DECISIONS.md" in line and "for f in" in line)
    assert door < first_write and door < first_read
    assert lines[door + 2].strip().startswith("sys.exit(") and "|| exit 1" in lines[door + 4]
