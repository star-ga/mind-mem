# Copyright 2026 STARGA, Inc.
"""The shell files of the package: the legacy validation engine refuses a failed start before its first read and write.

Each shell file that the package ships is an entry here or has a row with its
reason. The legacy engine (``validate.sh.pre-forwarder``) runs the one CLI door
through the interpreter after its ``mind-mem.json`` check: on a failed start it
exits non-zero with the ``ERROR:`` line and the cause, makes no report file,
prints no ``TOTAL:`` line and no token, and leaves the workspace bytes as they
were, through the forwarder (``MIND_MEM_VALIDATE_BASH=1 validate.sh``) and run
directly. The open hook of Python does not see a read by a shell tool, so bash
itself traces the run: on a failed start no command names a file of the
workspace past its config, and with the good passphrase the trace names them.
A write by a redirection is not in the trace: the bytes of the workspace show it.
"""

from __future__ import annotations

import os
import re
import shutil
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


needs_bash = pytest.mark.skipif(shutil.which("bash") is None or os.name == "nt", reason="needs bash on a POSIX host")


def _run(way: str, ws: str, cwd: str) -> tuple[subprocess.CompletedProcess, list[str]]:
    """One run with the trace of bash on (each bash takes it from ``SHELLOPTS``), and the traced commands that name a corpus path.

    A corpus path is a path under *ws* that is not its config; an assignment only spells a path.
    """
    argv, extra = WAYS[way](ws)
    env = {**os.environ, **extra, "SHELLOPTS": "xtrace"}
    # errors="replace": the trace of the bash of macOS (3.2) can cut a character of several bytes in two
    proc = subprocess.run(argv, env=env, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)  # noqa: S603
    traced = [line for line in proc.stderr.splitlines() if re.match(r"\++ ", line) and not re.match(r"\++ \w+=", line)]
    assert any("mind-mem.json" in line for line in traced), f"no trace of the engine: {proc.stderr[-400:]}"
    return proc, [line for line in traced if ws + "/" in line.replace(ws + "/mind-mem.json", "")]


def test_every_shell_file_of_the_package_is_an_entry_or_has_a_reason() -> None:
    shipped = sorted(n for n in os.listdir(PKG) if n.endswith(".sh") or ".sh." in n)
    assert shipped == sorted(SHELL_FILES)


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    return build(str(tmp_path_factory.mktemp("f6-shell")), "backend")


@needs_bash
@pytest.mark.parametrize("state", ["sealed", "unsealed"])
@pytest.mark.parametrize("case", SELECTION)
@pytest.mark.parametrize("way", sorted(WAYS))
def test_the_legacy_engine_refuses_a_failed_start_before_it_reads_or_writes(template, tmp_path, monkeypatch, way, case, state) -> None:
    ws = copy(template, state, tmp_path, monkeypatch, case)
    before = snapshot(ws)
    proc, touched = _run(way, ws, str(tmp_path))
    assert proc.returncode != 0 and touched == [], touched[:5]
    assert any(line.startswith("ERROR:") and f"cause: {cause_code(case)}" in line for line in proc.stderr.splitlines()), proc.stderr[-400:]
    assert "TOTAL:" not in proc.stdout and TOKEN not in proc.stdout + proc.stderr
    assert not os.path.exists(os.path.join(ws, "maintenance", "validation-report.txt")) or snapshot(ws) == before
    assert snapshot(ws) == before


@needs_bash
@pytest.mark.parametrize("way", sorted(WAYS))
def test_control_with_the_good_passphrase_the_trace_names_the_corpus_files(template, tmp_path, monkeypatch, way) -> None:
    ws = copy(template, "unsealed", tmp_path, monkeypatch, None)
    proc, touched = _run(way, ws, str(tmp_path))
    assert any("decisions/DECISIONS.md" in line for line in touched), proc.stderr[-400:]
    assert "TOTAL:" in proc.stdout
