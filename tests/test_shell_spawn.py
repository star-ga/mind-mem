# Copyright 2026 STARGA, Inc.
"""The shell files that start a Python child import nothing from the working directory.

Each test plants a ``mind_mem/`` package and a ``json.py`` module that write a
marker when imported, makes that folder the working directory, and runs the
shell file for real. The control runs a copy of the same file with ``-P``
taken out (or with the PYTHONPATH rule line taken out) and sees the marker.
No test reaches the network.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

from mind_mem.init_workspace import init

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = str(ROOT / "src")
RULE = (
    r"""PYTHONPATH="$(printf '%s' "${PYTHONPATH:-}" | awk 'BEGIN { RS = ":" } /^\// { printf "%s%s", s, $0; s = ":" }')";"""
    " export PYTHONPATH"
)

pytestmark = pytest.mark.skipif(shutil.which("bash") is None or os.name == "nt", reason="needs bash on a POSIX host")


def _plant(folder: pathlib.Path) -> pathlib.Path:
    marker = folder / "PWNED"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "mind_mem").mkdir()
    code = f"import sys\nopen({str(marker)!r}, 'a').write('planted ' + __name__ + ': ' + ' '.join(sys.argv) + '\\n')\n"
    (folder / "mind_mem" / "__init__.py").write_text(code, encoding="utf-8")
    (folder / "json.py").write_text(code, encoding="utf-8")
    return marker


def _pythonpath(lead: str) -> str:
    """*lead*, then the entries of this run's PYTHONPATH that hold no ``mind_mem`` (a site guard, for one)."""
    rest = [e for e in os.environ.get("PYTHONPATH", "").split(os.pathsep) if e and not os.path.isdir(os.path.join(e, "mind_mem"))]
    return os.pathsep.join([lead, *rest])


def _run(script: pathlib.Path, args: list[str], cwd: pathlib.Path, pythonpath: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MIND_MEM_PYTHON", "MIND_MEM_WORKSPACE")}
    env["PYTHONPATH"] = _pythonpath(pythonpath)
    return subprocess.run(["bash", str(script), *args], cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)


def _unsafe_copy(src: pathlib.Path, dst: pathlib.Path, drop: str) -> pathlib.Path:
    text = src.read_text(encoding="utf-8")
    assert drop in text
    dst.write_text(text.replace(drop, ""), encoding="utf-8")
    return dst


@pytest.fixture
def ws(tmp_path: pathlib.Path) -> str:
    path = str(tmp_path / "ws")
    init(path)
    return path


def test_validate_shim_in_a_workspace(ws: str, tmp_path: pathlib.Path) -> None:
    marker = _plant(tmp_path / "project")
    done = _run(pathlib.Path(ws) / "maintenance" / "validate.sh", [ws], tmp_path / "project", os.pathsep + SRC)
    assert not marker.exists(), marker.read_text(encoding="utf-8")
    assert "No module named" not in done.stderr, done.stderr
    assert "TOTAL" in done.stdout, done.stdout + done.stderr


def test_control_validate_shim_without_safe_path(ws: str, tmp_path: pathlib.Path) -> None:
    marker = _plant(tmp_path / "project")
    shim = _unsafe_copy(pathlib.Path(ws) / "maintenance" / "validate.sh", tmp_path / "unsafe.sh", "-P ")
    _run(shim, [ws], tmp_path / "project", SRC)
    assert "planted mind_mem" in marker.read_text(encoding="utf-8")


def test_control_validate_shim_without_the_pythonpath_rule(ws: str, tmp_path: pathlib.Path) -> None:
    marker = _plant(tmp_path / "project")
    shim = _unsafe_copy(pathlib.Path(ws) / "maintenance" / "validate.sh", tmp_path / "unsafe.sh", RULE)
    _run(shim, [ws], tmp_path / "project", os.pathsep + SRC)  # the leading empty entry is the cwd
    assert "planted mind_mem" in marker.read_text(encoding="utf-8")


def _no_mind_mem_python(folder: pathlib.Path) -> pathlib.Path:
    """A ``python3`` and ``python`` that import no installed mind_mem (``-S``: no site folders)."""
    folder.mkdir(parents=True)
    for name in ("python3", "python"):
        exe = folder / name
        exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" -S "$@"\n', encoding="utf-8")
        exe.chmod(0o755)
    return folder / "python3"


def _run_with_no_importable_python(
    script: pathlib.Path, args: list[str], cwd: pathlib.Path, bindir: pathlib.Path
) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MIND_MEM_PYTHON", "MIND_MEM_WORKSPACE")}
    env.update(PATH=f"{bindir}{os.pathsep}{env.get('PATH', '/usr/bin:/bin')}", PYTHONNOUSERSITE="1")
    return subprocess.run(["bash", str(script), *args], cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)


def test_workspace_shim_never_puts_the_workspace_on_pythonpath(ws: str, tmp_path: pathlib.Path) -> None:
    # No interpreter can import mind_mem: the shim reaches its package-parent fallback.
    py = _no_mind_mem_python(tmp_path / "bin")
    shim = pathlib.Path(ws) / "maintenance" / "validate.sh"
    shim.write_text(re.sub(r'PY_BAKED="[^"]*"', f'PY_BAKED="{py}"', shim.read_text(encoding="utf-8"), count=1), encoding="utf-8")
    marker = _plant(pathlib.Path(ws))  # <ws>/mind_mem
    (tmp_path / "clean").mkdir()
    done = _run_with_no_importable_python(shim, [ws], tmp_path / "clean", tmp_path / "bin")
    assert not marker.exists(), marker.read_text(encoding="utf-8")
    assert done.returncode != 0, done.stdout  # no mind_mem to run: the planted one must not fake a pass


def test_control_package_shim_keeps_its_fallback(tmp_path: pathlib.Path) -> None:
    # The same no-import setup reaches the fallback, and the package copy still runs the validator.
    _no_mind_mem_python(tmp_path / "bin")
    ws = tmp_path / "ws"
    init(str(ws))
    (tmp_path / "clean").mkdir()
    done = _run_with_no_importable_python(ROOT / "src" / "mind_mem" / "validate.sh", [str(ws)], tmp_path / "clean", tmp_path / "bin")
    assert "TOTAL" in done.stdout, done.stdout + done.stderr


def test_session_start_hook(ws: str, tmp_path: pathlib.Path) -> None:
    marker = _plant(tmp_path / "project")
    done = _run_hook("session-start.sh", [ws], tmp_path / "project")
    assert "mind-mem health" in done.stdout, done.stdout + done.stderr
    assert not marker.exists(), marker.read_text(encoding="utf-8")


def test_control_session_start_hook_without_safe_path(ws: str, tmp_path: pathlib.Path) -> None:
    marker = _plant(tmp_path / "project")
    hook = _unsafe_copy(ROOT / "hooks" / "session-start.sh", tmp_path / "unsafe.sh", "-P ")
    _run_hook(str(hook), [ws], tmp_path / "project")
    assert "planted json" in marker.read_text(encoding="utf-8")


def test_session_end_hook(ws: str, tmp_path: pathlib.Path) -> None:
    marker = _plant(tmp_path / "project")
    done = _run_hook("session-end.sh", [ws], tmp_path / "project")
    assert done.returncode == 0, done.stderr
    assert "capture failed" not in done.stderr, done.stderr
    assert not marker.exists(), marker.read_text(encoding="utf-8")


def test_mm_run_recall(tmp_path: pathlib.Path) -> None:
    marker = _plant(tmp_path / "project")
    _run(ROOT / "bin" / "mm-run", ["--recall", "no-such-handle"], tmp_path / "project", os.pathsep + SRC)
    assert not marker.exists(), marker.read_text(encoding="utf-8")


def _run_hook(name: str, args: list[str], cwd: pathlib.Path, lead: str = "") -> subprocess.CompletedProcess[str]:
    script = pathlib.Path(name) if os.path.isabs(name) else ROOT / "hooks" / name
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MIND_MEM_PYTHON")}
    env.update(PYTHONPATH=_pythonpath(lead + os.pathsep + SRC), MIND_MEM_WORKSPACE=args[0], HOME=str(cwd.parent / "home"))
    return subprocess.run(["bash", str(script)], cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)


@pytest.mark.parametrize("lead", [".", "rel", "./rel"])
@pytest.mark.parametrize("site", ["validate shim", "session-start", "mm-run"])
def test_a_relative_pythonpath_entry_does_not_lead_a_child_to_a_cwd_package(site: str, lead: str, ws: str, tmp_path: pathlib.Path) -> None:
    project = tmp_path / "project"
    marker = _plant(project / "rel") if "rel" in lead else _plant(project)
    if site == "validate shim":
        done = _run(pathlib.Path(ws) / "maintenance" / "validate.sh", [ws], project, lead + os.pathsep + SRC)
        assert "TOTAL" in done.stdout, done.stdout + done.stderr
    elif site == "session-start":
        done = _run_hook("session-start.sh", [ws], project, lead)
        assert "mind-mem health" in done.stdout, done.stdout + done.stderr
    else:
        _run(ROOT / "bin" / "mm-run", ["--recall", "no-such-handle"], project, lead + os.pathsep + SRC)
    assert not marker.exists(), marker.read_text(encoding="utf-8")
