# Copyright 2026 STARGA, Inc.
"""The PYTHONPATH rule of each bash file holds when the real file runs.

``tests/test_shell_spawn_pin.py`` pins the text of the rule, and
``tests/test_shell_spawn.py`` runs the validate shim, the hooks and ``mm-run``.
This file runs the other five bash files for real: ``python3`` (and the
``--python`` of the bootstrap) is a stub that records the PYTHONPATH and the
argv of each child, tries to import a ``pip`` planted in the working folder,
and runs no ``-P`` child. With ``.``, ``rel`` or ``./rel`` first on PYTHONPATH,
each child must get only absolute entries and must import nothing planted.
The control runs a copy with ``PYTHONPATH=".:$PYTHONPATH"`` right after the
rule line and sees the relative entry. No test reaches the network.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

import pytest

from mind_mem.init_workspace import init

ROOT = pathlib.Path(__file__).resolve().parent.parent
RULE = (
    r"""PYTHONPATH="$(printf '%s' "${PYTHONPATH:-}" | awk 'BEGIN { RS = ":" } /^\// { printf "%s%s", s, $0; s = ":" }')";"""
    " export PYTHONPATH"
)
#: Each bash file -> its arguments ({ws}: an initialised workspace, {new}: a new folder, {py}: the stub).
SITES = {
    "src/mind_mem/smoke_test.sh": [],
    "src/mind_mem/validate.sh.pre-forwarder": ["{ws}"],
    "install.sh": ["--no-install", "--claude-code", "--workspace", "{new}"],
    "uninstall.sh": ["--dry-run", "--claude-code"],
    "install-bootstrap.sh": ["--python", "{py}", "--workspace", "{new}", "--skip-client-hooks"],
}

pytestmark = pytest.mark.skipif(shutil.which("bash") is None or os.name == "nt", reason="needs bash on a POSIX host")


def _stub(bindir: pathlib.Path, record: pathlib.Path) -> pathlib.Path:
    """A ``python3``, ``python`` and ``mind-mem-mcp`` that record each call (two args, first line); a ``-P`` child runs nothing."""
    bindir.mkdir(parents=True)
    real = sys.executable
    body = (
        "#!/bin/sh\n"
        f'printf \'%s\\t%s %s\\n\' "${{PYTHONPATH-}}" "$1" "$(printf \'%s\' "${{2-}}" | head -n 1)" >> \'{record}\'\n'
        f"'{real}' -P -c 'import pip' >/dev/null 2>&1\n"
        'case "$1" in -P) exit 0 ;; esac\n'
        f"exec '{real}' \"$@\"\n"
    )
    for name in ("python3", "python"):
        (bindir / name).write_text(body, encoding="utf-8")
        (bindir / name).chmod(0o755)
    (bindir / "mind-mem-mcp").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (bindir / "mind-mem-mcp").chmod(0o755)
    return bindir / "python3"


def _plant(folder: pathlib.Path, marker: pathlib.Path) -> None:
    (folder / "pip").mkdir(parents=True)
    (folder / "pip" / "__init__.py").write_text(f"open({str(marker)!r}, 'a').write('planted pip\\n')\n", encoding="utf-8")


def _run(script: pathlib.Path, site: str, tmp_path: pathlib.Path, lead: str) -> tuple[list[list[str]], pathlib.Path, str]:
    """Run *script* (the file of *site*, or a copy) with the arguments of *site* from a folder with a planted ``pip``.

    Returns the records of the stub, the marker of the planted ``pip`` (also in ``rel/``) and the output.
    """
    record, marker, project = tmp_path / "record.tsv", tmp_path / "PWNED", tmp_path / "project"
    py = _stub(tmp_path / "bin", record)
    _plant(project, marker)
    _plant(project / "rel", marker)
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    (home / ".claude" / "mcp.json").write_text('{"mcpServers": {"mind-mem": {}}}', encoding="utf-8")
    ws = tmp_path / "ws"
    init(str(ws))
    args = [a.format(ws=ws, new=tmp_path / "new-ws", py=py) for a in SITES[site]]
    rest = [e for e in os.environ.get("PYTHONPATH", "").split(os.pathsep) if os.path.isabs(e) and not os.path.isdir(os.path.join(e, "pip"))]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "MIND_MEM_", "VIRTUAL_ENV"))}
    env.update(
        PATH=f"{py.parent}{os.pathsep}/usr/bin{os.pathsep}/bin",
        HOME=str(home),
        PYTHONPATH=os.pathsep.join([lead, *rest]),
        MIND_MEM_VALIDATE_BASH="1",
        PYTHONNOUSERSITE="1",
    )
    done = subprocess.run(["bash", str(script), *args], cwd=project, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)
    lines = record.read_text(encoding="utf-8").splitlines() if record.exists() else []
    return [line.split("\t", 1) for line in lines], marker, done.stdout + done.stderr


@pytest.mark.parametrize("lead", [".", "rel", "./rel"])
@pytest.mark.parametrize("rel", list(SITES))
def test_a_child_gets_only_absolute_pythonpath_entries(rel: str, lead: str, tmp_path: pathlib.Path) -> None:
    calls, marker, out = _run(ROOT / rel, rel, tmp_path, lead)
    assert any(argv.startswith("-P ") for _, argv in calls), f"no child was reached:\n{out}"
    for pythonpath, argv in calls:
        assert all(os.path.isabs(e) for e in pythonpath.split(os.pathsep) if pythonpath), (pythonpath, argv)
    assert not marker.exists(), marker.read_text(encoding="utf-8")


@pytest.mark.parametrize("rel", list(SITES))
def test_control_a_relative_entry_after_the_rule_reaches_the_child(rel: str, tmp_path: pathlib.Path) -> None:
    src = ROOT / rel
    text = src.read_text(encoding="utf-8")
    line = next(x for x in text.splitlines() if x.startswith(RULE))
    copy = tmp_path / "ctl" / src.name
    copy.parent.mkdir()
    copy.write_text(text.replace(line, line + '\nPYTHONPATH=".:$PYTHONPATH"', 1), encoding="utf-8")
    for sibling in src.parent.glob("_*.sh"):  # what the copy sources from its own folder
        shutil.copy(sibling, copy.parent / sibling.name)
    calls, marker, out = _run(copy, rel, tmp_path, "rel")
    assert any("." in pythonpath.split(os.pathsep) for pythonpath, argv in calls if argv.startswith("-P ")), out
    assert "planted pip" in marker.read_text(encoding="utf-8")
