# Copyright 2026 STARGA, Inc.
"""Each repair hint for an empty recall index names a command that works on the workspace's backend.

``mm doctor --rebuild-cache`` acts on a block-store workspace only. On a
Markdown workspace the hints name the index builder's own command, and each
case below runs the named command and checks that the index is filled.
"""

from __future__ import annotations

import os
import re
import shlex
import sqlite3
import subprocess
import sys
import types
from typing import Any

import pytest
from _status_forms import new_workspace

from mind_mem import hybrid_recall, operator_text, sqlite_index
from mind_mem._recall_workspace import WorkspaceHealth, empty_workspace_warning
from mind_mem.doctor_cache import index_build_command
from mind_mem.module_spawn import child_env
from mind_mem.operator_text import index_build_hint
from mind_mem.sqlite_index import _db_path, build_index

CORPUS = "[D-20260101-001]\nStatus: active\nStatement: zebras note\n\n[D-20260101-002]\nStatus: active\nStatement: otters note\n\n"


def _fts_rows(ws: str) -> int:
    conn = sqlite3.connect(_db_path(ws))
    try:
        return int(conn.execute("SELECT count(*) FROM blocks_fts").fetchone()[0])
    finally:
        conn.close()


def _emptied_markdown_index(root: Any) -> str:
    """A Markdown workspace whose index has its root rows and an empty ``blocks_fts``."""
    ws = new_workspace(root, {"decisions/DECISIONS.md": CORPUS}, backend="sqlite")
    build_index(ws, incremental=False)
    assert _fts_rows(ws) >= 2  # control: the builder fills the FTS table
    conn = sqlite3.connect(_db_path(ws))
    try:
        conn.execute("DELETE FROM blocks_fts")
        conn.commit()
    finally:
        conn.close()
    return ws


def _argv(command: str) -> list[str]:
    """*command* as the shell of this platform splits it (a backslash is a plain character on Windows)."""
    return shlex.split(command) if os.name != "nt" else [arg.strip('"') for arg in shlex.split(command, posix=False)]


def _run_named_command(advice: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the command the advice names between backticks; it must be the index builder."""
    argv = _argv(re.findall(r"`([^`]+)`", advice)[-1])
    assert argv[:5] == [sys.executable, "-P", "-m", "mind_mem.sqlite_index", "build"], advice
    assert "--rebuild-cache" not in advice, advice
    monkeypatch.setattr("sys.argv", ["sqlite_index", *argv[4:]])
    sqlite_index.main()


def test_the_doctor_advice_on_markdown_fills_the_index(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from _doctor_store import doctor

    ws = _emptied_markdown_index(tmp_path / "w s")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.chdir(ws)
    rc, report, _out = doctor(monkeypatch, capsys)
    advice = next(a["fts_index_empty"]["advice"] for a in report["actions"] if "fts_index_empty" in a)
    assert rc == 1, report
    _run_named_command(advice, monkeypatch)
    assert _fts_rows(ws) >= 2
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (rc, report.get("fts_index_empty", False)) == (0, False), report


@pytest.mark.parametrize("root", ["ws", "w s"], ids=["plain-path", "path-with-a-space"])
def test_the_hybrid_degrade_advice_fills_the_index(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, root: str) -> None:
    ws = _emptied_markdown_index(tmp_path / root)
    logged: list[dict[str, Any]] = []

    class _Log:
        def __getattr__(self, _name: str) -> Any:
            return lambda event, **kw: logged.append({"event": event, **kw})

    monkeypatch.setattr(hybrid_recall, "_log", _Log())
    backend = hybrid_recall.HybridBackend(config={"vector_enabled": False})
    backend.search("zebras", ws, limit=5)
    advice = next(e["advice"] for e in logged if e["event"] == "hybrid_bm25_leg_degraded")
    _run_named_command(advice, monkeypatch)
    assert _fts_rows(ws) >= 2
    assert {h["_id"] for h in backend.search("zebras", ws, limit=5)} == {"D-20260101-001"}


@pytest.mark.parametrize(
    ("backend", "named"), [("markdown", index_build_hint(os.path.join(os.sep, "tmp", "ws"))), ("postgres", "mm doctor --rebuild-cache")]
)
def test_the_empty_workspace_hint_names_the_command_of_its_backend(backend: str, named: str) -> None:
    hint = empty_workspace_warning(WorkspaceHealth(os.path.join(os.sep, "tmp", "ws"), backend, configured=True, blocks=0))
    assert f"`{named}" in hint, hint
    assert ("--rebuild-cache" in hint) is (backend == "postgres"), hint


def test_the_empty_workspace_hint_commands_work_with_a_space_in_the_path(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _emptied_markdown_index(tmp_path / "w s")
    hint = empty_workspace_warning(WorkspaceHealth(ws, "markdown", configured=True, blocks=0))
    assert _argv(re.findall(r"`([^`]+)`", hint)[0]) == ["mind-mem-init", ws], hint
    _run_named_command(hint, monkeypatch)
    assert _fts_rows(ws) >= 2


@pytest.mark.parametrize(("platform", "quoted"), [("posix", "'{ws}'"), ("nt", '"{ws}"')])
def test_each_hint_quotes_the_path_for_the_running_platform(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, platform: str, quoted: str
) -> None:
    """POSIX quoting, or the ``cmd.exe`` quoting of ``subprocess.list2cmdline`` on Windows, at each hint."""
    ws = _emptied_markdown_index(tmp_path / "w s")
    monkeypatch.setattr(operator_text, "os", types.SimpleNamespace(name=platform))
    want = quoted.format(ws=ws)
    hint = empty_workspace_warning(WorkspaceHealth(ws, "markdown", configured=True, blocks=0))
    build = f"{operator_text.shell_quote(sys.executable)} -P -m mind_mem.sqlite_index build --full --workspace {want}"
    assert re.findall(r"`([^`]+)`", hint) == [f"mind-mem-init {want}", build], hint
    assert index_build_command(ws) == build
    logged: list[dict[str, Any]] = []

    class _Log:
        def __getattr__(self, _name: str) -> Any:
            return lambda event, **kw: logged.append(kw)

    monkeypatch.setattr(hybrid_recall, "_log", _Log())
    hybrid_recall.HybridBackend(config={"vector_enabled": False}).search("zebras", ws, limit=5)
    assert any(e.get("advice", "").endswith(f"`{build}`") for e in logged), logged


def test_the_hint_pasted_in_a_folder_with_a_mind_mem_package_runs_the_installed_one(tmp_path: Any) -> None:
    """The hint goes through the real shell of this platform; the ``mind_mem/`` of the working folder is not imported."""
    ws = _emptied_markdown_index(tmp_path / "w s")
    planted = tmp_path / "cwd" / "mind_mem"
    planted.mkdir(parents=True)
    (planted / "__init__.py").write_text("raise SystemExit('the planted package ran')\n", encoding="utf-8")
    hint = index_build_command(ws)

    def paste(command: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command, shell=True, cwd=planted.parent, env=child_env(), capture_output=True, text=True, encoding="utf-8", timeout=120
        )

    assert "the planted package ran" in paste(hint.replace(" -P ", " ")).stderr  # control: with no -P it runs
    done = paste(hint)
    assert (done.returncode, "planted" in done.stderr) == (0, False), done.stderr
    assert _fts_rows(ws) >= 2


def test_the_empty_workspace_hint_does_not_offer_a_percent_path_to_paste_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    ws = "C:\\%TEMP%\\ws"
    monkeypatch.setattr(operator_text, "os", types.SimpleNamespace(name="nt"))
    hint = empty_workspace_warning(WorkspaceHealth(ws, "markdown", configured=True, blocks=0))
    assert "`mind-mem-init <path> (type <path> by hand" in hint and "--workspace <path> (type <path> by hand" in hint, hint
    assert f"mind-mem-init {ws}" not in hint and f"--workspace {ws}" not in hint, hint
