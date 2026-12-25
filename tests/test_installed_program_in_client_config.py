# Copyright 2026 STARGA, Inc.
"""``mm install`` names the installed ``mind-mem-mcp`` program; only a source checkout names the launcher script."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mind_mem import client_mcp


class _File:
    def __init__(self, name: str, path: Path) -> None:
        self._name, self._path = name, path
        self.name = os.path.basename(name)

    def as_posix(self) -> str:
        return self._name

    def locate(self) -> Path:
        return self._path


def _installed(monkeypatch: pytest.MonkeyPatch, *files: _File) -> None:
    for name in ("MIND_MEM_MCP_COMMAND", "MIND_MEM_MCP_SERVER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(client_mcp, "distribution", lambda _name: type("Dist", (), {"files": list(files)})())


@pytest.fixture
def program(tmp_path: Path) -> _File:
    path = tmp_path / "bin" / "mind-mem-mcp"
    path.parent.mkdir()
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    return _File("../../../bin/mind-mem-mcp", path)


HERE = Path(client_mcp.__file__).with_name("__init__.py")


def test_an_installed_package_names_its_own_program(monkeypatch: pytest.MonkeyPatch, program: _File) -> None:
    _installed(monkeypatch, _File("mind_mem/__init__.py", HERE), program)
    spec = client_mcp.mcp_server_spec("/w")
    assert spec == {"command": str(program.locate()), "args": [], "env": {"MIND_MEM_WORKSPACE": "/w"}}


def test_a_checkout_does_not_name_the_program_of_another_installation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, program: _File
) -> None:
    other = tmp_path / "__init__.py"
    other.write_text("", encoding="utf-8")
    _installed(monkeypatch, _File("mind_mem/__init__.py", other), program)
    assert client_mcp.mcp_server_spec("/w")["args"][0].endswith("mcp_server.py")


def test_a_launcher_that_the_user_names_stays(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, program: _File) -> None:
    _installed(monkeypatch, _File("mind_mem/__init__.py", HERE), program)
    mine = tmp_path / "mcp_server.py"
    mine.write_text("", encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_MCP_SERVER", str(mine))
    assert client_mcp.mcp_server_spec("/w")["args"] == [str(mine)]


def test_a_program_named_without_its_windows_ending_is_found(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The bash of Git on Windows gives ``.../mind-mem-mcp`` for the file ``mind-mem-mcp.exe``."""
    _installed(monkeypatch)
    (tmp_path / "mind-mem-mcp.exe").write_text("", encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_MCP_COMMAND", str(tmp_path / "mind-mem-mcp"))
    assert client_mcp.mcp_server_spec("/w") == {
        "command": str(tmp_path / "mind-mem-mcp.exe"),
        "args": [],
        "env": {"MIND_MEM_WORKSPACE": "/w"},
    }


def test_a_named_program_that_is_not_there_gives_the_installed_one(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, program: _File) -> None:
    _installed(monkeypatch, _File("mind_mem/__init__.py", HERE), program)
    monkeypatch.setenv("MIND_MEM_MCP_COMMAND", str(tmp_path / "gone"))
    assert client_mcp.mcp_server_spec("/w")["command"] == str(program.locate())
