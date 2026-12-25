# Copyright 2026 STARGA, Inc.
"""``install.sh`` and ``uninstall.sh`` change a client file only through the one writer that parses, backs up and replaces."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import tomllib

ROOT = Path(__file__).resolve().parents[1]
CLIENTS = {
    "--codex": ".codex/config.toml",
    "--gemini": ".gemini/settings.json",
    "--cursor": ".cursor/mcp.json",
    "--zed": ".config/zed/settings.json",
    "--openclaw": ".openclaw/openclaw.json",
    "--claude-code": ".claude.json",
}
pytestmark = pytest.mark.skipif(os.name == "nt", reason="a program of this test is a shell script")


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """A home with an installed ``mind-mem-mcp`` and ``mm`` that run this checkout."""
    programs = tmp_path / "home" / ".local" / "bin"
    programs.mkdir(parents=True)
    for name, call in (("mind-mem-mcp", "exit 0"), ("mm", f'exec "{sys.executable}" -P -m mind_mem.mm_cli "$@"')):
        (programs / name).write_text(f"#!/bin/sh\n{call}\n", encoding="utf-8")
        (programs / name).chmod(0o755)
    return tmp_path / "home"


def _run(script: str, home: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MIND_MEM")}
    env["PATH"] = os.pathsep.join([str(home / ".local" / "bin"), os.path.dirname(sys.executable), env["PATH"]])
    env.update(HOME=str(home), PYTHONPATH=str(ROOT / "src"))
    done = subprocess.run(
        ["bash", str(ROOT / script), *args], env=env, cwd=home, capture_output=True, text=True, encoding="utf-8", timeout=300
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done


def _load(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    return tomllib.loads(text) if path.suffix == ".toml" else json.loads(text)


def _entry(doc: object) -> dict | None:
    """The ``mind-mem`` server entry, wherever the client keeps it."""
    if isinstance(doc, dict):
        if isinstance(found := doc.get("mind-mem"), dict) and "command" in found:
            return found
        return next((hit for hit in map(_entry, doc.values()) if hit), None)
    return None


@pytest.mark.parametrize("flag", sorted(CLIENTS))
def test_a_path_with_a_quote_gives_a_file_that_parses_and_a_backup(flag: str, home: Path) -> None:
    config = home / CLIENTS[flag]
    config.parent.mkdir(parents=True, exist_ok=True)
    before = "# mine\nmodel = 'x'\n" if config.suffix == ".toml" else '{"mine": 1}\n'
    config.write_text(before, encoding="utf-8")
    workspace = home / 'a "quoted" place'
    _run("install.sh", home, "--no-install", "--workspace", str(workspace), flag)
    entry = _entry(_load(config))
    assert entry is not None and str(workspace) in json.dumps(entry, ensure_ascii=False).replace('\\"', '"')
    assert str(home / ".local" / "bin" / "mind-mem-mcp") in json.dumps(entry)
    assert before in [p.read_text(encoding="utf-8") for p in config.parent.glob(config.name + ".bak-mind-mem-*")]


def test_a_file_with_comments_stays_and_the_other_clients_are_wired(home: Path) -> None:
    config = home / ".cursor" / "mcp.json"
    config.parent.mkdir()
    config.write_text("{ // mine\n}\n", encoding="utf-8")
    done = _run("install.sh", home, "--no-install", "--workspace", str(home / "ws"), "--cursor", "--codex")
    assert config.read_text(encoding="utf-8") == "{ // mine\n}\n"
    assert "left untouched" in done.stdout and "by hand" in done.stdout
    assert _entry(_load(home / ".codex" / "config.toml"))


def test_uninstall_gives_the_files_back(home: Path) -> None:
    settings = home / ".claude" / "settings.json"
    settings.parent.mkdir()
    settings.write_text('{"model" : "x"}\n', encoding="utf-8")
    _run("install.sh", home, "--no-install", "--workspace", str(home / "ws"), "--claude-code")
    assert "mm status" in settings.read_text(encoding="utf-8")
    _run("uninstall.sh", home, "--claude-code")
    assert settings.read_text(encoding="utf-8") == '{"model" : "x"}\n'
    assert not (home / ".claude.json").exists()


def test_the_installer_writes_no_client_file_itself() -> None:
    text = (ROOT / "install.sh").read_text(encoding="utf-8")
    assert not re.search(r"""open\([^)]*['"][wax]b?['"]|>>? *"\$(?:config|oc_config)\"""", text)
