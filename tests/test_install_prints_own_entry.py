# Copyright 2026 STARGA, Inc.
"""The install commands print mind-mem's own entry, never the rest of a client's file."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mind_mem import mm_cli
from mind_mem.hook_installer import AGENT_REGISTRY

AGENTS = ["claude-code", "codex", "openclaw", "opencode", "continue", "goose", "gemini", "zed", "aider", "vibe", "nanoclaw"]
TOKEN = "invented-token-of-another-server"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    home, path = tmp_path / "home", tmp_path / "ws"
    home.mkdir()
    path.mkdir()
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("PATH", str(tmp_path / "no-programs"))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(path))
    monkeypatch.setattr("mind_mem.client_paths.current_platform", lambda: "linux")
    monkeypatch.setattr("mind_mem.client_registry_schema.current_platform", lambda: "linux")
    return str(path)


def _seed(ws: str) -> list[Path]:
    server = {"command": "x", "env": {"API_TOKEN": TOKEN}}
    hook = {"hooks": [{"type": "command", "command": f"TOKEN={TOKEN} ./mine.sh"}]}
    docs = {
        "claude-code": ({"oauth": TOKEN, "hooks": {"Stop": [hook]}}, {"mcpServers": {"other": server}}),
        "openclaw": (None, {"channels": {"token": TOKEN}, "mcp": {"servers": {"other": server}}}),
        "nanoclaw": ({"channels": {"token": TOKEN}}, None),
        "opencode": (None, {"mcp": {"other": server}}),
        "continue": ({"models": [{"apiKey": TOKEN}]}, None),
        "gemini": ({"key": TOKEN}, {"mcpServers": {"other": server}}),
        "zed": (None, {"context_servers": {"other": server}}),
    }
    texts = {
        "codex": (f"api key: {TOKEN}\n", f'[mcp_servers.x]\ncommand = "x"\nenv = {{ K = "{TOKEN}" }}\n'),
        "vibe": (None, f'[[mcp_servers]]\nname = "x"\nenv = {{ K = "{TOKEN}" }}\n'),
        "continue": (None, f"mcpServers:\n  - name: x\n    env:\n      K: {TOKEN}\n"),
        "goose": (None, f"extensions:\n  x:\n    envs:\n      K: {TOKEN}\n"),
        "aider": (f"openai-api-key: {TOKEN}\n", None),
    }
    written = []
    for agent in AGENTS:
        spec = AGENT_REGISTRY[agent]
        hook_doc, mcp_doc = docs.get(agent, (None, None))
        hook_text, mcp_text = texts.get(agent, (None, None))
        for doc, text, hook_side in ((hook_doc, hook_text, True), (mcp_doc, mcp_text, False)):
            if doc is None and text is None:
                continue
            path = Path(spec.expand_path(ws) if hook_side else spec.expand_mcp_path(ws))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text if doc is None else json.dumps(doc), encoding="utf-8")
            written.append(path)
    return written


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    assert mm_cli.main(list(argv)) == 0
    captured = capsys.readouterr()
    return captured.out + captured.err


def test_no_install_command_prints_a_token_of_another_server(ws: str, capsys: pytest.CaptureFixture[str]) -> None:
    files = _seed(ws)
    named = [part for agent in AGENTS for part in ("--agent", agent)]
    for verb in (
        ["install-all", "--dry-run"],
        ["install-all", "--dry-run", "--force"],
        ["install-all"],
        ["install-all"],
        ["install-all", "--force"],
        ["uninstall-all", "--dry-run"],
        ["uninstall-all"],
        ["uninstall-all"],
    ):
        out = _run(capsys, *verb, *named)
        assert TOKEN not in out, f"mm {' '.join(verb)} printed the token"
        assert json.loads(out)["results"], "positive control: the command reports its work"
    for agent in AGENTS:
        for extra in (["--dry-run"], [], []):
            assert TOKEN not in _run(capsys, "install", agent, *extra), agent
    assert files and all(TOKEN in path.read_text(encoding="utf-8") for path in files), "positive control: the tokens are still there"


def test_a_dry_run_still_shows_what_mind_mem_would_write(ws: str, capsys: pytest.CaptureFixture[str]) -> None:
    _seed(ws)
    results = json.loads(_run(capsys, "install-all", "--dry-run", "--agent", "claude-code", "--agent", "codex"))["results"]
    shown = {(r["agent"], r["phase"]): r["content"] for r in results}
    assert "mm resume-on-start" in shown[("claude-code", "hook")]
    assert list(json.loads(shown[("claude-code", "mcp")])["mcpServers"]) == ["mind-mem"]
    assert shown[("codex", "mcp")].startswith("[mcp_servers.mind-mem]\n")
    assert shown[("codex", "hook")].startswith("# mind-mem")


def test_a_file_that_cannot_be_merged_is_not_printed(ws: str, capsys: pytest.CaptureFixture[str]) -> None:
    spec = AGENT_REGISTRY["claude-code"]
    for path in (Path(spec.expand_path(ws)), Path(spec.expand_mcp_path(ws))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'// {TOKEN}\n{{"k": "{TOKEN}"}}\n', encoding="utf-8")
    for verb in ("install-all", "uninstall-all"):
        out = _run(capsys, verb, "--agent", "claude-code")
        assert TOKEN not in out and "left untouched" in out
