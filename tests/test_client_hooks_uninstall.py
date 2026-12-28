# Copyright 2026 STARGA, Inc.
"""Install then uninstall gives each client file back, and an install keeps the user's own system text."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest

from mind_mem.hook_installer import AGENT_REGISTRY, install_all, uninstall_all

AGENTS = ["claude-code", "codex", "gemini", "openclaw", "continue", "zed", "cody", "aider", "copilot", "qodo"]
MINE = "Answer in short sentences."
#: What the user has before the install, by agent: odd spacing on purpose, since the exact bytes come back.
BEFORE = {
    "claude-code": '{"model" : "x", "hooks": {"Stop": [{"matcher": "", "hooks": [{"type": "command", "command": "say mm status"}]}]}}\n',
    "codex": "# My rules\n\nBe kind.\n\n",
    "gemini": f'{{"system_instruction" : "{MINE}"}}\n',
    "openclaw": '{"gateway" : {"port": 1}, "hooks": {"internal": {"enabled": true}}}\n',
    "continue": f'{{"systemMessage" : "{MINE}", "models": []}}\n',
    "zed": f'{{"assistant" : {{"default_system_message": "{MINE}"}}, "theme": "One"}}\n',
    "cody": '{"a" : 1}\n',
    "aider": "model: x\n",
    "copilot": "Use tabs.\n",
    "qodo": "Rule one.",
}
NOTES = {"gemini": ("system_instruction",), "continue": ("systemMessage",), "zed": ("assistant", "default_system_message")}


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    home, path = tmp_path / "home", tmp_path / "ws"
    home.mkdir()
    path.mkdir()
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("PATH", str(tmp_path / "no-programs"))
    monkeypatch.setattr("mind_mem.client_paths.current_platform", lambda: "linux")
    return str(path)


def _file(agent: str, ws: str) -> Path:
    return Path(AGENT_REGISTRY[agent].expand_path(ws))


def _write(agent: str, ws: str, text: str) -> Path:
    path = _file(agent, ws)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")
    return path


@pytest.mark.parametrize("agent", AGENTS)
def test_the_file_of_the_user_comes_back_byte_for_byte(agent: str, ws: str) -> None:
    path = _write(agent, ws, BEFORE[agent])
    install_all(ws, agents=[agent])
    assert path.read_text(encoding="utf-8") != BEFORE[agent], "the install wrote nothing: this test would see nothing"
    uninstall_all(ws, agents=[agent])
    assert path.read_bytes() == BEFORE[agent].encode()


@pytest.mark.parametrize("agent", AGENTS)
def test_a_file_that_the_install_made_is_gone(agent: str, ws: str) -> None:
    install_all(ws, agents=[agent])
    assert _file(agent, ws).exists()
    uninstall_all(ws, agents=[agent])
    assert not _file(agent, ws).exists()


@pytest.mark.parametrize("agent", sorted(NOTES))
def test_an_install_keeps_the_system_text_of_the_user(agent: str, ws: str) -> None:
    path = _write(agent, ws, BEFORE[agent])
    install_all(ws, agents=[agent])
    install_all(ws + "2", agents=[agent])  # another workspace: its note takes the place of the first one
    install_all(ws, agents=[agent])
    value = json.loads(path.read_text(encoding="utf-8"))
    for key in NOTES[agent]:
        value = value[key]
    assert value.startswith(MINE + "\n\nmind-mem workspace: ")
    assert value.count("mind-mem workspace: ") == 1


@pytest.mark.parametrize("agent", sorted(NOTES))
def test_a_text_that_an_earlier_version_replaced_comes_back(agent: str, ws: str) -> None:
    keys = NOTES[agent]
    install_all(ws, agents=[agent], include_mcp=False)
    path = _file(agent, ws)
    note_only = path.read_text(encoding="utf-8")
    path.with_name(path.name + ".bak-mind-mem-20260101-000000").write_text(BEFORE[agent], encoding="utf-8")
    path.write_text(json.dumps({**json.loads(note_only), "later": True}), encoding="utf-8")  # an edit after the install
    uninstall_all(ws, agents=[agent])
    value = json.loads(path.read_text(encoding="utf-8"))
    assert value["later"] is True
    for key in keys:
        value = value[key]
    assert value == MINE


def test_a_hook_of_the_user_in_the_same_entry_stays(ws: str) -> None:
    path = _write("claude-code", ws, "{}")
    install_all(ws, agents=["claude-code"])
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["hooks"]["Stop"][0]["hooks"].append({"type": "command", "command": "./mine.sh"})
    path.write_text(json.dumps(doc), encoding="utf-8")
    uninstall_all(ws, agents=["claude-code"])
    after = json.loads(path.read_text(encoding="utf-8"))
    assert after == {"hooks": {"Stop": [{"matcher": "", "hooks": [{"type": "command", "command": "./mine.sh"}]}]}}


def test_a_block_that_the_user_changed_stays_and_is_named(ws: str) -> None:
    install_all(ws, agents=["qodo"])
    path = _file("qodo", ws)
    path.write_text(path.read_text(encoding="utf-8").replace("Consult", "Always consult"), encoding="utf-8")
    before = path.read_bytes()
    [result] = uninstall_all(ws, agents=["qodo"])
    assert path.read_bytes() == before and "by hand" in result["hook"]["reason"]


def test_a_shared_instruction_file_stays_while_another_client_reads_it(ws: str, tmp_path: Path) -> None:
    (tmp_path / "home" / ".codex").mkdir()
    install_all(ws, agents=["codex", "copilot-cli"])
    [result] = uninstall_all(ws, agents=["copilot-cli"])
    assert _file("codex", ws).exists() and "codex" in result["hook"]["reason"]
    uninstall_all(ws, agents=["codex"])
    assert not _file("codex", ws).exists()


def test_a_dry_run_changes_nothing(ws: str) -> None:
    path = _write("claude-code", ws, BEFORE["claude-code"])
    install_all(ws, agents=["claude-code"])
    before = path.read_bytes()
    [result] = uninstall_all(ws, agents=["claude-code"], dry_run=True)
    assert result["hook"]["removed"] is True and path.read_bytes() == before


def test_an_entry_of_an_earlier_installer_is_updated_and_removed_but_never_made(ws: str, tmp_path: Path) -> None:
    former = tmp_path / "home" / ".claude" / "mcp.json"
    install_all(ws, agents=["claude-code"])
    assert not former.exists()
    former.write_text('{"mcpServers": {"mind-mem": {"command": "old"}, "other": {"command": "x"}}}', encoding="utf-8")
    install_all(ws, agents=["claude-code"])
    assert json.loads(former.read_text(encoding="utf-8"))["mcpServers"]["mind-mem"]["env"] == {"MIND_MEM_WORKSPACE": ws}
    uninstall_all(ws, agents=["claude-code"])
    assert json.loads(former.read_text(encoding="utf-8")) == {"mcpServers": {"other": {"command": "x"}}}


@pytest.mark.parametrize("folder", ["plain", "with space", "it's"])
def test_the_commands_that_name_their_workspace_are_removed(tmp_path: Path, folder: str) -> None:
    from mind_mem.client_hooks import _COMMAND

    ws = shlex.quote(str(tmp_path / folder))
    for verb in ("status", "resume-on-start"):
        assert _COMMAND.fullmatch(f"mm {verb} --workspace {ws}") and _COMMAND.fullmatch(f"mm {verb}")
    assert not _COMMAND.fullmatch(f"mm status --workspace {ws} && other")
    assert not _COMMAND.fullmatch("mm status; other")
