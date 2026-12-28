# Copyright 2026 STARGA, Inc.
"""Beside mind-mem's own entry, install and uninstall change nothing: YAML lists, comments and joined commands stay."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest
import tomllib
import yaml  # type: ignore[import-untyped]

from mind_mem.hook_installer import AGENT_REGISTRY, _hook_path, install_all, install_config, uninstall_all


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    home, path = tmp_path / "home", tmp_path / "ws"
    home.mkdir()
    path.mkdir()
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("PATH", str(tmp_path / "no-programs"))
    monkeypatch.setattr("mind_mem.client_paths.current_platform", lambda: "linux")
    monkeypatch.setattr("mind_mem.client_registry_schema.current_platform", lambda: "linux")
    return str(path)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")
    return path


def _aider(ws: str) -> Path:
    return Path(AGENT_REGISTRY["aider"].expand_path(ws))


READS = {
    "block": "# top\nmodel: x\nread:\n  - CONVENTIONS.md  # style\n  # more below\n  - other.md\n\n# after the list\ndark-mode: true\n",
    "block-at-column-0": "read:\n- CONVENTIONS.md\n- other.md\nmodel: x\n",
    "flow": 'model: x\nread: ["CONVENTIONS.md", other.md]  # my files ]\n',
    "empty": "read: []\nmodel: x\n",
    "null": "read:\nmodel: x\n",
    "scalar": "read: CONVENTIONS.md  # style\nmodel: x\n",
    "absent": "model: x  # mine\n",
    "quoted-key": '"read": ["CONVENTIONS.md", other.md]\nmodel: x\n',
}


@pytest.mark.parametrize("shape", sorted(READS))
def test_the_read_list_and_the_comments_of_aider_stay(shape: str, ws: str) -> None:
    before = READS[shape]
    path = _write(_aider(ws), before)
    value = yaml.safe_load(before).get("read") or []
    value = [value] if isinstance(value, str) else value
    install_all(ws, agents=["aider"])
    install_all(ws, agents=["aider"], force=True)
    text = path.read_text(encoding="utf-8")
    assert yaml.safe_load(text)["read"] == [*value, f"{ws}/CLAUDE.md"], text
    assert len(re.findall(r"""^["']?read["']?:""", text, re.MULTILINE)) == 1
    assert all(line.split("#", 1)[1] in text for line in before.splitlines() if "#" in line)
    uninstall_all(ws, agents=["aider"])
    assert path.read_bytes() == before.encode()


@pytest.mark.parametrize("shape", sorted(READS))
def test_uninstall_takes_only_the_own_item_after_an_edit(shape: str, ws: str) -> None:
    path = _write(_aider(ws), READS[shape])
    install_all(ws, agents=["aider"])
    path.write_text(path.read_text(encoding="utf-8") + "# later\nauto-commits: false\n", encoding="utf-8")
    uninstall_all(ws, agents=["aider"])
    text = path.read_text(encoding="utf-8")
    doc, mine = yaml.safe_load(text), yaml.safe_load(READS[shape])
    had = mine.get("read") or []
    assert "# later" in text and doc["auto-commits"] is False and doc["model"] == "x" and f"{ws}/CLAUDE.md" not in text
    assert (doc.get("read") or []) == ([had] if isinstance(had, str) else had)


_NOT_ON_WINDOWS = pytest.mark.skipif(os.name == "nt", reason="Windows has no such folder name")


@pytest.mark.parametrize(
    "name",
    [pytest.param(name, marks=_NOT_ON_WINDOWS) for name in ('dq"x', "back\\slash", "new\nline")]
    + ["qu'ote", "hash # x", "a, b]", "emoji-\U0001f600", "del\x7fete"],
)
def test_every_workspace_name_is_written_as_valid_yaml(name: str, ws: str, tmp_path: Path) -> None:
    folder = tmp_path / name
    folder.mkdir()
    for before in ("model: x\n", "read:\n  - mine.md\n"):
        path = _write(_aider(str(folder)), before)
        install_config("aider", str(folder))
        assert yaml.safe_load(path.read_text(encoding="utf-8"))["read"][-1] == f"{folder}/CLAUDE.md"
        uninstall_all(str(folder), agents=["aider"])
        assert path.read_text(encoding="utf-8") == before


def test_force_moves_the_own_item_to_the_new_workspace(ws: str, tmp_path: Path) -> None:
    for before in ('read: ["mine.md"]\n', "read:\n  - mine.md\n", "model: x\n"):
        path = _write(_aider(ws), before)
        install_config("aider", ws)
        path.write_text(path.read_text(encoding="utf-8").replace(ws, "/old/place"), encoding="utf-8")
        install_config("aider", ws, force=True)
        read = yaml.safe_load(path.read_text(encoding="utf-8"))["read"]
        assert read[-1] == f"{ws}/CLAUDE.md" and not [item for item in read if item.startswith("/old/")], read


@pytest.mark.parametrize("before", ["read: [a.md,\n  b.md]\n", "{model: x}\n", "read: |\n  a.md\n", "a: [\n"])
def test_a_yaml_that_cannot_be_merged_stays_as_it_is(before: str, ws: str) -> None:
    path = _write(_aider(ws), before)
    result = install_config("aider", ws)
    assert path.read_text(encoding="utf-8") == before and result["written"] is False and "left untouched" in result["reason"]


NOTE = "# owner note: do not remove"
CODEX = f'\n{NOTE}\n\n[mcp_servers.prod]\ncommand = "p"\n'


def _codex(ws: str) -> Path:
    return Path(AGENT_REGISTRY["codex"].expand_mcp_path(ws))


def test_the_comment_above_the_next_codex_section_stays(ws: str, tmp_path: Path) -> None:
    path = _codex(ws)
    install_all(ws, agents=["codex"])
    path.write_text(path.read_text(encoding="utf-8") + CODEX, encoding="utf-8")
    install_all(ws + "-other", agents=["codex"])  # a stale section is replaced
    assert NOTE in path.read_text(encoding="utf-8")
    uninstall_all(ws, agents=["codex"])
    assert path.read_text(encoding="utf-8").strip() == CODEX.strip()


@pytest.mark.parametrize(
    "before",
    [
        'mcp_servers = { other = { command = "x" } }\n',
        'mcp_servers.other.command = "x"\n',
        '[mcp_servers]\nother = { command = "x" }\n',
        'note = """\n[mcp_servers.mind-mem]\ncommand = "mine"\n"""\n',
        "not toml [\n",
        '[[mcp_servers]]\nname = "other"\n',
        'mcp_servers = "x"\n',
        '\ufeffmodel = "x"\n',
        "limit = nan\n",
    ],
    ids=["inline", "dotted", "table", "text", "invalid", "list", "string", "mark", "nan"],
)
def test_a_codex_file_stays_valid_or_stays_as_it_is(before: str, ws: str) -> None:
    path = _write(_codex(ws), before)
    install_all(ws, agents=["codex"])
    after = path.read_text(encoding="utf-8")
    if after != before:
        doc = tomllib.loads(after.removeprefix("\ufeff"), parse_float=str)
        assert "command" in doc["mcp_servers"].pop("mind-mem")
        assert {k: v for k, v in doc.items() if v} == tomllib.loads(before.removeprefix("\ufeff"), parse_float=str)
    uninstall_all(ws, agents=["codex"])
    assert path.read_text(encoding="utf-8").strip() == before.strip()


def test_a_comment_after_the_codex_section_keeps_the_file(ws: str) -> None:
    path = _codex(ws)
    install_all(ws, agents=["codex"])
    path.write_text(path.read_text(encoding="utf-8") + f"\n{NOTE}\n", encoding="utf-8")
    uninstall_all(ws, agents=["codex"])
    assert path.read_text(encoding="utf-8").strip() == NOTE


def test_a_comment_added_after_the_install_is_not_undone_by_a_backup(ws: str) -> None:
    path = _write(_codex(ws), 'model = "x"\n')
    install_all(ws, agents=["codex"])
    path.write_text(f"{NOTE}\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    uninstall_all(ws, agents=["codex"])
    assert path.read_text(encoding="utf-8").strip() == f'{NOTE}\nmodel = "x"'


def test_a_header_in_a_comment_is_not_a_codex_section(ws: str) -> None:
    before = 'model = "x"  # see [mcp_servers.mind-mem] in the guide\nkeep = 1\n'
    path = _write(_codex(ws), before)
    install_all(ws, agents=["codex"])
    assert path.read_text(encoding="utf-8").startswith(before)


def test_the_comment_above_the_next_vibe_table_stays(ws: str) -> None:
    path = _write(Path(AGENT_REGISTRY["vibe"].expand_mcp_path(ws)), "")
    install_all(ws, agents=["vibe"])
    path.write_text(path.read_text(encoding="utf-8") + f'\n{NOTE}\n[[mcp_servers]]\nname = "prod"\ncommand = "p"\n', encoding="utf-8")
    uninstall_all(ws, agents=["vibe"])
    assert NOTE in path.read_text(encoding="utf-8") and 'name = "prod"' in path.read_text(encoding="utf-8")


def test_the_neighbour_on_the_line_of_an_inline_vibe_entry_stays(ws: str) -> None:
    entries = '{ name = "mind-mem", command = "old" }, { name = "prod", command = "p", args = ["a}", "b"] }'
    path = _write(Path(AGENT_REGISTRY["vibe"].expand_mcp_path(ws)), f"mcp_servers = [{entries}]\n")
    uninstall_all(ws, agents=["vibe"])
    text = path.read_text(encoding="utf-8")
    assert '{ name = "prod", command = "p", args = ["a}", "b"] }' in text and "mind-mem" not in text


JOINED = [
    "mm status --workspace /x && ./my-backup.sh",
    "mm status --workspace /x;./my-backup.sh",
    "mm status|./my-backup.sh",
    "mm inject --workspace /x q; ./my-backup.sh",
    "./my-backup.sh && mm status",
    "true;/usr/bin/mm status",
    "mm status --workspace /x\n./my-backup.sh",
    "mm status --workspace /x > my-backup.log",
    "mm status --workspace $(./my-backup.sh)",
]


def _settings(ws: str, *commands: str, **extra: object) -> Path:
    hooks = [{"type": "command", "command": command, **extra} for command in commands]
    return _write(Path(AGENT_REGISTRY["claude-code"].expand_path(ws)), json.dumps({"hooks": {"Stop": [{"matcher": "", "hooks": hooks}]}}))


def _commands(path: Path) -> list[str]:
    return [h["command"] for entries in json.loads(path.read_text(encoding="utf-8"))["hooks"].values() for e in entries for h in e["hooks"]]


@pytest.mark.parametrize("command", JOINED)
def test_a_joined_command_of_the_user_survives(command: str, ws: str) -> None:
    path = _settings(ws, command)
    install_all(ws, agents=["claude-code"], include_mcp=False)
    assert command in _commands(path) and f"mm status --workspace {_hook_path(ws)}" in _commands(path)
    path = _settings(ws, command)
    uninstall_all(ws, agents=["claude-code"])
    assert _commands(path) == [command]


def test_a_settings_file_with_only_an_edited_hook_is_backed_up_before_it_goes(ws: str) -> None:
    path = _settings(ws, "mm status --workspace /x", timeout=5)
    before = path.read_bytes()
    [result] = uninstall_all(ws, agents=["claude-code"])
    assert not path.exists() and Path(result["hook"]["backup"]).read_bytes() == before


def test_a_settings_file_that_the_install_made_goes_without_a_backup(ws: str) -> None:
    install_all(ws, agents=["claude-code"])
    path = Path(AGENT_REGISTRY["claude-code"].expand_path(ws))
    uninstall_all(ws, agents=["claude-code"])
    assert not path.exists() and not list(path.parent.glob("*.bak-mind-mem-*"))


@pytest.mark.parametrize("agent,keys", [("gemini", ("system_instruction",)), ("continue", ("systemMessage",))])
def test_text_that_the_user_added_to_the_line_of_the_note_stays(agent: str, keys: tuple[str, ...], ws: str) -> None:
    path = Path(AGENT_REGISTRY[agent].expand_path(ws))
    install_all(ws, agents=[agent], include_mcp=False)
    doc = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({keys[0]: doc[keys[0]] + " Also be brief."}), encoding="utf-8")
    uninstall_all(ws, agents=[agent])
    assert json.loads(path.read_text(encoding="utf-8")) == {keys[0]: " Also be brief."}
