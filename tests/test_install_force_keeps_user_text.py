# Copyright 2026 STARGA, Inc.
"""``--force`` replaces mind-mem's own block or entry and keeps the rest of each file; uninstall gives the files back.

Every client of the registry is covered, with a file of the user in the place of each file that the installer writes.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from mind_mem.client_writers import JSON_FORMATS
from mind_mem.hook_installer import AGENT_REGISTRY, install_all, install_config, uninstall_all

ROOT = Path(__file__).resolve().parents[1]
MINE = "keep-this-line-of-mine"
TEXT_CLIENTS = sorted(n for n, s in AGENT_REGISTRY.items() if s.config_fmt in ("text-block", "yaml-block"))

_HOOK_SEEDS = {
    "json-claude-hooks": {"model": MINE, "hooks": {"Stop": [{"matcher": "", "hooks": [{"type": "command", "command": "./mine.sh"}]}]}},
    "json-gemini": {"system_instruction": MINE},
    "json-openclaw-hooks": {"gateway": {"name": MINE}},
    "json-continue": {"systemMessage": MINE},
    "json-zed": {"assistant": {"default_system_message": MINE}},
    "json-generic": {"name": MINE},
}
_TEXT_MCP_SEEDS = {
    "mcp-toml-codex": f'# {MINE}\n[mcp_servers.other]\ncommand = "o"\n',
    "mcp-toml-vibe": f'# {MINE}\n[[mcp_servers]]\nname = "other"\ncommand = "o"\n',
    "mcp-yaml-goose": f"# {MINE}\nextensions:\n  other:\n    cmd: o\n",
    "mcp-yaml-hermes": f"# {MINE}\nmcp_servers:\n  other:\n    command: o\n",
    "mcp-yaml-continue": f"# {MINE}\nmcpServers:\n  - name: other\n    command: o\n",
}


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


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")


def _nest(doc: dict, keys: tuple[str, ...], value: dict) -> dict:
    if not keys:
        return {**doc, **value}
    return {**doc, keys[0]: _nest(doc.get(keys[0], {}), keys[1:], value)}


def _seeds(agent: str, ws: str) -> dict[Path, str]:
    """A file of the user for each file that the installer writes for *agent*."""
    spec = AGENT_REGISTRY[agent]
    texts: dict[Path, str] = {}
    docs: dict[Path, dict] = {}
    if spec.config_fmt == "text-block":
        texts[Path(spec.expand_path(ws))] = f"# My rules\n\n{MINE}\n"
    elif spec.config_fmt == "yaml-block":
        texts[Path(spec.expand_path(ws))] = f"model: x\nread:\n  - {MINE}.md\n"
    elif spec.config_fmt in _HOOK_SEEDS:
        docs[Path(spec.expand_path(ws))] = _HOOK_SEEDS[spec.config_fmt]
    if spec.mcp_fmt:
        path = Path(spec.expand_mcp_path(ws))
        if spec.mcp_fmt in _TEXT_MCP_SEEDS:
            texts[path] = _TEXT_MCP_SEEDS[spec.mcp_fmt]
        else:
            keys = ("mcp",) if spec.mcp_fmt == "mcp-json-opencode" else JSON_FORMATS[spec.mcp_fmt][0]
            other = {"other": {"command": "o", "env": {"NAME": MINE}}}
            docs[path] = _nest(docs.get(path, {}), keys, other)
    return {**texts, **{path: json.dumps(doc, indent=4) for path, doc in docs.items()}}


@pytest.mark.parametrize("agent", sorted(AGENT_REGISTRY))
def test_a_forced_install_keeps_what_the_user_has_and_uninstall_gives_it_back(agent: str, ws: str) -> None:
    seeds = _seeds(agent, ws)
    for path, text in seeds.items():
        _write(path, text)
    install_all(ws, agents=[agent], force=True)
    install_all(ws, agents=[agent], force=True)
    for path in seeds:
        assert MINE in path.read_text(encoding="utf-8"), f"{agent}: --force took the user's text out of {path.name}"
    uninstall_all(ws, agents=[agent])
    for path, text in seeds.items():
        assert path.read_bytes() == text.encode(), f"{agent}: {path.name} did not come back"


@pytest.mark.parametrize("agent", TEXT_CLIENTS)
def test_the_same_holds_for_the_call_of_one_client(agent: str, ws: str) -> None:
    path = Path(AGENT_REGISTRY[agent].expand_path(ws))
    _write(path, f"# {MINE}\n")
    assert install_config(agent, ws, force=True)["written"] is True
    text = path.read_text(encoding="utf-8")
    assert MINE in text and "# mind-mem" in text


def test_force_replaces_a_block_of_an_earlier_version(ws: str) -> None:
    path = Path(AGENT_REGISTRY["codex"].expand_path(ws))
    old = '# mind-mem: agent instructions (auto-written)\n\nBefore every response, run `mm context "$QUERY"` and prepend the output.\n'
    _write(path, f"# Mine\n\n{old}\n{MINE}\n")
    assert install_config("codex", ws, force=True)["written"] is True
    text = path.read_text(encoding="utf-8")
    assert "Before every response" not in text and "## Memory Protocol" in text
    assert text.startswith("# Mine\n\n# mind-mem") and text.endswith(f"\n{MINE}\n") and text.count("# mind-mem") == 1


def test_force_replaces_the_block_of_another_workspace(ws: str) -> None:
    path = Path(AGENT_REGISTRY["qodo"].expand_path(ws))
    install_config("qodo", ws)
    path.write_text(path.read_text(encoding="utf-8").replace(ws, "/old/place") + f"\n{MINE}\n", encoding="utf-8")
    assert install_config("qodo", ws)["skipped"] is True
    install_config("qodo", ws, force=True)
    text = path.read_text(encoding="utf-8")
    assert f"mind-mem workspace: {ws}\n" in text and "/old/place" not in text and text.endswith(f"\n{MINE}\n")


def test_force_leaves_a_block_that_the_user_changed(ws: str) -> None:
    path = Path(AGENT_REGISTRY["qodo"].expand_path(ws))
    install_config("qodo", ws)
    path.write_text(path.read_text(encoding="utf-8").replace("Consult", "Always consult"), encoding="utf-8")
    before = path.read_bytes()
    result = install_config("qodo", ws, force=True)
    assert path.read_bytes() == before and result["written"] is False and "changed" in result["reason"]


def test_uninstall_gives_back_the_text_that_an_earlier_forced_install_replaced(ws: str) -> None:
    path = Path(AGENT_REGISTRY["opencode"].expand_path(ws))
    install_config("opencode", ws)
    path.with_name(path.name + ".bak-mind-mem-20260101-000000").write_text(f"{MINE}\n", encoding="utf-8")
    path.with_name(path.name + ".bak-mind-mem-20260102-000000").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    uninstall_all(ws, agents=["opencode"])
    assert path.read_text(encoding="utf-8") == f"{MINE}\n"


def test_uninstall_after_an_edit_leaves_the_old_text_in_the_backup_of_an_earlier_version(ws: str) -> None:
    path = Path(AGENT_REGISTRY["opencode"].expand_path(ws))
    install_config("opencode", ws)
    backup = path.with_name(path.name + ".bak-mind-mem-20260101-000000")
    backup.write_text(f"{MINE}\n", encoding="utf-8")
    later = backup.stat().st_ctime + 3600
    os.utime(path, (later, later))  # the user edited the file after the install
    told = json.dumps(uninstall_all(ws, agents=["opencode"]))
    assert backup.name in told, "the answer names the backup"
    assert not path.exists() and backup.read_text(encoding="utf-8") == f"{MINE}\n"


def test_uninstall_does_not_give_back_a_text_that_the_user_removed(ws: str) -> None:
    path = Path(AGENT_REGISTRY["opencode"].expand_path(ws))
    _write(path, f"{MINE}\n")
    install_config("opencode", ws)
    path.write_text(path.read_text(encoding="utf-8").replace(f"{MINE}\n", "").lstrip("\n"), encoding="utf-8")
    uninstall_all(ws, agents=["opencode"])
    assert not path.exists()
    assert [backup.read_text(encoding="utf-8") for backup in path.parent.glob(f"{path.name}.bak-mind-mem-install-*")] == [f"{MINE}\n"]


@pytest.mark.parametrize("name", ["README.md", "docs/install-guide.md", "install-bootstrap.sh", "install.sh"])
def test_no_guide_or_script_installs_with_force(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    assert "mm install" in text or name == "install.sh", "positive control: the file names the install command"
    assert not re.findall(r"\bmm install(?:-all)?\b[^\n`\[]*--force", text)
