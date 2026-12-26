# Copyright 2026 STARGA, Inc.
"""The installer writes and reads a workspace file only where its real path is inside the workspace.

A link that the user made in the home folder (dotfiles) is followed: the client reads the file that it names.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mind_mem.hook_installer import AGENT_REGISTRY, install_all, install_config, uninstall_all

pytestmark = pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")

IN_WORKSPACE = sorted(n for n, s in AGENT_REGISTRY.items() if s.config_fmt != "none" and "{ws}" in s.path_tmpl)
IN_A_FOLDER = [n for n in IN_WORKSPACE if os.sep in AGENT_REGISTRY[n].path_tmpl.replace("{ws}/", "")]
OUTSIDE = "export KEEP=1\n"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home, path = tmp_path / "home", tmp_path / "ws"
    home.mkdir()
    path.mkdir()
    (tmp_path / "outside").mkdir()
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("PATH", str(tmp_path / "no-programs"))
    return path


def _path(agent: str, ws: Path) -> Path:
    return Path(AGENT_REGISTRY[agent].expand_path(str(ws)))


def _tree(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def _hook(results: list[dict]) -> dict:
    return next(r for r in results if r["phase"] == "hook")


def test_the_selection_is_not_empty_and_no_mcp_file_is_in_the_workspace() -> None:
    assert {"codex", "cursor", "aider", "copilot", "gemini", "cody"} <= set(IN_WORKSPACE)
    assert {"copilot", "roo", "gemini", "qodo", "cody"} <= set(IN_A_FOLDER)
    templates = [t for s in AGENT_REGISTRY.values() for t in (s.mcp_path_tmpl, *s.mcp_extra_paths, *s.mcp_path_alts, *s.mcp_former_paths)]
    assert templates and not [t for t in templates if "{ws}" in t]


@pytest.mark.parametrize("force", [False, True], ids=["default", "force"])
@pytest.mark.parametrize("agent", IN_WORKSPACE)
def test_a_file_link_that_leaves_the_workspace_is_refused(agent: str, force: bool, ws: Path, tmp_path: Path) -> None:
    target = tmp_path / "outside" / "profile"
    target.write_text("{}" if _path(agent, ws).suffix == ".json" else OUTSIDE, encoding="utf-8")
    before = _tree(tmp_path / "outside")
    _path(agent, ws).parent.mkdir(parents=True, exist_ok=True)
    _path(agent, ws).symlink_to(target)
    result = _hook(install_all(str(ws), agents=[agent], force=force))
    assert result["written"] is False and "outside the workspace" in result["reason"]
    assert _tree(tmp_path / "outside") == before and _path(agent, ws).is_symlink()


@pytest.mark.parametrize("agent", IN_A_FOLDER)
def test_a_folder_link_that_leaves_the_workspace_is_refused(agent: str, ws: Path, tmp_path: Path) -> None:
    folder = _path(agent, ws).parent
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.symlink_to(tmp_path / "outside", target_is_directory=True)
    result = install_config(agent, str(ws))
    assert result["written"] is False and "outside the workspace" in result["reason"]
    assert _tree(tmp_path / "outside") == {}


def test_a_dry_run_does_not_show_the_file_behind_the_link(ws: Path, tmp_path: Path) -> None:
    target = tmp_path / "outside" / "profile"
    target.write_text(OUTSIDE, encoding="utf-8")
    _path("codex", ws).symlink_to(target)
    assert "KEEP" not in install_config("codex", str(ws), dry_run=True)["content"]


def test_uninstall_does_not_edit_through_a_link_that_leaves(ws: Path, tmp_path: Path) -> None:
    install_config("codex", str(ws))
    target = tmp_path / "outside" / "rules.md"
    target.write_text(f"{OUTSIDE}\n{_path('codex', ws).read_text(encoding='utf-8')}", encoding="utf-8")
    _path("codex", ws).unlink()
    _path("codex", ws).symlink_to(target)
    before = _tree(tmp_path / "outside")
    [result] = uninstall_all(str(ws), agents=["codex"])
    assert "outside the workspace" in result["hook"]["reason"] and _tree(tmp_path / "outside") == before


def test_a_backup_is_never_written_through_a_link(ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mind_mem.client_config_io.time.strftime", lambda _format: "20260101-000000")
    _path("codex", ws).write_text("mine\n", encoding="utf-8")
    planted = ws / "AGENTS.md.bak-mind-mem-20260101-000000"
    planted.symlink_to(tmp_path / "outside" / "new")
    result = install_config("codex", str(ws))
    assert result["written"] is True and result["backup"] != str(planted)
    assert _tree(tmp_path / "outside") == {} and Path(result["backup"]).read_text(encoding="utf-8") == "mine\n"


def test_uninstall_does_not_read_a_backup_that_is_a_link(ws: Path, tmp_path: Path) -> None:
    install_config("codex", str(ws))
    secret = tmp_path / "outside" / "secret"
    secret.write_text("outside-text\n", encoding="utf-8")
    (ws / "AGENTS.md.bak-mind-mem-20260101-000000").symlink_to(secret)
    uninstall_all(str(ws), agents=["codex"])
    assert not _path("codex", ws).exists() or "outside-text" not in _path("codex", ws).read_text(encoding="utf-8")
    assert secret.read_text(encoding="utf-8") == "outside-text\n"


def test_a_link_that_stays_inside_the_workspace_is_followed(ws: Path) -> None:
    (ws / "docs").mkdir()
    (ws / "docs" / "rules.md").write_text("mine\n", encoding="utf-8")
    _path("codex", ws).symlink_to(Path("docs") / "rules.md")
    assert install_config("codex", str(ws))["written"] is True
    assert "# mind-mem" in (ws / "docs" / "rules.md").read_text(encoding="utf-8")
    uninstall_all(str(ws), agents=["codex"])
    assert (ws / "docs" / "rules.md").read_bytes() == b"mine\n" and _path("codex", ws).is_symlink()


@pytest.mark.parametrize("agent", ["opencode", "claude-code"])
def test_a_link_of_the_user_in_the_home_folder_is_followed_both_ways(agent: str, ws: Path, tmp_path: Path) -> None:
    mine = '{"model" : "x"}\n' if agent == "claude-code" else "mine\n"
    target = tmp_path / "outside" / "dotfile"
    target.write_text(mine, encoding="utf-8")
    link = _path(agent, ws)
    link.parent.mkdir(parents=True)
    link.symlink_to(target)
    assert install_config(agent, str(ws))["written"] is True
    assert link.is_symlink() and "mind-mem" in target.read_text(encoding="utf-8") or "mm status" in target.read_text(encoding="utf-8")
    uninstall_all(str(ws), agents=[agent])
    assert link.is_symlink() and target.read_bytes() == mine.encode()
