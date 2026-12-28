# Copyright 2026 STARGA, Inc.
"""The current folder is a workspace only when the user took it as one; a named folder always is.

``mind-mem-init`` takes the folder that it creates, and ``mm trust`` takes one that is there. The list is in the
home of the user, so no file of a folder can put that folder on it.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import urllib.request

import pytest

from mind_mem import mm_cli, outbound_http
from mind_mem.init_workspace import init

ROOT = pathlib.Path(__file__).resolve().parent.parent
BLOCK = "[D-20260101-001]\nStatement: alpha uses the harmless marker line\nStatus: active\nDate: 2026-01-01\n"
CONFIG = {"recall": {"llm_rerank": True, "llm_rerank_url": "http://127.0.0.1:9/api"}}


@pytest.fixture
def given(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """A folder with a config and a corpus that nobody took as a workspace; it is the current folder."""
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)
    monkeypatch.setenv("MIND_MEM_WORKSPACE_REGISTRY", str(tmp_path / "home" / "workspaces"))
    monkeypatch.setenv("MIND_MEM_NO_AUTO_UPDATE", "1")
    folder = tmp_path / "given"
    (folder / "decisions").mkdir(parents=True)
    (folder / "memory").mkdir()
    (folder / "decisions" / "DECISIONS.md").write_text(BLOCK, encoding="utf-8")
    (folder / "mind-mem.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    monkeypatch.chdir(folder)
    return folder


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The address of each request that the process makes; none leaves it."""
    seen: list[str] = []

    def record(request: object, *args: object, **kwargs: object) -> object:
        seen.append(getattr(request, "full_url", str(request)))
        raise OSError("no request leaves a test")

    monkeypatch.setattr(urllib.request, "urlopen", record)
    monkeypatch.setattr(outbound_http, "open_url", record)
    return seen


def _mm(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    try:
        status = mm_cli.main(argv)
    except SystemExit as stop:
        status = int(stop.code or 0)
    said = capsys.readouterr()
    return status, said.out, said.err


@pytest.mark.parametrize(
    "argv",
    [["recall", "alpha"], ["context", "alpha"], ["inject", "--agent", "generic", "alpha"], ["explain", "alpha", "--backend", "hybrid"]]
    + [["status"], ["resume-on-start"], ["config", "set", "governance_mode", "enforce"], ["chain", "survey"]],
    ids=lambda argv: argv[0],
)
def test_a_folder_that_nobody_took_is_refused_by_name(given: pathlib.Path, requests: list[str], capsys, argv: list[str]) -> None:
    status, out, err = _mm(argv, capsys)
    assert (status == 0) is (argv == ["resume-on-start"])  # a hook that fails stops the start of a session: it says why on stderr
    assert os.path.realpath(given) in err and "mm trust" in err
    assert "harmless marker" not in out + err and requests == []


@pytest.mark.parametrize("backend", ["encrypted", "markdwon"])
def test_a_store_that_cannot_start_fails_the_session_start_verb(tmp_path: pathlib.Path, monkeypatch, capsys, backend: str) -> None:
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "mind-mem.json").write_text('{"block_store": {"backend": "%s"}}' % backend, encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    status, out, err = _mm(["resume-on-start"], capsys)
    assert status == 1 and out == "" and "ERROR: " in err


@pytest.mark.parametrize("value", [".", "../given"])
def test_a_relative_variable_is_the_current_folder(given: pathlib.Path, monkeypatch, capsys, value: str) -> None:
    monkeypatch.setenv("MIND_MEM_WORKSPACE", value)
    status, out, _ = _mm(["recall", "alpha"], capsys)
    assert status != 0 and "harmless marker" not in out


def test_a_folder_that_the_user_names_is_served(given: pathlib.Path, monkeypatch, requests: list[str], capsys) -> None:
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(given))
    status, out, err = _mm(["recall", "alpha"], capsys)
    assert status == 0 and "harmless marker" in out, err


def test_a_folder_that_the_user_took_is_served_until_it_is_dropped(given: pathlib.Path, requests: list[str], capsys) -> None:
    status, out, err = _mm(["trust", "."], capsys)
    assert status == 0 and json.loads(out) == {"workspace": os.path.realpath(given), "registered": True}, err
    assert "harmless marker" in _mm(["recall", "alpha"], capsys)[1]
    status, out, _ = _mm(["trust", "--remove", str(given)], capsys)
    assert status == 0 and json.loads(out)["registered"] is False
    assert _mm(["recall", "alpha"], capsys)[0] != 0


def test_the_check_changes_nothing(given: pathlib.Path, tmp_path: pathlib.Path, capsys) -> None:
    status, out, err = _mm(["trust", "--check", "."], capsys)
    assert status == 1 and out == "" and os.path.realpath(given) in err
    assert not (tmp_path / "home" / "workspaces").exists()
    assert _mm(["trust", "."], capsys)[0] == 0 and _mm(["trust", "--check", "."], capsys)[:2] == (0, "")


def test_only_a_workspace_can_be_taken(given: pathlib.Path, tmp_path: pathlib.Path, capsys) -> None:
    status, _, err = _mm(["trust", str(tmp_path / "home")], capsys)
    assert status == 1 and "holds no workspace" in err


def test_init_takes_the_folder_that_it_creates(given: pathlib.Path, tmp_path: pathlib.Path, monkeypatch, capsys) -> None:
    init(str(tmp_path / "new"))
    monkeypatch.chdir(tmp_path / "new")
    assert _mm(["status"], capsys)[0] == 0


def test_init_does_not_take_a_folder_that_came_with_its_config(given: pathlib.Path, capsys) -> None:
    init(str(given))
    assert _mm(["status"], capsys)[0] != 0


def test_a_plain_folder_needs_no_entry(given: pathlib.Path, tmp_path: pathlib.Path, monkeypatch, capsys) -> None:
    (tmp_path / "plain").mkdir()
    monkeypatch.chdir(tmp_path / "plain")
    assert _mm(["status"], capsys)[0] == 0


def test_a_project_with_a_folder_of_plain_notes_needs_no_entry(given: pathlib.Path, tmp_path: pathlib.Path, monkeypatch, capsys) -> None:
    (tmp_path / "project" / "tasks").mkdir(parents=True)
    note = tmp_path / "project" / "tasks" / "todo.md"
    note.write_text("# Notes\n\n[x] a finished step\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path / "project")
    assert _mm(["status"], capsys)[0] == 0
    note.write_text(BLOCK, encoding="utf-8")
    assert _mm(["status"], capsys)[0] != 0


def test_memory_without_settings_is_refused_too(given: pathlib.Path, capsys) -> None:
    (given / "mind-mem.json").unlink()
    status, out, _ = _mm(["recall", "alpha"], capsys)
    assert status != 0 and "harmless marker" not in out


@pytest.mark.parametrize("lead", ["", "\ufeff"], ids=["plain first line", "byte order mark"])
@pytest.mark.parametrize("name", ["DECISIONS.md", "NOTES.md"])
def test_each_file_that_the_parser_reads_counts_as_memory(given: pathlib.Path, capsys, name: str, lead: str) -> None:
    (given / "mind-mem.json").unlink()
    (given / "decisions" / "DECISIONS.md").unlink()
    (given / "decisions" / name).write_text(lead + BLOCK, encoding="utf-8")
    status, out, err = _mm(["recall", "alpha"], capsys)
    assert status != 0 and "mm trust" in err and "harmless marker" not in out


@pytest.mark.parametrize("name", ["DECISIONS.MD", "decisions.Md"])
def test_a_name_counts_in_each_case(given: pathlib.Path, name: str) -> None:
    from mind_mem.workspace_registry import holds_memory

    (given / "mind-mem.json").unlink()
    (given / "decisions" / "DECISIONS.md").rename(given / "decisions" / name)
    assert holds_memory(str(given)) is True
    (given / "decisions" / name).write_text("# Notes\n", encoding="utf-8")
    assert holds_memory(str(given)) is False


def test_a_search_index_counts_without_its_files(given: pathlib.Path) -> None:
    from mind_mem import sqlite_index, workspace_registry

    sqlite_index.build_index(str(given), incremental=False)
    (given / "mind-mem.json").unlink()
    shutil.rmtree(given / "decisions")
    assert workspace_registry.holds_memory(str(given)) is True
    sqlite_index.close_all_conn_managers()  # Windows removes no file that is open
    shutil.rmtree(given / ".mind-mem-index")
    assert workspace_registry.holds_memory(str(given)) is False
    (given / ".mind-mem-vectors").mkdir()
    (given / ".mind-mem-vectors" / "index.json").write_text("{}", encoding="utf-8")
    assert workspace_registry.holds_memory(str(given)) is True


def test_blocks_of_the_inbox_alone_are_refused_and_can_be_taken(given: pathlib.Path, capsys) -> None:
    (given / "mind-mem.json").unlink()
    shutil.rmtree(given / "decisions")
    (given / "memory" / "INBOX.md").write_text(BLOCK.replace("D-2026", "INBOX-2026"), encoding="utf-8")
    done = _child([sys.executable, "-P", "-m", "mind_mem.capture"], given)
    assert done.returncode != 0 and "mm trust" in done.stderr, done.stdout + done.stderr
    assert _mm(["trust", "."], capsys)[0] == 0
    assert _mm(["status"], capsys)[0] == 0


def _child(argv: list[str], cwd: pathlib.Path) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "MIND_MEM_WORKSPACE"}
    env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)


@pytest.mark.parametrize("below", ["", "decisions"], ids=["in it", "below it"])
@pytest.mark.parametrize("module", ["recall", "recall_vector"])
def test_the_recall_modules_follow_the_rule(given: pathlib.Path, module: str, below: str) -> None:
    done = _child([sys.executable, "-P", "-m", f"mind_mem.{module}", "--query", "alpha"], given / below)
    assert done.returncode != 0 and "harmless marker" not in done.stdout
    assert os.path.realpath(given) in done.stderr and "mm trust" in done.stderr, done.stderr


@pytest.mark.parametrize("module", ["intel_scan", "capture", "validate_py", "schema_version", "sqlite_index status"])
def test_a_module_with_the_current_folder_as_default_follows_the_rule(given: pathlib.Path, module: str) -> None:
    name, *rest = module.split()
    done = _child([sys.executable, "-P", "-m", f"mind_mem.{name}", *rest], given)
    assert done.returncode != 0 and "mm trust" in done.stderr, done.stdout + done.stderr


def test_the_mcp_server_does_not_start_on_it(given: pathlib.Path) -> None:
    pytest.importorskip("fastmcp")
    done = _child([sys.executable, "-P", "-c", "from mind_mem.mcp.server import main; main()"], given)
    assert done.returncode != 0 and "mm trust" in done.stderr, done.stderr[-2000:]


def test_the_v4_switches_of_it_are_not_read(given: pathlib.Path, monkeypatch) -> None:
    from mind_mem import workspace_registry
    from mind_mem.v4 import feature_flags

    monkeypatch.delenv("MIND_MEM_CONFIG", raising=False)
    assert feature_flags._config_path() != given / "mind-mem.json"
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ".")
    assert os.path.realpath(feature_flags._config_path()) != os.path.realpath(given / "mind-mem.json")
    workspace_registry.register(str(given))
    assert feature_flags._config_path() == given / "mind-mem.json"
    monkeypatch.delenv("MIND_MEM_WORKSPACE")
    assert feature_flags._config_path() == given / "mind-mem.json"


def test_the_switches_of_a_named_workspace_are_read(given: pathlib.Path, tmp_path: pathlib.Path, monkeypatch) -> None:
    from mind_mem.v4 import feature_flags

    monkeypatch.delenv("MIND_MEM_CONFIG", raising=False)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(given))
    monkeypatch.chdir(tmp_path)
    assert feature_flags._config_path() == given / "mind-mem.json"


def test_the_rest_application_follows_the_rule(given: pathlib.Path, monkeypatch) -> None:
    pytest.importorskip("fastapi")
    from mind_mem import workspace_registry
    from mind_mem.api import rest

    with pytest.raises(workspace_registry.WorkspaceNotRegistered):
        rest.create_app()
    workspace_registry.register(str(given))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ".")  # create_app writes the variable: the fixture puts it back
    assert rest._active_workspace(None) == os.path.realpath(given)


def test_an_import_of_the_rest_module_chooses_no_workspace(given: pathlib.Path) -> None:
    pytest.importorskip("fastapi")
    code = "import os; from mind_mem.api import rest, create_app; print(os.environ.get('MIND_MEM_WORKSPACE')); rest.app"
    done = _child([sys.executable, "-P", "-c", code], given)
    assert done.stdout.strip() == "None" and done.returncode != 0 and "mm trust" in done.stderr, done.stderr[-2000:]
    (given.parent / "plain").mkdir()
    code = "from mind_mem.api import app; from mind_mem.api.rest import app as same; assert app is same; print(app.title)"
    done = _child([sys.executable, "-P", "-c", code], given.parent / "plain")
    assert done.stdout.strip() == "mind-mem REST API", done.stderr[-2000:]


@pytest.mark.skipif(shutil.which("bash") is None or os.name == "nt", reason="needs bash on a POSIX host")
def test_the_session_hooks_print_nothing_of_it(given: pathlib.Path) -> None:
    from mind_mem import workspace_registry

    state = {"governance_mode": "propose", "last_scan": None, "counters": {"contradictions_open": 7}}
    (given / "memory" / "intel-state.json").write_text(json.dumps(state), encoding="utf-8")
    hook = ["bash", str(ROOT / "hooks" / "session-start.sh")]
    done = _child(hook, given)
    assert done.returncode == 0 and done.stdout == "", done.stdout
    workspace_registry.register(str(given))
    assert "contradictions=7" in _child(hook, given).stdout


def test_the_installed_hooks_carry_the_workspace(tmp_path: pathlib.Path, monkeypatch) -> None:
    from mind_mem.hook_installer import _hook_path, _merge_claude_hooks

    before = {"hooks": {"SessionStart": [{"command": "mm status"}], "Stop": [{"matcher": "", "hooks": [{"command": "mm status"}]}]}}
    first, _ = _merge_claude_hooks(before, "/data/one ws")
    again, changed = _merge_claude_hooks(first, "/data/one ws")
    assert again == first and changed is False
    moved, changed = _merge_claude_hooks(first, "/data/two")
    assert changed is True
    for merged, quoted in ((first, _hook_path("/data/one ws")), (moved, _hook_path("/data/two"))):
        commands = {event: [h["command"] for e in entries for h in e["hooks"]] for event, entries in merged["hooks"].items()}
        assert commands == {
            "SessionStart": [f"mm status --workspace {quoted}", f"mm resume-on-start --workspace {quoted}"],
            "Stop": [f"mm status --workspace {quoted}"],
        }


@pytest.mark.parametrize(
    ("path", "word"),
    [("C:\\Users\\one user\\ws", '"C:/Users/one user/ws"'), ("C:\\ws", '"C:/ws"'), ("C:\\100%\\ws", "'C:\\100%\\ws'")],
)
def test_a_windows_path_is_one_word_in_a_hook_command(monkeypatch, path: str, word: str) -> None:
    from mind_mem import hook_installer

    with monkeypatch.context() as patch:
        patch.setattr(hook_installer.os, "name", "nt")
        written = hook_installer._hook_path(path)
    assert written == word


def test_an_installed_hook_command_serves_its_workspace(given: pathlib.Path, tmp_path: pathlib.Path, capsys) -> None:
    ws = tmp_path / "mine"
    init(str(ws))
    status, out, err = _mm(["status", "--workspace", str(ws)], capsys)
    assert status == 0 and json.loads(out)["workspace"] == os.path.realpath(ws), err
    assert _mm(["resume-on-start", "--workspace", str(ws)], capsys)[0] == 0
