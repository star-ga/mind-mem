# Copyright 2026 STARGA, Inc.
"""No diagnostic value of any MCP reply shows a folder of the server, and no data of a reply is changed.

The closed test calls every registered tool and resource through the server
(``_reply_sweep.py``) in each damaged or empty workspace of its ``STATES``, at
both scopes. ``test_the_sweep_sees_a_path_when_the_edge_is_off`` is its
positive control. The other tests hold the rewrite itself: which values it
reads, which spellings of a root it knows, where a path ends, the caller's own
spelling, and that a reply with no root is not parsed.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest
from _reply_sweep import BLOCK_ID, FILE_MODES_COUNT, MODE_STATES, STATES, _damaged_binding, diagnostics_of, replies_of, strings_of

from mind_mem import init_workspace
from mind_mem.governance_gate import evict_gate
from mind_mem.mcp.infra import raised_errors, reply_edge, server_roots
from mind_mem.mcp.infra.replies import LOG_TAIL, log_tail
from mind_mem.mcp.infra.server_roots import SERVER_LABEL, WORKSPACE_LABEL, ServerRoots


def _roots(ws: str) -> list[str]:
    repository = str(Path(server_roots.__file__).resolve().parents[4])
    given = (ws, repository, sys.prefix, sys.base_prefix, os.path.expanduser("~"), tempfile.gettempdir())
    return sorted({form.replace("\\", "/") for path in given for form in (path, os.path.realpath(path)) if len(form) > 3})


def _leaks(ws: str, replies: list[tuple[str, str]]) -> dict[str, str]:
    roots = _roots(ws)
    return {
        name: found[-300:]
        for name, text in replies
        for found in diagnostics_of(text)
        if any(root in found.replace("\\\\", "/").replace("\\", "/") for root in roots)
    }


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A workspace that ``init`` made; the process sits in it, and the arch tools run a program that fails."""
    path = str(tmp_path / "private-tenant" / "ws")
    init_workspace.init(path)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setenv("ARCH_MIND_BIN", sys.executable)  # "can't open file '<cwd>/check-rules'" on stderr
    monkeypatch.chdir(path)
    try:
        yield path
    finally:
        evict_gate(path)


@pytest.mark.parametrize("scope", ["admin", "user"])
@pytest.mark.parametrize("state", sorted(STATES))
def test_no_diagnostic_value_of_any_reply_shows_a_server_path(ws: str, monkeypatch: pytest.MonkeyPatch, state: str, scope: str) -> None:
    if state in MODE_STATES and not FILE_MODES_COUNT:
        pytest.skip("this account reads a file of any mode")
    monkeypatch.setenv("MIND_MEM_SCOPE", scope)
    STATES[state](ws)
    replies = list(replies_of(ws))
    assert not any("Rate limit exceeded" in text for _name, text in replies)
    assert _leaks(ws, replies) == {}


def test_the_sweep_sees_a_path_when_the_edge_is_off(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ServerRoots, "seen_in", lambda _self, _text: False)
    leaks = _leaks(ws, list(replies_of(ws)))
    assert {"tool rollback_proposal", "tool approve_apply", "tool arch_check_rules", "tool arch_session_end"} <= set(leaks), sorted(leaks)


@pytest.mark.parametrize("tool", ["verify_chain", "memory_verify", "mind_mem_verify"])
def test_the_findings_of_a_verify_tool_name_no_folder_to_an_admin(ws: str, tool: str) -> None:
    from mind_mem.mcp.server import mcp

    _damaged_binding(ws)
    messages = json.loads(asyncio.run(mcp.call_tool(tool, {})).content[0].text)["messages"]
    assert any(f"{WORKSPACE_LABEL}" in found and ".spec_binding.json" in found for found in messages), messages
    assert not any("private-tenant" in found for found in messages), messages


def test_the_parsed_output_of_a_failed_arch_tool_names_no_folder(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.server import mcp

    printed = json.dumps({"broken": f"{ws}/src/a.py"})
    monkeypatch.setattr("mind_mem.mcp.tools.arch_mind.subprocess.run", lambda *_a, **_k: subprocess.CompletedProcess([], 1, printed, ""))
    reply = asyncio.run(mcp.call_tool("arch_history", {"repo": "elsewhere"}))
    assert reply.structured_content["json"] == {"broken": f"{WORKSPACE_LABEL}/src/a.py"}, reply
    assert "private-tenant" not in reply.content[0].text


def test_a_path_in_a_memory_is_data_and_comes_back_unchanged(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.server import mcp

    statement = f"The probe store lives at {ws}/memory and in {tempfile.gettempdir()}/probe-store"
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(f"\n[{BLOCK_ID}]\nStatement: {statement}\nDate: 2026-12-21\nStatus: active\n\n---\n")

    def shown() -> dict[str, str]:
        calls = {"get_block": {"block_id": BLOCK_ID}, "export_memory": {}, "recall": {"query": "probe store lives"}}
        found = {name: asyncio.run(mcp.call_tool(name, args)).content[0].text for name, args in calls.items()}
        found["resource"] = asyncio.run(mcp.read_resource("mind-mem://decisions")).contents[0].content
        return found

    on = shown()
    for name, text in on.items():
        held = json.loads(json.loads(text)["data"].splitlines()[-1]) if name == "export_memory" else json.loads(text)
        assert any(statement in part for part in strings_of(held)), (name, text)
    monkeypatch.setattr(ServerRoots, "seen_in", lambda _self, _text: False)
    off = shown()
    assert {name: on[name] for name in ("get_block", "export_memory", "resource")} == {
        name: off[name] for name in ("get_block", "export_memory", "resource")
    }


WS = "/srv/tenant/ws"


@pytest.fixture(autouse=True)
def _fresh_folders() -> Iterator[None]:
    """The folders of the server are kept per process; a test that changes how they are found leaves none behind."""
    for clear in (server_roots._own_folders.cache_clear, server_roots._found_tools.clear):
        clear()
    yield
    for clear in (server_roots._own_folders.cache_clear, server_roots._found_tools.clear):
        clear()


@pytest.fixture()
def as_given(monkeypatch: pytest.MonkeyPatch) -> None:
    """Take a POSIX path as it is on every host: Windows would put its drive before it."""
    monkeypatch.setattr(server_roots, "_spellings", lambda path: [path])


@pytest.fixture()
def roots(as_given: None) -> ServerRoots:
    return ServerRoots(WS)


def test_only_a_diagnostic_key_is_rewritten_and_the_other_bytes_stay(roots: ServerRoots) -> None:
    body = (
        '{"results" : [{"error": "in /srv/tenant/ws/a"}],\t"text":"at /srv/tenant/ws/b \\u00e9",\n'
        ' "error": %s, "n": 1.50, "log": %s, "last": "/srv/tenant/ws"}\n'
    )
    before = body % ('{"deep": ["no /srv/tenant/ws/c \\u00e9", "kept \\/ \\u0041"]}', '"é /srv/tenant/ws/d"')
    after = body % ('{"deep": ["no <workspace>/c \\u00e9", "kept \\/ \\u0041"]}', '"é <workspace>/d"')
    assert reply_edge.hide_in_text(before, roots) == after


@pytest.mark.parametrize("key", sorted(reply_edge.DIAGNOSTIC_KEYS))
def test_each_diagnostic_key_is_read_in_text_and_in_data(roots: ServerRoots, key: str) -> None:
    reply = {key: {WS: [f"cannot read {WS}/x"]}, "block": f"{WS}/x"}
    hidden = {key: {WORKSPACE_LABEL: [f"cannot read {WORKSPACE_LABEL}/x"]}, "block": f"{WS}/x"}
    assert json.loads(reply_edge.hide_in_text(json.dumps(reply), roots)) == hidden
    assert reply_edge.hide_in_data(reply, roots) == hidden


@pytest.mark.parametrize("text", ["Error: no /srv/tenant/ws/x", "failed on /srv/tenant/ws/x", "FileNotFoundError: /srv/tenant/ws/x"])
def test_a_plain_text_error_is_one_diagnostic_value(roots: ServerRoots, text: str) -> None:
    assert reply_edge.hide_in_text(text, roots) == text.replace(WS, WORKSPACE_LABEL)


@pytest.mark.parametrize(
    "text", ["see /srv/tenant/ws/x", '["error", "/srv/tenant/ws/x"]', '{"error": "/srv/tenant/ws/x"', '"Error /srv/tenant/ws"']
)
def test_a_text_that_is_no_error_and_no_object_stays(roots: ServerRoots, text: str) -> None:
    assert reply_edge.hide_in_text(text, roots) == text
    assert WS not in reply_edge.hide_in_text(text, roots, failed=True)


def test_a_reply_with_no_root_is_not_parsed(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.server import mcp

    parsed: list[str] = []
    spans = reply_edge._diagnostic_spans
    monkeypatch.setattr(reply_edge, "_diagnostic_spans", lambda text: parsed.append(text) or spans(text))
    asyncio.run(mcp.call_tool("get_block", {"block_id": BLOCK_ID}))
    assert parsed == []
    asyncio.run(mcp.call_tool("rollback_proposal", {"receipt_ts": "20260101-000000", "reason": "a probe reason"}))
    assert len(parsed) == 1, "control: a reply with a root is parsed once"


def test_a_resource_reply_is_read_like_a_tool_reply(ws: str) -> None:
    from fastmcp.resources import ResourceResult

    body = json.dumps({"error": f"no {ws}/x", "signals": [f"{ws}/x"]})

    async def _answer(_context: Any) -> ResourceResult:
        return ResourceResult(body)

    context = SimpleNamespace(message=SimpleNamespace(uri="mind-mem://signals"))
    shown = asyncio.run(raised_errors.RaisedErrorText().on_read_resource(context, _answer)).contents[0].content
    assert json.loads(shown) == {"error": f"no {WORKSPACE_LABEL}/x", "signals": [f"{ws}/x"]}


# --- the spellings of a root ----------------------------------------------------


@pytest.mark.parametrize(
    ("text", "hidden"),
    [
        ("cannot open '/srv/tenant/ws/a.md'", "cannot open '<workspace>/a.md'"),
        ("no workspace at /srv/tenant/ws.", "no workspace at <workspace>."),
        ("/srv/tenant/ws", "<workspace>"),
        ("file:///srv/tenant/ws/a", "file:<workspace>/a"),
        ('{"p": "\\/srv\\/tenant\\/ws\\/a"}', '{"p": "<workspace>\\/a"}'),
        ("a\\n/srv/tenant/ws/a", "a\\n<workspace>/a"),
        ("a\\u2014/srv/tenant/ws/a", "a\\u2014<workspace>/a"),
        ("key=/srv/tenant/ws/a", "key=<workspace>/a"),
    ],
)
def test_each_spelling_of_a_root_is_hidden(roots: ServerRoots, text: str, hidden: str) -> None:
    assert roots.hide(text) == hidden


@pytest.mark.parametrize(
    "text", ["/srv/tenant/ws-other/a", "/srv/tenant/ws.bak", "/other/srv/tenant/ws/a", "https://srv/tenant/ws", "srv/tenant/ws"]
)
def test_another_path_is_no_root(roots: ServerRoots, text: str) -> None:
    assert roots.hide(text) == text


def test_a_windows_root_is_known_with_each_separator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_roots, "_spellings", lambda path: [path] if path[1:2] == ":" else [])
    roots = ServerRoots("C:\\Srv\\x\\ws")
    for text in ("at C:\\Srv\\x\\ws\\a", "at C:\\\\Srv\\\\x\\\\ws\\\\a", "at C:/Srv/x/ws/a", "at \\\\?\\C:\\Srv\\x\\ws\\a"):
        assert "Srv" not in roots.hide(text) and WORKSPACE_LABEL in roots.hide(text), text
    assert roots.hide("at C:\\Users\\x\\ws2") == "at C:\\Users\\x\\ws2"


def test_a_name_with_a_space_and_an_accent_is_known_in_a_nested_json_and_a_uri(as_given: None) -> None:
    roots = ServerRoots("/srv/té nant/ws")
    for text in ("/srv/té nant/ws/a", "/srv/t\\u00e9 nant/ws/a", "/srv/t\\\\u00e9 nant/ws/a", "/srv/t%C3%A9%20nant/ws/a"):
        assert roots.hide(text) == "<workspace>/a", text


def test_the_folders_of_the_server_are_hidden_and_the_longest_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    for name, value in (("HOME", home), ("USERPROFILE", home), ("ARCH_MIND_BIN", tmp_path / "tool" / "arch-mind")):
        monkeypatch.setenv(name, str(value))
    roots = ServerRoots(str(home / "ws"))
    assert roots.hide(f"{home / 'ws' / 'a'} {home / 'b'}").replace("\\", "/") == "<workspace>/a <server>/b"
    package = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(server_roots.__file__))))
    for folder in (package, sys.prefix, sys.base_prefix, tempfile.gettempdir(), str(tmp_path / "tool")):
        assert folder not in roots.hide(f"in {folder}{os.sep}x") and SERVER_LABEL in roots.hide(f"in {folder}{os.sep}x"), folder


def test_the_resolved_and_the_given_form_are_both_known(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    try:
        (tmp_path / "link").symlink_to(tmp_path / "real", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this account may not make a symlink")
    roots = ServerRoots(str(tmp_path / "link"))
    assert roots.hide(f"{tmp_path / 'link'} {tmp_path / 'real'}") == "<workspace> <workspace>"


def test_a_path_of_the_caller_comes_back_in_its_spelling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    ws, vault = str(tmp_path / "ws"), os.path.join(str(tmp_path), "vault")
    text = f"no note in {vault}/n.md, see {ws}/log"
    assert ServerRoots(ws, {"root": "~/vault"}).hide(text) == "no note in ~/vault/n.md, see <workspace>/log"
    assert ServerRoots(ws, {"roots": [vault + "/"]}).hide(text) == f"no note in {vault}/n.md, see <workspace>/log"
    assert ServerRoots(ws, {"reason": f"moved to {vault}, done"}).hide(text) == f"no note in {vault}/n.md, see <workspace>/log"
    assert ServerRoots(ws, {"root": str(tmp_path)}).hide(text) == f"no note in {vault}/n.md, see <workspace>/log"
    assert vault not in ServerRoots(ws, {"root": "vault", "n": 1, "none": None}).hide(text)


def test_the_reply_names_a_path_that_the_caller_passed_through_the_server(ws: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.server import mcp

    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    model, key = tmp_path / "model", tmp_path / "k.sk"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    key.write_bytes(b"abc")
    reply = asyncio.run(mcp.call_tool("sign_model_tool", {"path": str(model), "key_file": str(key)}))
    assert str(key) in json.loads(reply.content[0].text)["error"], reply


def test_a_path_after_the_limit_of_one_call_reads_as_a_server_root(tmp_path: Path) -> None:
    ws, limit = str(tmp_path / "ws"), server_roots._MAX_CALLER_PATHS
    many = {"roots": [f"{ws}/p{number:03}" for number in range(limit + 6)]}
    roots = ServerRoots(ws, many)
    assert roots.hide(f"no {ws}/p000/x") == f"no {ws}/p000/x"
    assert roots.hide(f"no {ws}/p{limit + 5:03}/x") == f"no {WORKSPACE_LABEL}/p{limit + 5:03}/x"


def test_one_argument_with_many_paths_is_read_up_to_the_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, limit = str(tmp_path / "ws"), server_roots._MAX_CALLER_PATHS
    read: list[int] = []
    rest = server_roots._REST
    monkeypatch.setattr(server_roots, "_REST", SimpleNamespace(match=lambda text, at: read.append(at) or rest.match(text, at)))
    roots = ServerRoots(ws, {"text": " ".join(f"{ws}/p{number}" for number in range(20_000))})
    assert roots.hide(f"no {ws}/p1/x {ws}/p19999/x") == f"no {ws}/p1/x {WORKSPACE_LABEL}/p19999/x"
    assert len(read) == limit, "one step for each path of the argument that is kept"


@pytest.mark.skipif(os.name == "nt", reason="a program file on PATH needs an execute bit here")
def test_the_folder_of_the_arch_tool_on_path_and_the_one_above_are_hidden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, folder in (("HOME", "home"), ("TMPDIR", "temp")):
        (tmp_path / folder).mkdir()
        monkeypatch.setenv(name, str(tmp_path / folder))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.delenv("ARCH_MIND_BIN", raising=False)
    real, linked = tmp_path / "kit" / "bin" / "arch-mind", tmp_path / "links" / "arch-mind"
    for path in (real, linked):
        path.parent.mkdir(parents=True)
    monkeypatch.setenv("PATH", str(linked.parent))
    text = f'File "{tmp_path}/kit/tools/arch_mind_cli.py", {linked}, {real}'
    assert ServerRoots(WS).hide(text) == text, "control: no tool on PATH yet"
    real.write_text("#!/bin/sh\n", encoding="utf-8")
    real.chmod(0o755)
    linked.symlink_to(real)
    hidden = ServerRoots(WS).hide(text)
    assert hidden == f'File "{SERVER_LABEL}/tools/arch_mind_cli.py", {SERVER_LABEL}/arch-mind, {SERVER_LABEL}/arch-mind'


def test_a_reply_that_the_library_marks_as_an_error_is_one_diagnostic_value(roots: ServerRoots) -> None:
    from fastmcp.tools import ToolResult

    class Marked(ToolResult):
        is_error: bool = False

    for marked, shown in ((True, f"see {WORKSPACE_LABEL}/x"), (False, f"see {WS}/x")):
        result = Marked(content=f"see {WS}/x")
        object.__setattr__(result, "is_error", marked)
        assert raised_errors._tool_reply(result, roots).content[0].text == shown


def test_a_reply_too_deep_to_parse_is_left_as_it_is(roots: ServerRoots, monkeypatch: pytest.MonkeyPatch) -> None:
    def too_deep(_text: str) -> list[tuple[int, int]]:
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(reply_edge, "_diagnostic_spans", too_deep)
    text = '{"error": "no /srv/tenant/ws/x"}'
    assert reply_edge.hide_in_text(text, roots) == text
    assert reply_edge.hide_in_text(text, roots, failed=True) == text.replace(WS, WORKSPACE_LABEL)


def test_a_captured_log_is_cut_between_two_lines() -> None:
    line = f"Workspace: {WS}/x\n"
    text = line * 400
    tail = log_tail(text)
    assert len(tail) <= LOG_TAIL and tail.startswith("Workspace: ") and text.endswith(tail)
    assert log_tail(line) == line and log_tail("x" * LOG_TAIL) == "x" * LOG_TAIL
    assert log_tail("a\n" + "b" * (LOG_TAIL - 1) + "\n") == "b" * (LOG_TAIL - 1) + "\n"


@pytest.mark.parametrize("tool", ["governance_health_bench", "mind_mem_verify"])
def test_a_check_names_the_workspace_by_its_folder_to_an_admin(ws: str, monkeypatch: pytest.MonkeyPatch, tool: str) -> None:
    from mind_mem.mcp.server import mcp

    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    Path(ws, ".spec_binding.json").write_text("{", encoding="utf-8")  # one check fails
    text = asyncio.run(mcp.call_tool(tool, {})).content[0].text
    assert json.loads(text)["workspace"] == os.path.basename(ws) and ws not in text
