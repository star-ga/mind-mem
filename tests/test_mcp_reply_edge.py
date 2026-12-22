# Copyright 2026 STARGA, Inc.
"""No diagnostic value of any MCP reply shows a folder of the server, and no data of a reply is changed.

The closed test calls every registered tool and resource through the server in
five damaged or empty workspaces, at both scopes. The names come from the
registry and the arguments from each tool's schema, so a new tool is covered
with no edit here. ``test_the_sweep_sees_a_path_when_the_edge_is_off`` is its
positive control. The other tests hold the rewrite itself: which values it
reads, which spellings of a root it knows, where a path ends, the caller's own
spelling, and that a reply with no root is not parsed.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from mind_mem import init_workspace
from mind_mem.governance_gate import evict_gate
from mind_mem.mcp.infra import rate_limit, reply_edge, server_roots
from mind_mem.mcp.infra.replies import LOG_TAIL, log_tail
from mind_mem.mcp.infra.server_roots import SERVER_LABEL, WORKSPACE_LABEL, ServerRoots

BLOCK_ID = "D-20261221-001"


# --- every tool and resource, through the server ------------------------------


def _malformed_config(ws: str) -> None:
    config = Path(ws, "mind-mem.json")
    config.write_text(config.read_text(encoding="utf-8").rstrip().rstrip("}").rstrip() + ",\n}\n", encoding="utf-8")


def _unreadable_corpus(ws: str) -> None:
    for name in ("decisions/DECISIONS.md", "tasks/TASKS.md", "intelligence/SIGNALS.md"):
        path = Path(ws, name)
        path.unlink(missing_ok=True)
        path.mkdir()


def _damaged_binding(ws: str) -> None:
    Path(ws, ".spec_binding.json").write_text("{not json", encoding="utf-8")


STATES: dict[str, Callable[[str], None]] = {
    "normal": lambda ws: None,
    "malformed_config": _malformed_config,
    "unreadable_corpus": _unreadable_corpus,
    "damaged_binding": _damaged_binding,
    "missing_snapshot": lambda ws: Path(ws, "intelligence", "applied", "20260101-000000").mkdir(parents=True),
}

#: A value per argument name; any other argument gets one by its type.
ARGUMENTS = {
    "proposal_id": "P-20261221-001",
    "receipt_ts": "20260101-000000",
    "reason": "a probe reason",
    "rationale": "a probe rationale",
    "entity": "alpha",
    "limit": 3,
    "mode": "report",
    "metric": "modularity_q16",
    "agent": "generic",
}
PATH_WORDS = ("path", "file", "root", "repo", "fixture", "rules", "dir")


def _argument(name: str, schema: dict[str, Any]) -> Any:
    if name in ARGUMENTS:
        return ARGUMENTS[name]
    kinds = [schema.get("type")] + [part.get("type") for part in schema.get("anyOf", [])]
    if "string" in kinds:
        if any(word in name for word in PATH_WORDS):
            return "absent/probe.md"
        return BLOCK_ID if name.endswith("id") else "probe"
    for kind, value in (("integer", 1), ("number", 0.5), ("boolean", False), ("array", [BLOCK_ID]), ("object", {})):
        if kind in kinds:
            return value
    return "probe"


def _replies(ws: str) -> Iterator[tuple[str, str]]:
    """``(name, reply text)`` of every registered tool and resource; a raised error gives its text."""
    from mind_mem.mcp.server import mcp

    async def _text(call: Any) -> list[str]:
        try:
            result = await call
        except Exception as exc:  # noqa: BLE001 - the library sends the text of any error to the caller
            return [f"Error: {exc}"]
        parts = getattr(result, "contents", None) or result.content
        shown = [getattr(part, "text", None) or getattr(part, "content", "") for part in parts]
        data = getattr(result, "structured_content", None)
        return [
            *shown,
            *([json.dumps(data)] if data and list(data) != ["result"] else []),
            *([data["result"]] if data and "result" in data else []),
        ]

    for tool in asyncio.run(mcp.list_tools()):
        rate_limit._rate_limiters.clear()
        schema = tool.parameters
        needed = {name: _argument(name, schema["properties"][name]) for name in schema.get("required", [])}
        given = {name: _argument(name, found) for name, found in schema["properties"].items()}
        for arguments in (needed, needed | {"reason": given["reason"]} if "reason" in given else given):
            for text in asyncio.run(_text(mcp.call_tool(tool.name, arguments))):
                yield f"tool {tool.name}", str(text)
    uris = [str(found.uri) for found in asyncio.run(mcp.list_resources())]
    uris += [str(found.uri_template).format(entity_type="projects", query="probe") for found in asyncio.run(mcp.list_resource_templates())]
    for uri in uris:
        rate_limit._rate_limiters.clear()
        for text in asyncio.run(_text(mcp.read_resource(uri))):
            yield f"resource {uri}", str(text)


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _diagnostics(text: str) -> list[str]:
    try:
        reply = json.loads(text)
    except ValueError:
        return [text] if text.lstrip().lower().startswith(("error", "failed")) else []
    if not isinstance(reply, dict):
        return []
    return [found for key in reply if key in reply_edge.DIAGNOSTIC_KEYS for found in _strings(reply[key])]


def _roots(ws: str) -> list[str]:
    repository = str(Path(server_roots.__file__).resolve().parents[4])
    given = (ws, repository, sys.prefix, sys.base_prefix, os.path.expanduser("~"), tempfile.gettempdir())
    return sorted({form.replace("\\", "/") for path in given for form in (path, os.path.realpath(path)) if len(form) > 3})


def _leaks(ws: str, replies: list[tuple[str, str]]) -> dict[str, str]:
    roots = _roots(ws)
    return {
        name: found[-300:]
        for name, text in replies
        for found in _diagnostics(text)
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
    monkeypatch.setenv("MIND_MEM_SCOPE", scope)
    STATES[state](ws)
    replies = list(_replies(ws))
    assert not any("Rate limit exceeded" in text for _name, text in replies)
    assert _leaks(ws, replies) == {}


def test_the_sweep_sees_a_path_when_the_edge_is_off(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ServerRoots, "seen_in", lambda _self, _text: False)
    leaks = _leaks(ws, list(_replies(ws)))
    assert {"tool rollback_proposal", "tool approve_apply", "tool arch_check_rules", "tool arch_session_end"} <= set(leaks), sorted(leaks)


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
        assert any(statement in part for part in _strings(held)), (name, text)
    monkeypatch.setattr(ServerRoots, "seen_in", lambda _self, _text: False)
    off = shown()
    assert {name: on[name] for name in ("get_block", "export_memory", "resource")} == {
        name: off[name] for name in ("get_block", "export_memory", "resource")
    }


# --- what the rewrite reads ----------------------------------------------------

WS = "/srv/tenant/ws"


@pytest.fixture()
def roots() -> ServerRoots:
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
    "text", ["/srv/tenant/ws-other/a", "/srv/tenant/ws.bak", "/data/srv/tenant/ws/a", "https://host/srv/tenant/ws", "srv/tenant/ws"]
)
def test_another_path_is_no_root(roots: ServerRoots, text: str) -> None:
    assert roots.hide(text) == text


def test_a_windows_root_is_known_with_each_separator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_roots, "_spellings", lambda path: [path] if path[1:2] == ":" else [])
    roots = ServerRoots("C:\\Users\\x\\ws")
    for text in ("at C:\\Users\\x\\ws\\a", "at C:\\\\Users\\\\x\\\\ws\\\\a", "at C:/Users/x/ws/a", "at \\\\?\\C:\\Users\\x\\ws\\a"):
        assert "Users" not in roots.hide(text) and WORKSPACE_LABEL in roots.hide(text), text
    assert roots.hide("at C:\\Users\\x\\ws2") == "at C:\\Users\\x\\ws2"


def test_a_name_with_a_space_and_an_accent_is_known_in_a_nested_json_and_a_uri() -> None:
    roots = ServerRoots("/srv/té nant/ws")
    for text in ("/srv/té nant/ws/a", "/srv/t\\u00e9 nant/ws/a", "/srv/t\\\\u00e9 nant/ws/a", "/srv/t%C3%A9%20nant/ws/a"):
        assert roots.hide(text) == "<workspace>/a", text


def test_the_folders_of_the_server_are_hidden_and_the_longest_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("ARCH_MIND_BIN", str(tmp_path / "tool" / "arch-mind"))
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


# --- the caller's own spelling ---------------------------------------------------


def test_a_path_of_the_caller_comes_back_in_its_spelling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    ws, vault = str(tmp_path / "ws"), os.path.join(str(tmp_path), "vault")
    text = f"no note in {vault}/n.md, see {ws}/log"
    assert ServerRoots(ws, {"root": "~/vault"}).hide(text) == "no note in ~/vault/n.md, see <workspace>/log"
    assert ServerRoots(ws, {"roots": [vault + "/"]}).hide(text) == f"no note in {vault}/n.md, see <workspace>/log"
    assert ServerRoots(ws, {"reason": f"moved to {vault}, done"}).hide(text) == f"no note in {vault}/n.md, see <workspace>/log"
    assert ServerRoots(ws, {"root": str(tmp_path)}).hide(text) == f"no note in {vault}/n.md, see <workspace>/log"
    assert vault not in ServerRoots(ws, {"root": "vault", "n": 1, "none": None}).hide(text)


def test_a_captured_log_is_cut_between_two_lines() -> None:
    line = f"Workspace: {WS}/x\n"
    text = line * 400
    tail = log_tail(text)
    assert len(tail) <= LOG_TAIL and tail.startswith("Workspace: ") and text.endswith(tail)
    assert log_tail(line) == line and log_tail("x" * LOG_TAIL) == "x" * LOG_TAIL
    assert log_tail("a\n" + "b" * (LOG_TAIL - 1) + "\n") == "b" * (LOG_TAIL - 1) + "\n"
