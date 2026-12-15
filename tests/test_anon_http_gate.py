# Copyright 2026 STARGA, Inc.
"""The anonymous MCP HTTP gate in process: every reader of the auth snapshot refuses.

With the process fact held (:func:`mind_mem.mcp.infra.anon_http.serving`) and a
namespace ACL configured, every registered tool and resource answers the
refusal, ``_get_request_scope`` answers ``deny`` and ``authenticated_agent_id``
raises. ``main()`` holds the fact only while it serves HTTP with no token, and
logs the start event once, before it serves.
"""

# ruff: noqa: F811
from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from stdio_reach_fixture import add_custom_namespace, classes_in, is_auth_env
from test_read_surface_acl_enumeration import QUERY, _read_resource, _tools
from test_read_surface_acl_tools import ws  # noqa: F401
from test_stdio_unbound_reach import RESOURCES

from mind_mem.mcp.infra import anon_http
from mind_mem.mcp.infra.http_auth import ALLOW_UNAUTH_ENV
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.read_authz import WORKSPACE_LEVEL_TRANSPORT_REFUSAL

REFUSAL = json.dumps({"error": WORKSPACE_LEVEL_TRANSPORT_REFUSAL})
EVENT = "anonymous_local_reads_refused_under_namespace_acl"


@pytest.fixture
def uws(ws: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    for var in [k for k in os.environ if is_auth_env(k)]:
        monkeypatch.delenv(var, raising=False)
    add_custom_namespace(ws)
    return ws


@pytest.fixture
def anonymous(uws: Path) -> Iterator[Path]:
    with anon_http.serving(anonymous=True), use_workspace(str(uws)):
        yield uws


def _recall() -> str:
    return str(_tools()["recall"](query=QUERY, limit=50))


def test_every_registered_tool_answers_the_refusal(anonymous: Path) -> None:
    tools = _tools()
    assert len(tools) > 100, "the registry looks truncated"
    bodies = {name: str(fn()) for name, fn in tools.items()}
    wrong = {name: body[:120] for name, body in bodies.items() if body != REFUSAL}
    assert not wrong, wrong


@pytest.mark.parametrize("uri", RESOURCES)
def test_every_resource_answers_the_refusal(anonymous: Path, uri: str) -> None:
    got = _read_resource(anonymous, None, uri)
    assert json.loads(got) == [REFUSAL], got[:300]


def test_the_scope_reader_denies_and_the_principal_reader_raises(anonymous: Path) -> None:
    from mind_mem.mcp.infra.acl import _get_request_scope, authenticated_agent_id

    assert _get_request_scope() == "deny"
    with pytest.raises(ValueError):
        authenticated_agent_id()


def test_refusal_logs_acl_denied_with_its_own_reason(anonymous: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(anon_http._log, "warning", lambda event, **kw: calls.append((event, kw)))
    assert _recall() == REFUSAL
    assert calls == [("acl_denied", {"tool": "recall", "reason": anon_http.REFUSAL_REASON})], calls


def test_positive_control_without_the_process_fact_the_caller_is_unbound(uws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.infra.acl import _get_request_scope, authenticated_agent_id

    monkeypatch.setenv(ALLOW_UNAUTH_ENV, "1")  # a stdio server may inherit it: it is not the process fact
    with use_workspace(str(uws)):
        assert "root" in classes_in(_recall())
        assert _get_request_scope() is None and authenticated_agent_id() is None


def test_without_an_acl_the_anonymous_caller_keeps_the_unbound_reach(anonymous: Path) -> None:
    (anonymous / "mind-mem-acl.json").unlink()
    assert classes_in(_recall()) == {"root", "custom"}


@pytest.mark.parametrize("acl", [{"agents": []}, {"default_policy": "deny"}, "not json"])
def test_an_invalid_or_deny_acl_refuses(anonymous: Path, acl: object) -> None:
    text = acl if isinstance(acl, str) else json.dumps(acl)
    (anonymous / "mind-mem-acl.json").write_text(text, encoding="utf-8")
    assert _recall() == REFUSAL


def test_a_bound_transport_caller_is_not_refused(anonymous: Path) -> None:
    from mind_mem.audit_context import bind_current_agent

    with bind_current_agent("eve"):
        got = _recall()
    assert got != REFUSAL and classes_in(got) <= {"shared"}, got[:300]


def test_the_fact_is_restored_after_serving() -> None:
    assert anon_http._anonymous_http is False
    with anon_http.serving(anonymous=True):
        assert anon_http._anonymous_http is True
    assert anon_http._anonymous_http is False


# --- main(): the process fact and the start event ----------------------------------


class _Log:
    def __init__(self) -> None:
        self.trail: list[tuple[str, str, dict[str, Any]]] = []

    def __getattr__(self, level: str) -> Any:
        return lambda event, **kw: self.trail.append((level, event, kw))


def _main(uws: Path, monkeypatch: pytest.MonkeyPatch, *argv: str) -> tuple[_Log, list[bool]]:
    from mind_mem.mcp import server

    log, held = _Log(), []
    monkeypatch.setenv(ALLOW_UNAUTH_ENV, "")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(uws))
    monkeypatch.setattr(server, "_log", log)
    monkeypatch.setattr(server.mcp, "auth", getattr(server.mcp, "auth", None), raising=False)  # main() may install a verifier
    monkeypatch.setattr(server.mcp, "run", lambda **kw: (held.append(anon_http._anonymous_http), log.trail.append(("run", "mcp.run", kw))))
    monkeypatch.setattr(sys, "argv", ["mind-mem-mcp", *argv])
    server.main()
    return log, held


ANON = ("--transport", "http", "--allow-unauthenticated-localhost")


def test_main_anonymous_http_logs_the_event_once_before_it_serves(uws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log, held = _main(uws, monkeypatch, *ANON)
    events = [e for _l, e, _k in log.trail]
    assert events.count(EVENT) == 1 and events.index(EVENT) < events.index("mcp.run"), events
    [(level, fields)] = [(lvl, kw) for lvl, e, kw in log.trail if e == EVENT]
    assert level == "warning" and fields == {"detail": anon_http.START_DETAIL}
    assert "namespace_acl_invalid" not in events and "stdio_session_unbound_under_namespace_acl" not in events
    assert held == [True] and anon_http._anonymous_http is False


def test_main_anonymous_http_with_an_invalid_acl_logs_both_events(uws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (uws / "mind-mem-acl.json").write_text("{", encoding="utf-8")
    events = [e for _l, e, _k in _main(uws, monkeypatch, *ANON)[0].trail]
    assert events.count("namespace_acl_invalid") == 1 and events.count(EVENT) == 1, events


def test_main_anonymous_http_without_an_acl_logs_no_event(uws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (uws / "mind-mem-acl.json").unlink()
    log, held = _main(uws, monkeypatch, *ANON)
    assert EVENT not in [e for _l, e, _k in log.trail] and held == [True]


def test_main_with_a_token_or_on_stdio_holds_no_fact_and_logs_no_event(uws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log, held = _main(uws, monkeypatch)
    assert held == [False] and EVENT not in [e for _l, e, _k in log.trail]
    monkeypatch.setenv("MIND_MEM_TOKEN", "t" * 40)
    log, held = _main(uws, monkeypatch, "--transport", "http")
    assert held == [False] and EVENT not in [e for _l, e, _k in log.trail]


def test_the_start_detail_names_the_scope_and_the_remedy() -> None:
    detail = anon_http.START_DETAIL
    for words in ("every tool call", "resource read", "MIND_MEM_TOKEN", "bearer", "mind-mem-user", "mind-mem-acl.json", "stdio"):
        assert words in detail, words
    assert "403" not in detail and "API key" not in detail


def test_the_registry_is_the_one_swept() -> None:
    from mind_mem.mcp.server import mcp

    assert len(asyncio.run(mcp.list_tools())) == len(_tools())
