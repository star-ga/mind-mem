# Copyright 2026 STARGA, Inc.
"""The unbound-session startup event is stdio-only, logged once, and exact.

``main()`` runs with ``mcp.run`` replaced, on the registry-sweep workspace with
a namespace ACL. On stdio the event is logged once, before the server serves.
On HTTP it is not logged: anonymous HTTP under an ACL is refused and logs its
own event (``tests/test_anon_http_gate.py``). Its text states that the ACL does
not restrict the session and points to the reach table; it names no scope.
"""

# ruff: noqa: F811
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from stdio_reach_fixture import add_custom_namespace, is_auth_env
from test_read_surface_acl_tools import ws  # noqa: F401

EVENT = "stdio_session_unbound_under_namespace_acl"
GOVERNANCE = Path(__file__).resolve().parents[1] / "docs" / "governance.md"
#: Scope words the event must not use: the reach is a measured table.
_SCOPE_CLAIMS = re.compile(r"workspace|whole|entire|every namespace|all namespaces|global", re.IGNORECASE)


class _Log:
    def __init__(self, trail: list[tuple[str, str, dict[str, Any]]]) -> None:
        self.trail = trail

    def _add(self, level: str, event: str, fields: dict[str, Any]) -> None:
        self.trail.append((level, event, fields))

    def debug(self, event: str, **fields: Any) -> None:
        self._add("debug", event, fields)

    def info(self, event: str, **fields: Any) -> None:
        self._add("info", event, fields)

    def warning(self, event: str, **fields: Any) -> None:
        self._add("warning", event, fields)

    def error(self, event: str, **fields: Any) -> None:
        self._add("error", event, fields)


@pytest.fixture
def uws(ws: Path) -> Path:  # noqa: F811
    add_custom_namespace(ws)
    return ws


@pytest.fixture
def trail(uws: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, dict[str, Any]]]:
    """Log and ``mcp.run`` calls of ``main()``, in order, on *uws* with no credential."""
    from mind_mem.mcp import server
    from mind_mem.mcp.infra import local_door
    from mind_mem.mcp.infra.http_auth import ALLOW_UNAUTH_ENV

    monkeypatch.setattr(local_door, "_local", None)  # main() says it

    for var in [k for k in os.environ if is_auth_env(k)]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(ALLOW_UNAUTH_ENV, "")  # main() sets it; monkeypatch restores it
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(uws))
    got: list[tuple[str, str, dict[str, Any]]] = []
    monkeypatch.setattr(server, "_log", _Log(got))
    monkeypatch.setattr(server.mcp, "auth", getattr(server.mcp, "auth", None), raising=False)  # main() may install a verifier
    monkeypatch.setattr(server.mcp, "run", lambda **kw: got.append(("run", "mcp.run", kw)))
    return got


def _main(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    from mind_mem.mcp import server

    monkeypatch.setattr(sys, "argv", ["mind-mem-mcp", *argv])
    server.main()


def _events(trail: list[tuple[str, str, dict[str, Any]]]) -> list[str]:
    return [event for _level, event, _fields in trail]


def test_main_on_stdio_logs_the_event_once_before_it_serves(trail: list, monkeypatch: pytest.MonkeyPatch) -> None:
    _main(monkeypatch)
    events = _events(trail)
    assert events.count(EVENT) == 1, events
    assert events.index(EVENT) < events.index("mcp.run"), events
    assert [kw for level, _e, kw in trail if level == "run"] == [{}], "stdio main() must call mcp.run() with no transport"
    assert [level for level, e, _f in trail if e == EVENT] == ["warning"]
    assert _is_local() is True


def _is_local() -> bool | None:
    from mind_mem.mcp.infra import local_door

    return local_door.is_local()


def _other_transports() -> list[str]:
    from mind_mem.mcp.server import TRANSPORTS

    return [t for t in TRANSPORTS if t != "stdio"]


def test_there_is_another_transport_to_check() -> None:
    from mind_mem.mcp.server import TRANSPORTS

    assert "stdio" in TRANSPORTS and _other_transports(), TRANSPORTS


@pytest.mark.parametrize("transport", _other_transports())
def test_main_on_any_other_transport_logs_no_event(transport: str, trail: list, monkeypatch: pytest.MonkeyPatch) -> None:
    _main(monkeypatch, "--transport", transport, "--allow-unauthenticated-localhost")
    events = _events(trail)
    assert [kw.get("transport") for level, _e, kw in trail if level == "run"] == [transport], "positive control: main() served"
    assert EVENT not in events, events
    assert _is_local() is False, "its callers come over a network"


@pytest.mark.parametrize("transport", ["http", "sse", "streamable-http", "", "STDIO", " stdio"])
def test_the_notice_is_silent_for_every_transport_but_stdio(uws: Path, transport: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp import server

    got: list[tuple[str, str, dict[str, Any]]] = []
    monkeypatch.setattr(server, "_log", _Log(got))
    assert server._notice_unbound_stdio_under_acl(str(uws), transport) is False
    assert got == []
    assert server._notice_unbound_stdio_under_acl(str(uws), "stdio") is True, "positive control"


def test_the_event_text_states_no_restriction_and_points_to_the_reach_table(uws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp import server

    got: list[tuple[str, str, dict[str, Any]]] = []
    monkeypatch.setattr(server, "_log", _Log(got))
    assert server._notice_unbound_stdio_under_acl(str(uws), "stdio") is True
    [(_level, _event, fields)] = got
    detail = fields["detail"]
    assert set(fields) == {"detail", "acl_state"}, fields
    assert fields["acl_state"] == "valid", fields
    assert "the ACL does not restrict this session" in detail, detail
    assert "reach table in docs/governance.md (L3)" in detail, detail
    assert not _SCOPE_CLAIMS.search(detail), f"scope claim in the event text: {detail!r}"


def test_the_reach_table_the_event_points_to_is_in_section_l3() -> None:
    text = GOVERNANCE.read_text(encoding="utf-8")
    l3 = text[text.index("## L3") : text.index("\n## ", text.index("## L3") + 1)]
    assert "| Namespace classes reached | Tools and resources |" in l3
    assert EVENT in l3


def test_the_event_names_an_invalid_acl(uws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp import server

    got: list[tuple[str, str, dict[str, Any]]] = []
    monkeypatch.setattr(server, "_log", _Log(got))
    (uws / "mind-mem-acl.json").write_text("{ truncated", encoding="utf-8")
    assert server._notice_unbound_stdio_under_acl(str(uws), "stdio") is True
    [(_level, _event, fields)] = got
    assert fields["acl_state"] == "invalid", fields
