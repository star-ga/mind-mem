# Copyright 2026 STARGA, Inc.
"""P7390 acceptance point 1 through every door: a recall called with a valid ``traceparent`` is a child of the
caller's span on REST (header), gRPC (metadata) and MCP (request ``_meta``).

Each test records the arguments the recall span is started with, so it needs only the OTel API (no SDK, no
skip). The control of each door is the same call with no ``traceparent`` (and one malformed): the span starts a
new trace, with no parent context.
"""

from __future__ import annotations

import asyncio
import json
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest

pytest.importorskip("opentelemetry.trace")
from opentelemetry import trace  # noqa: E402

from mind_mem import telemetry  # noqa: E402

TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
SPAN_ID = "00f067aa0ba902b7"
VALID = f"00-{TRACE_ID}-{SPAN_ID}-01"
MALFORMED = "00-not-a-trace-01"


class _Recorder:
    """A tracer that keeps ``(span name, start arguments)`` and yields a mock span."""

    def __init__(self) -> None:
        self.started: list[tuple[str, dict]] = []

    @contextmanager
    def start_as_current_span(self, name: str, **kwargs):
        self.started.append((name, kwargs))
        yield MagicMock()

    def parent_of(self, name: str = "recall") -> tuple[int, int] | None:
        """``(trace id, span id)`` of the parent the *name* span was started under, or None for a new trace."""
        starts = [kw for n, kw in self.started if n == name]
        assert starts, f"no {name!r} span started: {[n for n, _ in self.started]}"
        context = starts[0].get("context")
        if context is None:
            return None
        parent = trace.get_current_span(context).get_span_context()
        return parent.trace_id, parent.span_id


CALLER = (int(TRACE_ID, 16), int(SPAN_ID, 16))


@pytest.fixture
def recorder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    (tmp_path / "decisions").mkdir()
    text = "".join(f"[D-20260101-{n:03d}]\nDate: 2026-01-01\nStatus: active\nStatement: quartz widget item {n}\n\n" for n in range(1, 15))
    (tmp_path / "decisions" / "DECISIONS.md").write_text(text, encoding="utf-8")
    (tmp_path / "mind-mem.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setenv("MIND_MEM_API_KEY_DB", str(tmp_path / "keys.db"))
    for name in ("MIND_MEM_TOKEN", "MIND_MEM_ADMIN_TOKEN", "OIDC_ISSUER", "OIDC_AUDIENCE", "MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(telemetry, "_telemetry_disabled", False)
    rec = _Recorder()
    monkeypatch.setattr(telemetry, "_get_tracer", lambda: rec)
    return rec


# --- REST -------------------------------------------------------------------------------------------

fastapi = pytest.importorskip("fastapi", reason="fastapi not installed")
from fastapi.testclient import TestClient  # noqa: E402

from mind_mem.api import rest  # noqa: E402
from mind_mem.api.api_keys import APIKeyStore  # noqa: E402


def _rest_recall(tmp_path: Path, traceparent: str | None) -> int:
    key = APIKeyStore(str(tmp_path / "keys.db")).create("caller", ["user"])
    headers = {"Authorization": f"Bearer {key}", **({"traceparent": traceparent} if traceparent else {})}
    with TestClient(rest.create_app(str(tmp_path)), raise_server_exceptions=False) as client:
        return client.post("/v1/recall", headers=headers, json={"query": "quartz widget", "limit": 5}).status_code


def test_rest_recall_span_is_a_child_of_the_callers_span(recorder: _Recorder, tmp_path: Path) -> None:
    assert _rest_recall(tmp_path, VALID) == 200
    assert recorder.parent_of() == CALLER


def test_rest_recall_without_or_with_a_malformed_traceparent_starts_a_new_trace(recorder: _Recorder, tmp_path: Path) -> None:
    assert _rest_recall(tmp_path, None) == 200
    assert recorder.parent_of() is None
    recorder.started.clear()
    assert _rest_recall(tmp_path, MALFORMED) == 200
    assert recorder.parent_of() is None


# --- gRPC -------------------------------------------------------------------------------------------


class _GrpcContext:
    def __init__(self, metadata: tuple) -> None:
        self._metadata = metadata

    def invocation_metadata(self) -> tuple:
        return self._metadata


def _grpc_recall(monkeypatch: pytest.MonkeyPatch, metadata: tuple) -> None:
    from mind_mem.api import grpc_server

    monkeypatch.setitem(sys.modules, "grpc", types.ModuleType("grpc"))  # _build_servicer only needs the import to resolve
    reply = grpc_server._build_servicer().Recall({"query": "quartz widget", "limit": 5}, _GrpcContext(metadata))
    assert json.loads(reply["payload"])["count"] > 0


def test_grpc_recall_span_is_a_child_of_the_callers_span(recorder: _Recorder, monkeypatch: pytest.MonkeyPatch) -> None:
    _grpc_recall(monkeypatch, (("traceparent", VALID),))
    assert recorder.parent_of() == CALLER


def test_grpc_recall_without_or_with_a_malformed_traceparent_starts_a_new_trace(
    recorder: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grpc_recall(monkeypatch, ())
    assert recorder.parent_of() is None
    recorder.started.clear()
    _grpc_recall(monkeypatch, (("traceparent", MALFORMED),))
    assert recorder.parent_of() is None


# --- MCP request _meta ------------------------------------------------------------------------------


def _mcp_recall(meta: dict | None) -> dict:
    from mcp.shared.memory import create_connected_server_and_client_session

    from mind_mem.mcp.server import mcp

    async def run() -> dict:
        async with create_connected_server_and_client_session(mcp._mcp_server) as session:
            result = await session.call_tool("recall", {"query": "quartz widget", "limit": 5}, meta=meta)
            return json.loads(result.content[0].text)

    return asyncio.run(run())


def test_mcp_recall_span_is_a_child_of_the_callers_span(recorder: _Recorder) -> None:
    assert _mcp_recall({"traceparent": VALID})["count"] > 0
    assert recorder.parent_of() == CALLER


def test_mcp_recall_without_or_with_a_malformed_traceparent_starts_a_new_trace(recorder: _Recorder) -> None:
    assert _mcp_recall(None)["count"] > 0
    assert recorder.parent_of() is None
    recorder.started.clear()
    assert _mcp_recall({"traceparent": MALFORMED})["count"] > 0
    assert recorder.parent_of() is None
