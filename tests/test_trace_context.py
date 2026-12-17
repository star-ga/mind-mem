# Copyright 2026 STARGA, Inc.
"""P7390: W3C trace context in/out, ids kept out of hashed bytes."""

from __future__ import annotations

import json
import logging
import uuid
from unittest.mock import patch

import pytest

pytest.importorskip("opentelemetry.trace")

from opentelemetry import trace  # noqa: E402

from mind_mem import audit_context as ac  # noqa: E402
from mind_mem import telemetry  # noqa: E402
from mind_mem import trace_context as tc  # noqa: E402

TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
VALID = f"00-{TRACE_ID}-00f067aa0ba902b7-01"
OTHER = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"


def _headers(**kv: str):
    return {k.lower(): v for k, v in kv.items()}.get


def test_parse_accepts_valid_and_rejects_malformed() -> None:
    assert tc.parse_traceparent(VALID) == VALID
    for bad in (
        None,
        "",
        "garbage",
        VALID + "x",
        VALID.upper(),
        "00-" + "0" * 32 + "-00f067aa0ba902b7-01",
        f"00-{TRACE_ID}-" + "0" * 16 + "-01",
        "ff-" + VALID[3:],
        VALID + "\n",
        "A" * 5000,
    ):
        assert tc.parse_traceparent(bad) == "", bad


def test_context_keeps_valid_traceparent_and_drops_malformed() -> None:
    good = ac.context_from_headers(_headers(traceparent=VALID), transport="rest")
    assert good.traceparent == VALID
    bad = ac.context_from_headers(_headers(traceparent="evil\r\nX: y"), transport="rest")
    assert bad.traceparent == ""
    assert "evil" not in repr(bad)
    assert "traceparent" not in bad.outbound_headers()


def test_recall_span_is_child_of_caller_trace() -> None:
    seen: list[int] = []

    @telemetry.traced("recall")
    def fn() -> None:
        seen.append(trace.get_current_span().get_span_context().trace_id)

    with ac.bind_audit_context(ac.context_from_headers(_headers(traceparent=VALID), transport="rest")):
        fn()
    assert seen == [int(TRACE_ID, 16)]
    # positive control: same call without the header does not join that trace
    seen.clear()
    with ac.bind_audit_context(ac.context_from_headers(_headers(), transport="rest")):
        fn()
    assert seen[0] != int(TRACE_ID, 16)


def test_malformed_traceparent_starts_new_trace_and_is_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    seen: list[int] = []
    raw = "00-not-a-trace-SECRETRAW-01"

    @telemetry.traced("recall")
    def fn() -> None:
        seen.append(trace.get_current_span().get_span_context().trace_id)

    with caplog.at_level(logging.DEBUG):
        with ac.bind_audit_context(ac.context_from_headers(_headers(traceparent=raw), transport="rest")) as ctx:
            fn()
            assert raw not in json.dumps(ctx.log_bindings())
    assert seen[0] != int(TRACE_ID, 16)
    assert "SECRETRAW" not in caplog.text


def test_request_id_becomes_span_attribute_and_parent_is_caller() -> None:
    from contextlib import contextmanager
    from unittest.mock import MagicMock

    span = MagicMock()
    started: dict = {}

    class FakeTracer:
        @contextmanager
        def start_as_current_span(self, name, **kwargs):
            started.update(name=name, **kwargs)
            yield span

    @telemetry.traced("recall")
    def fn(query: str) -> None:
        return None

    ctx = ac.context_from_headers(_headers(traceparent=VALID, **{"X-MindMem-Request-Id": "req-1"}), transport="rest")
    with patch.object(telemetry, "_get_tracer", return_value=FakeTracer()), ac.bind_audit_context(ctx):
        fn("secret query text")
    span.set_attribute.assert_called_once_with("mindmem.request_id", "req-1")
    parent = trace.get_current_span(started["context"]).get_span_context()
    assert (parent.trace_id, parent.span_id) == (int(TRACE_ID, 16), int("00f067aa0ba902b7", 16))
    assert "secret query text" not in repr(span.mock_calls)


def test_outbound_headers_forward_trace_context() -> None:
    ctx = ac.context_from_headers(_headers(traceparent=VALID), transport="rest")
    with ac.bind_audit_context(ctx):
        out = ac.outbound_audit_headers()
    assert out["traceparent"].split("-")[1] == TRACE_ID
    assert "X-MindMem-Request-Id" in out
    assert "traceparent" not in ac.outbound_audit_headers()  # no context bound


def test_mcp_meta_traceparent() -> None:
    assert tc.traceparent_from_meta({"traceparent": VALID}) == VALID
    assert tc.traceparent_from_meta({"traceparent": "bad"}) == ""
    assert tc.traceparent_from_meta(None) == ""
    assert tc.traceparent_from_meta({"traceparent": 5}) == ""


def test_off_path_without_otel_parses_nothing() -> None:
    with patch.object(telemetry, "_HAS_OTEL", False), patch.object(tc, "parse_traceparent") as parse:
        ctx = ac.context_from_headers(_headers(traceparent=VALID), transport="rest")
    parse.assert_not_called()
    assert ctx.traceparent == ""
    assert "traceparent" not in ctx.outbound_headers()


def _chain_entry(tmp_path, name: str, trace_header: str | None, content: str = "content A") -> str:
    from mind_mem.hash_chain_v2 import HashChainV2

    headers = _headers(**({"traceparent": trace_header} if trace_header else {}))
    chain = HashChainV2(str(tmp_path / name / "chain.db"))
    fixed_id = uuid.UUID(int=7)  # entry_id is random per call; pin it so hashes compare
    with patch("mind_mem.hash_chain_v2.uuid.uuid4", return_value=fixed_id):
        with ac.bind_audit_context(ac.context_from_headers(headers, transport="rest")):
            entry = chain.append("blk-1", "create", content, timestamp="2026-01-01T00:00:00Z")
    return json.dumps(vars(entry), sort_keys=True, default=str)


def test_chain_identical_under_two_trace_ids(tmp_path) -> None:
    one = _chain_entry(tmp_path, "a", VALID)
    two = _chain_entry(tmp_path, "b", OTHER)
    assert one == two
    assert TRACE_ID not in one
    # positive control: changing one block's content changes the entry
    assert _chain_entry(tmp_path, "c", VALID, content="content B") != one
