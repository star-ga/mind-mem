# Copyright 2026 STARGA, Inc.
"""P7390: the onward traceparent, the exact vector providers, and the sampler input guards."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from mind_mem import recall_replay as rr
from mind_mem import telemetry
from mind_mem import trace_context as tc
from tests.test_recall_replay import FORWARD, GOOD, _record, _replay
from tests.test_recall_replay_guards import FLAG_ON, _quartz, _rows

RECEIVED = "00-" + "a" * 32 + "-" + "b" * 16 + "-01"


# --- the onward traceparent ---------------------------------------------------------------------


def test_the_active_span_is_sent_onward_in_place_of_the_received_one() -> None:
    from opentelemetry import trace
    from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

    span = NonRecordingSpan(SpanContext(trace_id=0x1234, span_id=0x99, is_remote=False, trace_flags=TraceFlags(1)))
    with trace.use_span(span):
        assert tc.onward_trace_headers(RECEIVED) == {"traceparent": f"00-{0x1234:032x}-{0x99:016x}-01"}


def test_with_no_active_span_the_received_traceparent_is_sent_on() -> None:
    assert tc.current_traceparent() == ""
    assert tc.onward_trace_headers(RECEIVED) == {"traceparent": RECEIVED}
    assert tc.onward_trace_headers("") == {}


def test_without_otel_nothing_is_sent_onward() -> None:
    with patch.object(telemetry, "_HAS_OTEL", False):
        assert tc.onward_trace_headers(RECEIVED) == {}


def test_the_outbound_audit_headers_carry_the_active_span() -> None:
    from opentelemetry import trace
    from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

    from mind_mem import audit_context as ac

    ctx = ac.context_from_headers({"traceparent": RECEIVED}.get, transport="rest")
    assert ctx.traceparent == RECEIVED
    span = NonRecordingSpan(SpanContext(trace_id=0x77, span_id=0x55, is_remote=False, trace_flags=TraceFlags(0)))
    with trace.use_span(span):
        assert ctx.outbound_headers()["traceparent"] == f"00-{0x77:032x}-{0x55:016x}-00"


# --- the exact vector providers --------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["local", "llama_cpp"])
def test_each_exact_provider_is_replayed(tmp_path, provider) -> None:
    ws = _record(tmp_path, [b["_id"] for b in GOOD][:10])
    report = _replay(ws, FORWARD, provider=lambda _ws: provider)
    assert report["status"] != "unverified" and report["verified"] == 1, report


@pytest.mark.parametrize("provider", ["pinecone", "qdrant", "weaviate", "chroma", "LOCAL", ""])
def test_an_approximate_or_unknown_provider_is_unverified(tmp_path, provider) -> None:
    ws = _record(tmp_path, [b["_id"] for b in GOOD][:10])
    report = _replay(ws, FORWARD, provider=lambda _ws: provider)
    assert (report["status"], report["reason"]) == ("unverified", "vector_provider_not_exact")


def test_the_workspace_provider_is_read_from_the_config(tmp_path) -> None:
    (tmp_path / "mind-mem.json").write_text(json.dumps({"recall": {"provider": "pinecone"}}), encoding="utf-8")
    ws = _record(tmp_path, [b["_id"] for b in GOOD][:10])
    assert _replay(ws, FORWARD)["reason"] == "vector_provider_not_exact"


# --- the sampling rate ---------------------------------------------------------------------------


def _rate_ws(tmp_path: Path, rate: object) -> str:
    text = '{"recall": {"replay_sample": {"enabled": true, "rate": ' + rate + "}}}" if isinstance(rate, str) else ""
    (tmp_path / "mind-mem.json").write_text(text, encoding="utf-8")
    return str(tmp_path)


@pytest.mark.parametrize("rate", ["Infinity", "-Infinity", "NaN", "true", "false", '"0.5"', "null"])
def test_a_rate_that_is_not_a_finite_number_turns_sampling_off(tmp_path, rate) -> None:
    assert rr._sampling_rate(_rate_ws(tmp_path, rate)) == 0.0


@pytest.mark.parametrize(("rate", "expected"), [("0.25", 0.25), ("1", 1.0), ("0", 0.0)])
def test_a_finite_rate_is_kept(tmp_path, rate, expected) -> None:
    assert rr._sampling_rate(_rate_ws(tmp_path, rate)) == expected


def test_an_infinite_rate_samples_no_served_recall(tmp_path, monkeypatch) -> None:
    from mind_mem.mcp.tools.recall import _recall_impl

    ws = _quartz(tmp_path, None)
    _rate_ws(tmp_path, "Infinity")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    assert json.loads(_recall_impl(query="quartz widget", limit=10))["count"] > 0
    assert not os.path.exists(rr.sample_path(ws))


def test_the_config_scan_is_not_repeated_for_an_unchanged_file(tmp_path, monkeypatch) -> None:
    ws = _quartz(tmp_path, {"recall": {"replay_samplx": {"enabled": True}}})  # the same size as FLAG_ON
    os.utime(tmp_path / "mind-mem.json", ns=(10**18, 10**18))  # written long before the scan
    opened: list[str] = []
    real_open = open

    def counting_open(path, *args, **kwargs):
        if str(path).endswith("mind-mem.json"):
            opened.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", counting_open)
    for _ in range(5):
        assert rr._sampling_rate(ws) == 0.0
    assert len(opened) == 1
    (tmp_path / "mind-mem.json").write_text(json.dumps(FLAG_ON), encoding="utf-8")
    os.utime(tmp_path / "mind-mem.json", ns=(10**18 + 1, 10**18 + 1))
    assert rr._sampling_rate(ws) == 1.0  # a changed file of the same size is scanned again


def test_a_file_written_just_now_is_scanned_on_every_call(tmp_path, monkeypatch) -> None:
    """A same-size edit inside one file-time tick keeps the stamp, so a fresh scan is never trusted."""
    ws = _quartz(tmp_path, {"recall": {"replay_samplx": {"enabled": True}}})
    stamp = (tmp_path / "mind-mem.json").stat().st_mtime_ns
    assert rr._sampling_rate(ws) == 0.0
    (tmp_path / "mind-mem.json").write_text(json.dumps(FLAG_ON), encoding="utf-8")
    os.utime(tmp_path / "mind-mem.json", ns=(stamp, stamp))
    assert rr._sampling_rate(ws) == 1.0


# --- the MCP envelope and the limit ----------------------------------------------------------------


def _stub(envelope: dict):
    def recall_stub(query: str, limit: int = 10, scoring_instant: str = "", agent_id: str = "") -> str:
        return json.dumps(envelope)

    return rr.replay_sampled_mcp(recall_stub)


def test_an_envelope_with_an_error_is_never_recorded(tmp_path, monkeypatch) -> None:
    ws = _quartz(tmp_path, FLAG_ON)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    _stub({"error": "denied", "results": [{"_id": "D-20260101-001"}]})(query="quartz", limit=10)
    assert not os.path.exists(rr.sample_path(ws))
    _stub({"results": [{"_id": "D-20260101-001"}]})(query="quartz", limit=10)  # positive control
    assert [row["served"] for row in _rows(ws)] == [["D-20260101-001"]]


@pytest.mark.parametrize("limit", [0, -3, True])
def test_a_limit_that_is_not_a_positive_integer_is_not_plain(tmp_path, monkeypatch, limit) -> None:
    ws = _quartz(tmp_path, FLAG_ON)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    _stub({"results": [{"_id": "D-20260101-001"}]})(query="quartz", limit=limit)
    assert _rows(ws) == [{"entry": "mcp", "dropped": rr.NOT_PLAIN}]


def test_a_limit_of_one_is_plain(tmp_path, monkeypatch) -> None:
    ws = _quartz(tmp_path, FLAG_ON)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    _stub({"results": [{"_id": "D-20260101-001"}]})(query="quartz", limit=1)
    assert [(row["limit"], row["served"]) for row in _rows(ws)] == [(1, ["D-20260101-001"])]
