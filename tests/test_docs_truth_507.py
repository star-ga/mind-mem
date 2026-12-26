# Copyright 2026 STARGA, Inc.
"""Public sentences that have to match the v5.0.6 tree.

Each test pins a fact in the source and the sentence that has to agree
with it. Before the edit, the sentence was false, so the test was red
on tag v5.0.6.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def between(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    stop = text.index(end, begin + len(start))
    return text[begin:stop]


def test_grpc_audit_headers_are_on_the_call_path() -> None:
    grpc = read("src/mind_mem/api/grpc_server.py")
    assert "def audit_context_from_metadata" in grpc
    assert grpc.count("with bind_call_context(context):") == 3
    federation = read("src/mind_mem/v4/federation_client.py")
    assert "outbound_audit_headers()" in federation
    group_d = between(read("ROADMAP.md"), "### Group D — Network hardening", "### Group B — Knowledge graph")
    assert "gRPC parity TODO" not in group_d
    assert "audit_context_from_metadata" in group_d
    assert "bind_call_context" in group_d
