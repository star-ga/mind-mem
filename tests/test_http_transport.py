"""Tests for the v3.9 HTTP transport adapter.

Spins the server up against a real (tmp_path) workspace and exercises
each endpoint via stdlib ``http.client``. No external dependencies.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mind_mem.http_transport import (
    AUTH_HEADER,
    MAX_BODY_BYTES,
    PATH_CLEAR,
    PATH_CONSOLIDATE,
    PATH_MEMORIES,
    PATH_QUERY,
    PATH_STATUS,
    PATH_WALKTHROUGH,
    _parse_query_params,
    serve_http,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True, scope="module")
def _one_tier() -> Iterator[None]:
    """These tests drive the admin handlers with one credential, or none: the operator's written choice of one tier."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MIND_MEM_HTTP_SINGLE_TIER", "1")
        yield


def _free_port() -> int:
    """Bind to port 0 and release; the kernel hands us an ephemeral one."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _request(
    port: int,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    token: str | None = None,
    raw_body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    payload: bytes
    if raw_body is not None:
        payload = raw_body
    elif body is not None:
        payload = json.dumps(body).encode("utf-8")
    else:
        payload = b""
    hdrs: dict[str, str] = {"Content-Length": str(len(payload))}
    if payload:
        hdrs["Content-Type"] = "application/json"
    if token:
        hdrs[AUTH_HEADER] = token
    if headers:
        hdrs.update(headers)
    try:
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
        except json.JSONDecodeError:
            parsed = {"_raw": raw.decode("utf-8", "replace")}
        return (resp.status, parsed)
    finally:
        conn.close()


@pytest.fixture
def workspace(tmp_path: Path) -> str:
    """Build a minimal mind-mem workspace and return its path."""
    ws = tmp_path / "ws"
    (ws / "memory").mkdir(parents=True)
    (ws / "intelligence" / "state").mkdir(parents=True)
    (ws / "decisions").mkdir(parents=True)

    config = {
        "version": "3.9.0",
        "workspace_path": str(ws),
        "block_store": {"backend": "markdown"},
    }
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")

    # Drop a single decision block so /memories and /query have data.
    decisions_md = """# Decisions

## D-20260503-001 — example decision
- **Subject:** Test block for HTTP transport
- **Statement:** This is a sample memory used by test_http_transport.
- **Status:** active
- **Timestamp:** 2026-05-03T10:00:00
"""
    # encoding= on BOTH writes above is load-bearing, not decoration. Without
    # it Python encodes with the LOCALE codec, which is cp1252 on the Windows
    # runners, so the em dash on the heading line landed as the single byte
    # 0x97 -- and `delete_block`, which reads the corpus strictly as UTF-8,
    # died on it. Every Windows CI row answered 500 to
    # `DELETE /memories/<missing-id>` where every Linux and macOS row answered
    # 404. Asserted below rather than trusted.
    target = ws / "decisions" / "DECISIONS.md"
    target.write_text(decisions_md, encoding="utf-8")
    assert "—" in decisions_md, "the seed must carry a non-ASCII character or it cannot detect the defect"
    # Bytes, not text: `read_text()` would decode with the same locale codec
    # that wrote the file, so the round trip would agree with itself on
    # Windows and prove nothing. Decoding the raw bytes strictly as UTF-8 is
    # the assertion -- it raises on exactly the byte that reddened CI.
    assert "\u2014" in target.read_bytes().decode("utf-8"), "the seeded corpus file is not UTF-8 on disk"
    return str(ws)


@pytest.fixture
def server_localhost_unauth(workspace):
    """Server bound to 127.0.0.1 with auth disabled — for endpoint testing."""
    port = _free_port()
    thread, stop = serve_http(
        workspace=workspace,
        port=port,
        host="127.0.0.1",
        token=None,
        allow_unauthenticated_localhost=True,
    )
    try:
        yield port, thread
    finally:
        stop()


@pytest.fixture
def server_with_token(workspace):
    """Server with token auth required."""
    port = _free_port()
    thread, stop = serve_http(
        workspace=workspace,
        port=port,
        host="127.0.0.1",
        token="test-secret-12345",
        allow_unauthenticated_localhost=False,
    )
    try:
        yield port, "test-secret-12345"
    finally:
        stop()


# ---------------------------------------------------------------------------
# Helper unit tests
# ---------------------------------------------------------------------------


class TestParseQueryParams:
    def test_no_query(self) -> None:
        base, params = _parse_query_params("/foo")
        assert base == "/foo"
        assert params == {}

    def test_empty_query(self) -> None:
        base, params = _parse_query_params("/foo?")
        assert base == "/foo"
        assert params == {}

    def test_single_param(self) -> None:
        base, params = _parse_query_params("/foo?a=1")
        assert base == "/foo"
        assert params == {"a": "1"}

    def test_multi_param(self) -> None:
        base, params = _parse_query_params("/foo?a=1&b=two&c=")
        assert base == "/foo"
        assert params == {"a": "1", "b": "two", "c": ""}


# ---------------------------------------------------------------------------
# Server bootstrap tests
# ---------------------------------------------------------------------------


class TestServeHttpBootstrap:
    def test_refuses_no_token_no_loopback_bypass(self, workspace) -> None:
        os.environ.pop("MIND_MEM_TOKEN", None)
        with pytest.raises(ValueError, match="MIND_MEM_TOKEN"):
            serve_http(workspace=workspace, port=_free_port(), token=None)

    def test_token_from_env(self, workspace) -> None:
        os.environ["MIND_MEM_TOKEN"] = "env-token-9876"
        port = _free_port()
        try:
            thread, stop = serve_http(workspace=workspace, port=port)
            try:
                # bare GET without token must be rejected
                status, body = _request(port, "GET", PATH_STATUS)
                assert status == 401
            finally:
                stop()
        finally:
            os.environ.pop("MIND_MEM_TOKEN", None)

    def test_empty_workspace_rejected(self) -> None:
        with pytest.raises(ValueError, match="workspace"):
            serve_http(workspace="", token="x")


# ---------------------------------------------------------------------------
# Endpoint tests (auth-disabled server)
# ---------------------------------------------------------------------------


class TestStatusEndpoint:
    def test_status_returns_200(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, body = _request(port, "GET", PATH_STATUS)
        assert status == 200
        assert body["ok"] is True
        assert "workspace" in body
        assert "memory_count" in body
        assert isinstance(body["server_time"], int)

    def test_status_unknown_path_404(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, _ = _request(port, "GET", "/not-an-endpoint")
        assert status == 404


class TestQueryEndpoint:
    def test_missing_query_400(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, body = _request(port, "POST", PATH_QUERY, body={})
        assert status == 400
        assert "query" in body["error"]

    def test_empty_query_400(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, body = _request(port, "POST", PATH_QUERY, body={"query": "   "})
        assert status == 400

    def test_query_returns_results(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, body = _request(port, "POST", PATH_QUERY, body={"query": "test"})
        assert status == 200
        assert body["query"] == "test"
        assert "results" in body
        assert "count" in body

    def test_limit_out_of_range(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, _ = _request(port, "POST", PATH_QUERY, body={"query": "x", "limit": 9999})
        assert status == 400
        status, _ = _request(port, "POST", PATH_QUERY, body={"query": "x", "limit": 0})
        assert status == 400

    def test_limit_non_integer(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, _ = _request(port, "POST", PATH_QUERY, body={"query": "x", "limit": "ten"})
        assert status == 400

    def test_agent_id_must_be_string(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, _ = _request(port, "POST", PATH_QUERY, body={"query": "x", "agent_id": 123})
        assert status == 400

    @pytest.mark.parametrize("agent_id", ("../alice", "/alice", "alice\x00suffix"))
    def test_malformed_agent_id_is_client_error(self, server_localhost_unauth, agent_id: str) -> None:
        port, _ = server_localhost_unauth
        for path, key in ((PATH_QUERY, "query"), (PATH_WALKTHROUGH, "topic")):
            status, body = _request(
                port,
                "POST",
                path,
                body={key: "test", "agent_id": agent_id},
            )
            assert status == 400
            assert body == {"error": "invalid agent_id"}

    def test_persona_unknown_400(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, body = _request(port, "POST", PATH_QUERY, body={"query": "x", "persona": "verbose"})
        assert status == 400
        assert "persona" in body["error"]

    def test_persona_brief_returns_minimal_shape(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, body = _request(port, "POST", PATH_QUERY, body={"query": "test", "persona": "brief"})
        assert status == 200
        assert body.get("persona") == "brief"
        # Even an empty result list is fine; if results came back they must be brief.
        for r in body["results"]:
            assert set(r.keys()) <= {"id", "score", "subject"}

    def test_persona_must_be_string(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, _ = _request(port, "POST", PATH_QUERY, body={"query": "x", "persona": 42})
        assert status == 400


class TestMemoriesEndpoints:
    def test_list_default(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, body = _request(port, "GET", PATH_MEMORIES)
        assert status == 200
        assert "memories" in body
        assert isinstance(body["memories"], list)

    def test_list_active_only(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, body = _request(port, "GET", PATH_MEMORIES + "?active_only=true&limit=10")
        assert status == 200
        assert body["count"] <= 10

    def test_list_limit_invalid(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, _ = _request(port, "GET", PATH_MEMORIES + "?limit=abc")
        assert status == 400

    def test_list_limit_oversize(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, _ = _request(port, "GET", PATH_MEMORIES + "?limit=99999")
        assert status == 400

    def test_delete_invalid_id(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        # path-traversal attempts must be refused
        status, _ = _request(port, "DELETE", "/memories/../etc/passwd")
        assert status in (400, 404)

    def test_delete_missing_id(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, body = _request(port, "DELETE", "/memories/D-20990101-999")
        assert status == 404
        assert body["error"] == "block not found"


class TestACorpusFileTheServerCannotDecode:
    """One legacy-encoded file must not become an anonymous 500.

    This is the Windows failure reproduced on every platform: the runner's
    cp1252 locale wrote an em dash as the single byte 0x97, `delete_block`
    reads the corpus strictly as UTF-8, the ``UnicodeDecodeError`` reached
    the handler's catch-all, and the body said "internal block store error"
    -- which is what a defect looks like, not what a fixable workspace looks
    like. Written as raw bytes so the condition is created directly rather
    than waiting for a locale to create it.
    """

    #: What `"— example"` looks like when a cp1252 writer produced it.
    LEGACY = b"# Decisions\n\n## D-20260503-002 \x97 legacy decision\n- **Status:** active\n"

    @pytest.fixture
    def undecodable(self, workspace: str) -> str:
        path = Path(workspace) / "decisions" / "LEGACY.md"
        path.write_bytes(self.LEGACY)
        # Positive control: the seed really is undecodable, so a 500 below is
        # about the product and not about a file that never existed.
        with pytest.raises(UnicodeDecodeError):
            path.read_bytes().decode("utf-8")
        return str(path)

    @pytest.fixture
    def server(self, workspace, undecodable):
        port = _free_port()
        thread, stop = serve_http(
            workspace=workspace,
            port=port,
            host="127.0.0.1",
            token=None,
            allow_unauthenticated_localhost=True,
        )
        try:
            yield port
        finally:
            stop()

    def test_the_answer_names_the_file_and_the_byte(self, server) -> None:
        status, body = _request(server, "DELETE", "/memories/D-20990101-999")
        assert status == 500, "the fault is the server's own stored data, not the request"
        assert body["code"] == "corpus_encoding"
        assert body["error"] != "internal block store error", "this is the anonymous answer it replaces"
        assert body["file"].endswith("LEGACY.md"), body
        assert "0x97" in body["detail"]
        assert "utf-8" in body["detail"].lower()

    def test_the_answer_is_never_404(self, server) -> None:
        """404 would be a lie: the id could be inside the file we cannot read."""
        status, _ = _request(server, "DELETE", "/memories/D-20990101-999")
        assert status != 404

    def test_no_traceback_reaches_the_client(self, server) -> None:
        status, body = _request(server, "DELETE", "/memories/D-20990101-999")
        assert status == 500
        blob = json.dumps(body)
        for leak in ("Traceback", 'File "', "block_store.py", "http_transport.py", "site-packages"):
            assert leak not in blob, f"{leak!r} leaked into the response body: {blob}"

    def test_a_decodable_corpus_still_answers_404(self, server_localhost_unauth) -> None:
        """Mutation-style control: the 500 is about the bytes, not the route.

        Without it, every assertion above would also pass against a handler
        that answered 500 to every delete.
        """
        port, _ = server_localhost_unauth
        status, body = _request(port, "DELETE", "/memories/D-20990101-999")
        assert status == 404
        assert body["error"] == "block not found"


class TestWalkthroughEndpoint:
    def test_missing_topic_400(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, body = _request(port, "POST", PATH_WALKTHROUGH, body={})
        assert status == 400
        assert "topic" in body["error"]

    def test_returns_steps_list(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, body = _request(port, "POST", PATH_WALKTHROUGH, body={"topic": "test"})
        assert status == 200
        assert "steps" in body
        assert "count" in body
        assert isinstance(body["steps"], list)

    def test_limit_out_of_range(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, _ = _request(port, "POST", PATH_WALKTHROUGH, body={"topic": "x", "limit": 9999})
        assert status == 400


class TestConsolidateEndpoint:
    def test_dry_run(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, body = _request(port, "POST", PATH_CONSOLIDATE, body={"dry_run": True})
        assert status == 200
        assert body["ok"] is True
        assert body["dry_run"] is True


class TestClearEndpoint:
    def test_no_rationale_400(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, body = _request(port, "POST", PATH_CLEAR, body={})
        assert status == 400
        assert "rationale" in body["error"]

    def test_short_rationale_400(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, _ = _request(port, "POST", PATH_CLEAR, body={"rationale": "tooshort", "confirm": "yes-i-really-want-to-clear"})
        assert status == 400

    def test_missing_confirm_400(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, _ = _request(
            port,
            "POST",
            PATH_CLEAR,
            body={"rationale": "Cleaning up after test run abc123"},
        )
        assert status == 400

    def test_full_clear_succeeds(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, body = _request(
            port,
            "POST",
            PATH_CLEAR,
            body={
                "rationale": "End-to-end test wipe of throwaway workspace",
                "confirm": "yes-i-really-want-to-clear",
            },
        )
        assert status == 200
        assert body["ok"] is True
        assert isinstance(body["deleted"], int)


# ---------------------------------------------------------------------------
# Auth + body limit tests
# ---------------------------------------------------------------------------


class TestAuth:
    def test_admin_route_enforcement_follows_operator_configuration(self, workspace, monkeypatch) -> None:
        """One tier is the operator's written choice; configured separation is real beside it."""
        user_token = "user-token-for-route-scope"
        admin_token = "admin-token-for-route-scope"
        monkeypatch.delenv("MIND_MEM_TOKEN", raising=False)
        monkeypatch.delenv("MIND_MEM_TOKENS", raising=False)
        monkeypatch.setenv("MIND_MEM_HTTP_RATE_MAX_CALLS", "0")

        monkeypatch.delenv("MIND_MEM_ADMIN_TOKEN", raising=False)
        port = _free_port()
        _thread, stop = serve_http(workspace=workspace, port=port, host="127.0.0.1", token=user_token)
        try:
            status, body = _request(port, "POST", PATH_CLEAR, token=user_token, body={})
        finally:
            stop()
        assert status == 400 and "rationale" in body["error"], "with one tier chosen, the single token must reach the admin handler"

        monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", admin_token)
        port = _free_port()
        _thread, stop = serve_http(workspace=workspace, port=port, host="127.0.0.1", token=user_token)
        try:
            denied_status, denied_body = _request(port, "POST", PATH_CLEAR, token=user_token, body={})
            missing_status, missing_body = _request(port, "POST", "/not-a-route", token=user_token, body={})
            admitted_status, admitted_body = _request(port, "POST", PATH_CLEAR, token=admin_token, body={})
        finally:
            stop()

        assert (
            (denied_status, denied_body)
            == (missing_status, missing_body)
            == (
                404,
                {"error": "not found", "status": 404},
            )
        )
        assert admitted_status == 400 and "rationale" in admitted_body["error"], (
            "the configured admin credential authenticated but did not reach the admin handler"
        )

    def test_request_without_token_rejected(self, server_with_token) -> None:
        port, _token = server_with_token
        status, _ = _request(port, "GET", PATH_STATUS)
        assert status == 401

    def test_request_with_wrong_token_rejected(self, server_with_token) -> None:
        port, _token = server_with_token
        status, _ = _request(port, "GET", PATH_STATUS, token="not-the-real-token")
        assert status == 401

    def test_request_with_correct_token_accepted(self, server_with_token) -> None:
        port, token = server_with_token
        status, body = _request(port, "GET", PATH_STATUS, token=token)
        assert status == 200
        assert body["ok"] is True


class TestBodyLimits:
    def test_body_too_large_413(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        # The server inspects Content-Length BEFORE reading the body and
        # refuses with 413 if it exceeds MAX_BODY_BYTES — so we can lie
        # about the length to test the gate without sending megabytes
        # (and tripping a broken-pipe race on the client side).
        small = b"{}"
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest("POST", PATH_QUERY)
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(MAX_BODY_BYTES + 1))
            conn.endheaders()
            try:
                conn.send(small)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # server may have already closed; the response is what matters
            try:
                resp = conn.getresponse()
            except (ConnectionResetError, ConnectionAbortedError, http.client.RemoteDisconnected):
                # The server enforced the limit by rejecting the oversized
                # Content-Length and closing the socket. On Windows it can
                # tear the connection down (WinError 10053/10054) before the
                # client reads the 413 body — a torn-down connection after an
                # over-limit Content-Length is itself proof the gate fired,
                # so accept it as success rather than flaking.
                return
            assert resp.status == 413
        finally:
            conn.close()

    def test_invalid_json_body_400(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, _ = _request(port, "POST", PATH_QUERY, raw_body=b"{not valid json}")
        assert status == 400

    def test_non_object_body_400(self, server_localhost_unauth) -> None:
        port, _ = server_localhost_unauth
        status, _ = _request(port, "POST", PATH_QUERY, raw_body=b'["array", "not", "object"]')
        assert status == 400


# ---------------------------------------------------------------------------
# Threading / lifecycle
# ---------------------------------------------------------------------------


class TestLifecycle:
    def test_thread_alive_after_start(self, server_localhost_unauth) -> None:
        port, thread = server_localhost_unauth
        assert isinstance(thread, threading.Thread)
        assert thread.is_alive()

    def test_stop_function_idempotent(self, workspace) -> None:
        port = _free_port()
        thread, stop = serve_http(
            workspace=workspace,
            port=port,
            host="127.0.0.1",
            token=None,
            allow_unauthenticated_localhost=True,
        )
        stop()
        # Calling stop again must not crash
        # (httpd.shutdown is a no-op after server_close; httpd.server_close is too)
        stop()
