"""Deployment builders and door adapters for the M2 deployment matrix.

One workspace per backend holds the same four blocks (workspace, shared,
agent and declared custom root).  Each door adapter answers the same three
questions for one (namespace, caller) pair: the direct get by id, a keyword
search, and a broad search.  Nothing here asserts; ``test_m2_deployment_matrix``
compares the probes with the declared policy.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from mind_mem.init_workspace import init

BROAD_QUERY = "mxprobe"
PG_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN")
PASSPHRASE = "m2-deployment-matrix-passphrase"
TOKENS = {"owner": "tok-m2-alice-000000000000", "other": "tok-m2-bob-00000000000000"}
PRINCIPAL = {"owner": "alice", "other": "bob"}
# the one credential the shipped server maps (MIND_MEM_TOKEN -> sub "mind-mem-user")
SHIPPED_TOKEN = "tok-m2-shipped-000000000000"
SHIPPED_TOKENS = {"shipped": SHIPPED_TOKEN, "wrongtoken": "tok-m2-wrong-0000000000000"}


@dataclass(frozen=True)
class Ns:
    """One namespace of the fixture: where it lives and how it is declared."""

    selector: str
    block_id: str
    term: str
    source: str
    policy: str


NAMESPACES: dict[str, Ns] = {
    "workspace": Ns("workspace", "D-MXWS-1", "mxwsterm", "decisions/DECISIONS.md", "searchable"),
    "shared": Ns("shared", "D-MXSH-1", "mxshterm", "shared/decisions/DECISIONS.md", "searchable"),
    "agent": Ns("agents/alice", "D-MXAG-1", "mxagterm", "agents/alice/decisions/DECISIONS.md", "searchable"),
    "custom": Ns("custom", "D-MXCU-1", "mxcuterm", "custom/decisions/DECISIONS.md", "direct-only"),
}

ACL = {
    "default_policy": "deny",
    "agents": {
        "alice": {
            "namespaces": ["shared", "agents/alice", "custom"],
            "read": ["decisions", "shared", "agents/alice", "custom"],
            "write": [],
        },
        "bob": {"namespaces": ["shared"], "read": ["shared"], "write": []},
        "mind-mem-user": {"namespaces": ["shared"], "read": ["shared"], "write": []},
    },
}


@dataclass(frozen=True)
class Probe:
    """What one door answered.

    ``direct`` is found, miss (the door's explicit not-found answer), refused
    (401) or error (any other answer, such as a 5xx).  A part that was not
    asked for stays ``unprobed`` / ``None`` so an assertion on it fails loudly.
    """

    direct: str = "unprobed"
    keyword: tuple[tuple[str, float], ...] | None = None
    broad: tuple[tuple[str, float], ...] | None = None


@dataclass
class Deployment:
    """A built workspace plus the served doors that read it."""

    backend: str
    workspace: str
    rest_client: Any = None
    http_port: int = 0
    shipped_port: int = 0
    test_verifier: Any = None
    shipped_verifier: Any = None
    rest_keys: dict[str, str] = field(default_factory=dict)


def _statement(ns: Ns) -> str:
    return f"{ns.term} {BROAD_QUERY} namespace matrix fixture"


def _markdown_block(ns: Ns) -> str:
    return f"[{ns.block_id}]\nType: Decision\nStatement: {_statement(ns)}\nStatus: active\n\n"


def _write_config(ws: Path, backend: str, extra_store: dict[str, Any] | None = None) -> None:
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config["recall"]["namespace_properties"]["custom"] = {"reachability": "direct-only", "floor": "none"}
    config.setdefault("limits", {})["rate_limit_calls_per_minute"] = 100000
    if backend.startswith("encrypted"):
        config["block_store"] = {"backend": "encrypted"}
    if extra_store is not None:
        config["block_store"] = extra_store
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    (ws / "mind-mem-acl.json").write_text(json.dumps(ACL), encoding="utf-8")


def _fill_files(ws: Path) -> None:
    for ns in NAMESPACES.values():
        path = ws / ns.source
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(_markdown_block(ns))


def _encrypt_files(ws: Path) -> None:
    from mind_mem.encryption import EncryptionManager, has_magic

    manager = EncryptionManager(str(ws), PASSPHRASE)
    for ns in NAMESPACES.values():
        manager.encrypt_file(str(ws / ns.source))
        assert has_magic((ws / ns.source).read_bytes()), f"{ns.source} is not ciphertext"


def pg_unavailable_reason() -> str | None:
    """Why the PostgreSQL cells cannot run here, or None when they can."""
    if not PG_DSN:
        return "NOT_RUN: MIND_MEM_TEST_PG_DSN is not set"
    try:
        import psycopg

        psycopg.connect(PG_DSN, connect_timeout=3).close()
    except Exception as exc:  # any connect failure means the cell did not run
        return f"NOT_RUN: no live PostgreSQL at MIND_MEM_TEST_PG_DSN ({type(exc).__name__})"
    return None


@contextlib.contextmanager
def _postgres_blocks(ws: Path) -> Iterator[str]:
    """Write the four blocks into a scratch schema; drop the schema afterwards."""
    import psycopg

    from mind_mem.block_store_postgres import PostgresBlockStore
    from mind_mem.governance_gate import get_gate

    schema = f"mm_m2_{uuid.uuid4().hex[:12]}"
    _write_config(ws, "postgres", {"backend": "postgres", "dsn": PG_DSN, "schema": schema})
    store = PostgresBlockStore(dsn=PG_DSN, schema=schema, workspace=str(ws))
    try:
        store._ensure_schema()
        with get_gate(str(ws)).admit_proposal(proposal_id="M2-MATRIX", content="[]", actor="pytest"):
            for ns in NAMESPACES.values():
                store.write_block({"_id": ns.block_id, "_source_file": ns.source, "Statement": _statement(ns), "Status": "active"})
        yield schema
    finally:
        store.close()
        conn = psycopg.connect(PG_DSN)
        conn.autocommit = True
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        conn.close()


def build_workspace(backend: str, root: Path) -> Iterator[Path]:
    """Create the workspace for *backend*; PostgreSQL blocks live in a scratch schema."""
    ws = root / f"m2-{backend}"
    init(str(ws))
    if backend == "postgres":
        with _postgres_blocks(ws):
            yield ws
        return
    _write_config(ws, backend)
    _fill_files(ws)
    if backend.startswith("encrypted"):
        _encrypt_files(ws)
    if backend == "encrypted-indexed":  # the indexed leg over sealed files: the index holds none, the scan serves
        from mind_mem.sqlite_index import build_index

        build_index(str(ws), incremental=False)
    yield ws


# --------------------------------------------------------------------------
# doors
# --------------------------------------------------------------------------


def _hits(payload: Any) -> tuple[tuple[str, float], ...]:
    rows = payload.get("results", []) if isinstance(payload, dict) else payload
    return tuple((str(h["_id"]), float(h["score"])) for h in rows if isinstance(h, dict) and h.get("_id"))


def _direct(payload: Any, block_id: str) -> str:
    """found, miss (an explicit ``found: false`` body) or error (anything else)."""
    if not isinstance(payload, dict):
        return "error"
    if payload.get("found") is True and payload.get("block", {}).get("_id") == block_id:
        return "found"
    return "miss" if payload.get("found") is False else "error"


def probe_inprocess(dep: Deployment, caller: str, ns: Ns, parts: str = "all") -> Probe:
    """The MCP tools called as functions, the way the stdio server calls them.  *parts*: direct, search or all."""
    from mind_mem.audit_context import bind_current_agent
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.memory_ops import get_block
    from mind_mem.mcp.tools.recall import recall

    agent = PRINCIPAL.get(caller)
    with bind_current_agent(agent), use_workspace(dep.workspace):
        direct = _direct(json.loads(get_block(ns.block_id, namespace=ns.selector)), ns.block_id) if parts != "search" else "unprobed"
        keyword = _hits(json.loads(recall(ns.term, limit=50))) if parts != "direct" else None
        broad = _hits(json.loads(recall(BROAD_QUERY, limit=50))) if parts != "direct" else None
    return Probe(direct, keyword, broad)


async def _mcp_calls(port: int, token: str | None, ns: Ns, parts: str) -> Probe:
    from fastmcp import Client
    from fastmcp.client.transports import StreamableHttpTransport

    headers = {"Authorization": f"Bearer {token}"} if token else None
    async with Client(StreamableHttpTransport(f"http://127.0.0.1:{port}/mcp", headers=headers)) as client:

        async def call(name: str, args: dict[str, Any]) -> Any:
            result = await client.call_tool(name, args, raise_on_error=False)
            return json.loads(result.content[0].text)

        direct = "unprobed"
        if parts != "search":
            direct = _direct(await call("get_block", {"block_id": ns.block_id, "namespace": ns.selector}), ns.block_id)
        keyword = broad = None
        if parts != "direct":
            keyword = _hits(await call("recall", {"query": ns.term, "limit": 50}))
            broad = _hits(await call("recall", {"query": BROAD_QUERY, "limit": 50}))
    return Probe(direct, keyword, broad)


def _http_probe(port: int, token: str | None, ns: Ns, parts: str) -> Probe:
    import httpx

    try:
        return asyncio.run(_mcp_calls(port, token, ns, parts))
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != 401:
            raise
        refused_search = None if parts == "direct" else ()
        return Probe("unprobed" if parts == "search" else "refused", refused_search, refused_search)


def probe_mcp_http(dep: Deployment, caller: str, ns: Ns, parts: str = "all") -> Probe:
    """FastMCP streamable HTTP with a test-built bearer token map (alice, bob); no token is refused."""
    return _http_probe(dep.http_port, TOKENS.get(caller), ns, parts)


def probe_mcp_http_shipped(dep: Deployment, caller: str, ns: Ns, parts: str = "all") -> Probe:
    """The same transport, with the token map that ``_build_http_auth_tokens()`` builds from MIND_MEM_TOKEN."""
    return _http_probe(dep.shipped_port, SHIPPED_TOKENS.get(caller), ns, parts)


def _rest_direct(client: Any, headers: dict[str, str], ns: Ns) -> str:
    """refused (401), found (200), miss (404 with a ``found: false`` body) or error (any other status)."""
    got = client.get(f"/v1/block/{ns.block_id}", headers=headers, params={"namespace": ns.selector})
    if got.status_code == 401:
        return "refused"
    if got.status_code == 200:
        return _direct(got.json(), ns.block_id)
    detail = got.json().get("detail") if got.status_code == 404 else None
    return "miss" if _direct(detail, ns.block_id) == "miss" else "error"


def probe_rest(dep: Deployment, caller: str, ns: Ns, parts: str = "all") -> Probe:
    """The FastAPI app: ``GET /v1/block/{id}?namespace=`` and ``POST /v1/recall`` with an API key."""
    headers = {"Authorization": f"Bearer {dep.rest_keys[caller]}"} if caller in dep.rest_keys else {}
    client = dep.rest_client
    direct = _rest_direct(client, headers, ns) if parts != "search" else "unprobed"
    if parts == "direct":
        return Probe(direct)
    key = client.post("/v1/recall", headers=headers, json={"query": ns.term, "limit": 50})
    wide = client.post("/v1/recall", headers=headers, json={"query": BROAD_QUERY, "limit": 50})
    if key.status_code == 401 and wide.status_code == 401:
        return Probe(direct, (), ())
    assert key.status_code == 200 and wide.status_code == 200, (key.status_code, wide.status_code)
    return Probe(direct, _hits(key.json()), _hits(wide.json()))


PROBES = {"mcp_inprocess": probe_inprocess, "mcp_http": probe_mcp_http, "rest": probe_rest}


# --------------------------------------------------------------------------
# served deployment
# --------------------------------------------------------------------------


@contextlib.contextmanager
def serve(backend: str, ws: Path, mp: pytest.MonkeyPatch) -> Iterator[Deployment]:
    """Bind the workspace, start the MCP HTTP server and the REST app, hand back both."""
    from fastapi.testclient import TestClient
    from fastmcp.server.auth import StaticTokenVerifier

    from mind_mem.api import rest
    from mind_mem.api.api_keys import APIKeyStore
    from mind_mem.mcp.infra.http_auth import _build_http_auth_tokens
    from mind_mem.mcp.server import mcp

    for name in ("MIND_MEM_TOKEN", "MIND_MEM_ADMIN_TOKEN", "OIDC_ISSUER", "OIDC_AUDIENCE", "MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST"):
        mp.delenv(name, raising=False)
    mp.setenv("MIND_MEM_WORKSPACE", str(ws))
    mp.setenv("MIND_MEM_CONFIG", str(ws / "mind-mem.json"))
    mp.setenv("MIND_MEM_API_KEY_DB", str(ws.parent / f"{backend}-keys.db"))
    if backend.startswith("encrypted"):
        mp.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    store = APIKeyStore(str(ws.parent / f"{backend}-keys.db"))
    keys = {caller: store.create(PRINCIPAL[caller], ["user"]) for caller in PRINCIPAL}
    verifier = StaticTokenVerifier(
        tokens={tok: {"client_id": f"{PRINCIPAL[c]}-client", "scopes": ["user"], "sub": PRINCIPAL[c]} for c, tok in TOKENS.items()}
    )
    mp.setattr(mcp, "auth", verifier)
    port, server, thread = _start_mcp_http(mcp)
    # the shipped map: the product builds it from MIND_MEM_TOKEN, as ``mind-mem-mcp --transport http`` does
    with pytest.MonkeyPatch.context() as env:
        env.setenv("MIND_MEM_TOKEN", SHIPPED_TOKEN)
        shipped_tokens = _build_http_auth_tokens()
    shipped_verifier = StaticTokenVerifier(tokens=shipped_tokens)
    mp.setattr(mcp, "auth", shipped_verifier)
    shipped_port, shipped_server, shipped_thread = _start_mcp_http(mcp)
    try:
        with TestClient(rest.create_app(str(ws)), raise_server_exceptions=False) as client:
            yield Deployment(backend, str(ws), client, port, shipped_port, verifier, shipped_verifier, keys)
    finally:
        for srv, thr in ((server, thread), (shipped_server, shipped_thread)):
            srv.should_exit = True
            thr.join(timeout=10)


def _start_mcp_http(mcp: Any) -> tuple[int, Any, threading.Thread]:
    """Serve the app that *mcp* builds now (it keeps the auth set at build time) on a free loopback port."""
    import uvicorn

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(mcp.http_app(transport="http"), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started, "the MCP HTTP server did not start"
    return port, server, thread
