# Copyright 2026 STARGA, Inc.
"""Real MCP HTTP server processes for the anonymous loopback tests.

A child process runs ``python -m mind_mem.mcp.server --transport http`` on a
free loopback port with the environment of :func:`stdio_reach_fixture.server_env`
plus the variables a test names. A real MCP HTTP client sends the probes:
``recall``, ``get_block`` with the four namespace selectors,
``mind-mem://decisions``, one admin tool, and the tool and resource lists.
"""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stdio_reach_fixture import server_env
from test_read_surface_acl_enumeration import QUERY
from test_stdio_unbound_reach import SELECTOR_PROBES

SRC = Path(__file__).resolve().parents[1] / "src"
EVENT = "anonymous_local_reads_refused_under_namespace_acl"
INVALID_EVENT = "namespace_acl_invalid"
STDIO_EVENT = "stdio_session_unbound_under_namespace_acl"
ADMIN_PROBE = "verify_chain"
#: A launcher that serves with the gate removed: the planted fault of the ruling. No product switch does this.
GATE_REMOVED = (
    "import sys\n"
    "import mind_mem.mcp.infra.acl as acl\n"
    "acl.unbound_status = lambda: 'unbound'\n"
    "from mind_mem.mcp.server import main\n"
    "sys.argv = ['mind-mem-mcp', *sys.argv[1:]]\n"
    "main()\n"
)
_START_TIMEOUT_S = 90.0
_CALL_TIMEOUT_S = 180.0


@dataclass(frozen=True)
class Probes:
    """The bodies of one probe round, each a JSON text."""

    recall: str
    selected: dict[str, str]
    decisions: str
    admin: str
    tools: str
    resources: str

    def bodies(self) -> list[str]:
        return [self.recall, *self.selected.values(), self.decisions, self.admin]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_listening(port: int, proc: subprocess.Popen[bytes], log: Path) -> None:
    deadline = time.monotonic() + _START_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited {proc.returncode}: {log.read_text(encoding='utf-8')[-2000:]}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(0.25)
    raise TimeoutError(f"server did not listen on {port}: {log.read_text(encoding='utf-8')[-2000:]}")


@dataclass
class Server:
    url: str
    log: Path

    def stderr(self) -> str:
        return self.log.read_text(encoding="utf-8")


@contextmanager
def http_server(ws: Path, tmp_path: Path, extra_env: Mapping[str, str] = {}, *, launcher: str | None = None) -> Iterator[Server]:
    """Serve *ws* anonymously over HTTP on loopback; *launcher* replaces ``-m mind_mem.mcp.server``."""
    port = _free_port()
    env = {**server_env(SRC), "MIND_MEM_WORKSPACE": str(ws), **extra_env}
    head = ["-c", launcher] if launcher else ["-m", "mind_mem.mcp.server"]
    argv = [sys.executable, *head, "--transport", "http", "--host", "127.0.0.1", "--port", str(port)]
    if "MIND_MEM_TOKEN" not in extra_env:
        argv.append("--allow-unauthenticated-localhost")
    log = tmp_path / f"http-server-{port}.err"
    with log.open("wb") as errlog:
        proc = subprocess.Popen(argv, env=env, cwd=str(ws), stdin=subprocess.DEVNULL, stdout=errlog, stderr=errlog)
        try:
            _wait_listening(port, proc, log)
            yield Server(f"http://127.0.0.1:{port}/mcp", log)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=20)


def text_of(result: Any) -> str:
    return json.dumps([getattr(c, "text", str(c)) for c in result.content])


async def _round(session: Any) -> Probes:
    recall = text_of(await session.call_tool("recall", {"query": QUERY, "limit": 50}))
    selected = {
        cls: text_of(await session.call_tool("get_block", {"block_id": block_id, "namespace": selector})).replace(block_id, "")
        for cls, (selector, block_id) in SELECTOR_PROBES.items()
    }
    decisions = await session.read_resource("mind-mem://decisions")
    admin = text_of(await session.call_tool(ADMIN_PROBE, {}))
    tools = json.dumps([t.model_dump(mode="json") for t in (await session.list_tools()).tools])
    resources = json.dumps([r.model_dump(mode="json") for r in (await session.list_resources()).resources])
    return Probes(recall, selected, json.dumps([getattr(c, "text", str(c)) for c in decisions.contents]), admin, tools, resources)


async def _session(url: str, token: str | None, rounds: int, between: Any) -> list[Probes]:
    from mcp import ClientSession
    from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

    headers = {"Authorization": f"Bearer {token}"} if token else None
    got: list[Probes] = []
    async with create_mcp_http_client(headers=headers) as http, streamable_http_client(url, http_client=http) as streams:
        read, write = streams[0], streams[1]  # mcp 1.x yields a third session-id callback, mcp 2.x does not
        async with ClientSession(read, write) as session:
            await session.initialize()
            for index in range(rounds):
                if index:
                    between()
                got.append(await _round(session))
    return got


def probe(server: Server, *, token: str | None = None, rounds: int = 1, between: Any = None) -> list[Probes]:
    """Run *rounds* probe rounds in one MCP session; *between* runs before each round after the first."""
    return asyncio.run(asyncio.wait_for(_session(server.url, token, rounds, between), timeout=_CALL_TIMEOUT_S))
