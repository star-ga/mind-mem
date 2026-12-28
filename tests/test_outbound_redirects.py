# Copyright 2026 STARGA, Inc.
"""No sender follows a redirect: the address that was configured and checked is the only one that gets a request."""

from __future__ import annotations

import ast
import http.server
import socket
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from mind_mem import alert_urls, alerting

CODES = (301, 302, 303, 307, 308)


class Pair:
    """A receiver that answers with a redirect, and the listener that the redirect names."""

    def __init__(self) -> None:
        self.code = 302
        self.hook_requests: list[tuple[str, str]] = []
        self.inner_requests: list[tuple[str, str]] = []
        self._servers = [self._serve(self.inner_requests, self._ok), self._serve(self.hook_requests, self._redirect)]
        self.inner = f"http://127.0.0.1:{self._servers[0].server_address[1]}"
        self.port = self._servers[1].server_address[1]
        self.hook = f"http://127.0.0.1:{self.port}"

    def _ok(self, handler: http.server.BaseHTTPRequestHandler) -> None:
        body = b'{"response":"x","data":[],"models":[],"choices":[{"message":{"content":"x"}}]}'
        handler.send_response(200)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _redirect(self, handler: http.server.BaseHTTPRequestHandler) -> None:
        handler.send_response(self.code)
        handler.send_header("Location", f"{self.inner}/latest/meta-data/")
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    def _serve(self, seen: list[tuple[str, str]], answer: Callable[..., None]) -> http.server.ThreadingHTTPServer:
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append((self.command, self.path))
                answer(self)

            do_POST = do_GET

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    def close(self) -> None:
        for server in self._servers:
            server.shutdown()
            server.server_close()


@pytest.fixture
def pair() -> Iterator[Pair]:
    listeners = Pair()
    yield listeners
    listeners.close()


def _alert() -> alerting.Alert:
    return alerting.Alert(severity="critical", event="contradiction", payload={"id": "D-1"}, workspace="/invented")


@pytest.mark.parametrize("sink", [alerting.WebhookSink, alerting.SlackSink])
@pytest.mark.parametrize("code", CODES)
def test_an_alert_sink_refuses_the_redirect(pair: Pair, monkeypatch: pytest.MonkeyPatch, sink: type, code: int) -> None:
    monkeypatch.setenv("MIND_MEM_ALERT_ALLOW_ANY", "true")
    pair.code = code
    assert sink(f"{pair.hook}/hook").send(_alert()) is False
    assert pair.hook_requests == [("POST", "/hook")]
    assert pair.inner_requests == []


def test_an_allowed_public_receiver_cannot_send_the_request_on(pair: Pair, monkeypatch: pytest.MonkeyPatch) -> None:
    """The destination rules stay on: the name is allowed and resolves publicly for the check, and reaches the receiver."""
    name = "hooks.example.test"
    monkeypatch.delenv("MIND_MEM_ALERT_ALLOW_ANY", raising=False)
    monkeypatch.setenv("MIND_MEM_ALERT_URL_ALLOWLIST", name)
    monkeypatch.setattr(alert_urls, "_resolve", lambda host, port: [alert_urls.ipaddress.ip_address("93.184.216.34")])
    real = socket.getaddrinfo
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: real("127.0.0.1" if host == name else host, *a, **k))
    router = alerting.AlertRouter(sinks=[alerting.WebhookSink(f"http://{name}:{pair.port}/hook")])
    assert router.fire(severity="critical", event="contradiction", payload={}) == [False]
    assert len(pair.hook_requests) == 1
    assert pair.inner_requests == []


def _decomposer(base: str, mp: pytest.MonkeyPatch) -> None:
    from mind_mem.query_planner import LLMQueryDecomposer

    LLMQueryDecomposer({"base_url": f"{base}/v1/chat/completions"})._call_llm("alpha", 2)


def _expander(base: str, mp: pytest.MonkeyPatch) -> None:
    from mind_mem.query_expansion import LLMQueryExpander

    LLMQueryExpander({"provider": "openai", "base_url": f"{base}/v1"})._call_openai_compatible("invented-key", "alpha")


def _generator(base: str, mp: pytest.MonkeyPatch) -> None:
    from mind_mem.chat_generators import ChatRequest, make_service_generator

    make_service_generator(config_section={"ollama_url": base})(ChatRequest(question="q", prompt="p", evidence=()))


def _migrate_embed(base: str, mp: pytest.MonkeyPatch) -> None:
    from mind_mem.mm_cli import _embed_via_ollama

    mp.setenv("OLLAMA_HOST", base)
    _embed_via_ollama(["alpha"])


def _ollama_embed(base: str, mp: pytest.MonkeyPatch) -> None:
    from mind_mem.recall_vector import VectorBackend

    VectorBackend({"provider": "ollama", "ollama_url": base}).embed_ollama(["alpha"])


def _llama_cpp_embed(base: str, mp: pytest.MonkeyPatch) -> None:
    from mind_mem.recall_vector import VectorBackend

    VectorBackend({"llama_cpp_url": base}).embed_llama_cpp(["alpha"])


def _ollama_probe(base: str, mp: pytest.MonkeyPatch) -> None:
    from mind_mem.llm_extractor import _ollama_available

    assert _ollama_available(base_url=base) is False


def _openai_probe(base: str, mp: pytest.MonkeyPatch) -> None:
    from mind_mem.llm_extractor import _openai_compatible_available

    assert _openai_compatible_available(f"{base}/v1") is False


def _extract_ollama(base: str, mp: pytest.MonkeyPatch) -> None:
    from mind_mem.llm_extractor import _query_ollama

    _query_ollama("p", "m", base)


def _extract_openai(base: str, mp: pytest.MonkeyPatch) -> None:
    from mind_mem.llm_extractor import _openai_compatible_call

    mp.setenv("MIND_MEM_LLM_API_KEY", "invented-key")
    _openai_compatible_call("p", "m", f"{base}/v1")


def _ensemble_rerank(base: str, mp: pytest.MonkeyPatch) -> None:
    from mind_mem.rerank_ensemble import _build_llm

    adapter = _build_llm({"base_url": f"{base}/v1/chat/completions", "model": "m"})
    assert adapter is not None
    adapter.rerank("q", [{"_id": "A", "content": "alpha"}], top_k=1)


def _recall_rerank(base: str, mp: pytest.MonkeyPatch) -> None:
    from mind_mem._recall_reranking import llm_rerank

    llm_rerank("q", [{"excerpt": "alpha", "score": 1.0}], url=f"{base}/api/generate")


def _compressor(base: str, mp: pytest.MonkeyPatch) -> None:
    from mind_mem.compressors import OllamaCompressor

    OllamaCompressor(model="m", host=base)._post({"model": "m"})


SENDERS = [_decomposer, _expander, _generator, _migrate_embed, _ollama_embed, _llama_cpp_embed, _ollama_probe]
SENDERS += [_openai_probe, _extract_ollama, _extract_openai, _ensemble_rerank, _recall_rerank, _compressor]


@pytest.mark.parametrize("send", SENDERS, ids=lambda f: f.__name__.lstrip("_"))
def test_a_configured_service_cannot_send_the_request_on(pair: Pair, monkeypatch: pytest.MonkeyPatch, send: Callable) -> None:
    try:
        send(pair.hook, monkeypatch)
    except Exception as exc:  # each sender reports a refusal in its own type
        assert "redirect" in str(exc).lower() or "30" in str(exc), repr(exc)
    assert pair.hook_requests, "the sender did not reach the configured address, so the test saw nothing"
    assert pair.inner_requests == []


#: The files that may open an outbound request themselves, and why.
OWN_OPENERS = {
    "outbound_http.py": "the shared door: it refuses each redirect",
    "importers/qdrant_source.py": "its own opener refuses each redirect",
    "v4/federation_client.py": "its own opener follows a redirect to the same origin only",
    "model_pin.py": "a fixed address that answers with a redirect to its file host; size and SHA-256 are checked",
    "self_update.py": "a fixed address of the package index, with no credential",
}


def test_every_outbound_request_goes_through_the_door() -> None:
    package = Path(alerting.__file__).parent
    found = set()
    for file in package.rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            name = node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""
            if name in {"urlopen", "build_opener", "urlretrieve", "OpenerDirector"}:
                found.add(file.relative_to(package).as_posix())
    assert found == set(OWN_OPENERS)


@pytest.mark.parametrize("file", ["importers/qdrant_source.py", "v4/federation_client.py"])
def test_an_opener_of_its_own_asks_a_local_address_directly(file: str) -> None:
    tree = ast.parse((Path(alerting.__file__).parent / file).read_text(encoding="utf-8"))
    names = [node.id for node in ast.walk(tree) if isinstance(node, ast.Name)]
    assert "DirectToLocal" in names
