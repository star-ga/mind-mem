# Copyright 2026 STARGA, Inc.
"""A port that is no number, and a server that does not speak HTTP, are a service that is not there: never another error."""

from __future__ import annotations

import socket
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator

import pytest

from mind_mem import llm_extractor, outbound_http
from mind_mem.importers.qdrant_source import scroll_qdrant
from mind_mem.importers.records import ImportParseError
from mind_mem.ollama_host import ollama_base_url
from mind_mem.v4.federation_client import FederationClient, FederationTransportError

BAD = ["http://127.0.0.1:port", "http://127.0.0.1:99999", "http://127.0.0.1:-1"]


#: An answer of another protocol, and one of HTTP whose body ends in the middle.
OTHER, CUT = b"SSH-2.0-other\r\n", b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n40\r\n{"data": ['


@pytest.fixture(params=[OTHER])
def not_http(request: pytest.FixtureRequest) -> Iterator[str]:
    """A listener that gives each connection the same bytes, whatever it asks."""
    listener = socket.create_server(("127.0.0.1", 0))

    def serve() -> None:
        while True:
            try:
                peer, _ = listener.accept()
            except OSError:
                return
            with peer:
                peer.recv(65536)
                peer.sendall(request.param)

    threading.Thread(target=serve, daemon=True).start()
    yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    listener.close()


@pytest.mark.parametrize("url", BAD)
def test_the_probes_answer_no(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_VLLM_URL", url)
    monkeypatch.setenv("MIND_MEM_LLM_BASE_URL", url)
    assert llm_extractor.is_available("ollama", ollama_url=url) is False
    assert llm_extractor.is_available("vllm") is False
    assert llm_extractor.is_available("openai-compatible") is False
    monkeypatch.setenv("OLLAMA_HOST", url)
    assert llm_extractor.is_available("ollama") is False


@pytest.mark.parametrize("not_http", [CUT], indirect=True, ids=["cut"])
def test_an_answer_that_breaks_off_is_no_model(not_http: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert llm_extractor._openai_compatible_available(not_http) is False
    monkeypatch.setenv("MIND_MEM_VLLM_URL", not_http)
    assert llm_extractor._query_llm("a prompt", "a-model", backend="vllm") == ""


def test_a_server_that_speaks_another_protocol_is_no_model(not_http: str) -> None:
    assert llm_extractor._ollama_available(base_url=not_http) is False
    assert llm_extractor._openai_compatible_available(not_http) is False
    with pytest.raises(urllib.error.URLError):
        outbound_http.open_url(urllib.request.Request(not_http), timeout=5)
    with pytest.raises(FederationTransportError):
        FederationClient(not_http).get_vclock("D-1")
    with pytest.raises(ImportParseError):
        scroll_qdrant(not_http, "memories")


@pytest.mark.parametrize("url", BAD)
def test_the_address_is_refused_where_it_is_read(url: str) -> None:
    with pytest.raises(ValueError, match="port"):
        ollama_base_url({"ollama_url": url})
    with pytest.raises(FederationTransportError, match="port"):
        FederationClient(url)
    with pytest.raises(ImportParseError, match="URL"):
        scroll_qdrant(url, "memories")


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "127.0.0.1:11434", "http://models.example.test", "http://[::1]:8000"])
def test_a_good_address_stays_as_it_is(url: str) -> None:
    assert ollama_base_url({"ollama_url": url}) == (url if "://" in url else f"http://{url}")
