# Copyright 2026 STARGA, Inc.
"""Offline controls for the bounded Pinecone and Weaviate migration importers.

A loopback server answers with responses shaped from each vendor's public
API documentation (the fixture files name the source pages). The import is
entered through ``mm import`` and through ``run_import``; every refusal is a
named bound or a malformed response, and nothing is written on a refusal.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import parse_qs, urlsplit

import pytest

from mind_mem import mm_cli
from mind_mem.block_parser import parse_file
from mind_mem.importers.engine import run_import
from mind_mem.importers.records import ImportParseError

FIXTURES = Path(__file__).parent / "fixtures" / "importers"
PINECONE = json.loads((FIXTURES / "pinecone_api_2025_04.json").read_text(encoding="utf-8"))
WEAVIATE = json.loads((FIXTURES / "weaviate_objects_v1.json").read_text(encoding="utf-8"))
KEY = "fixture-key-value-not-a-secret"


class _Handler(BaseHTTPRequestHandler):
    requests: list[dict[str, Any]] = []
    mode = "pinecone"
    tamper: str | None = None

    def log_message(self, _format: str, *args: Any) -> None:
        return

    def _send(self, payload: bytes, status: int = 200, location: str | None = None) -> None:
        self.send_response(status)
        if location:
            self.send_header("Location", location)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        parts = urlsplit(self.path)
        query = parse_qs(parts.query, keep_blank_values=True)
        cls = self.__class__
        cls.requests.append({"path": parts.path, "query": query, "headers": dict(self.headers)})
        if cls.tamper == "redirect":
            return self._send(b"{}", 307, "http://elsewhere.invalid/")
        body = self._pinecone(parts.path, query) if cls.mode == "pinecone" else self._weaviate(query)
        if cls.tamper == "duplicate_key":
            body = body[:-1] + ', "namespace": "x"}' if body.endswith("}") else body
        self._send(body.encode("utf-8"))

    def _pinecone(self, path: str, query: dict[str, list[str]]) -> str:
        tamper = self.__class__.tamper
        if path == "/vectors/list":
            token = query.get("paginationToken", [""])[0]
            page = dict(PINECONE["list_pages"][token])
            if tamper == "repeat_token":
                page["pagination"] = {"next": "c2Vjb25kY2FsbA=="}
            return json.dumps(page)
        ids = query.get("ids", [])
        if tamper == "drop_fetched":
            ids = ids[:-1]
        vectors = {i: PINECONE["records"][i] for i in ids}
        return json.dumps({"vectors": vectors, "namespace": query.get("namespace", [""])[0], "usage": {"readUnits": 1}})

    def _weaviate(self, query: dict[str, list[str]]) -> str:
        objects = sorted(WEAVIATE["objects"], key=lambda o: o["id"])
        if query.get("class", [""])[0] != WEAVIATE["class"]:
            objects = []
        after = query.get("after", [""])[0]
        if after:
            objects = [o for o in objects if o["id"] > after]
        limit = int(query.get("limit", ["25"])[0])
        page = objects[:limit]
        if self.__class__.tamper == "other_class" and page:
            page = [{**page[0], "class": "Other"}, *page[1:]]
        return json.dumps({"objects": page, "totalResults": len(page), "deprecations": []})


@pytest.fixture
def server() -> Iterator[str]:
    _Handler.requests = []
    _Handler.tamper = None
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    from mind_mem.init_workspace import init

    ws = tmp_path / "ws"
    init(str(ws))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    monkeypatch.setenv("FIXTURE_KEY", KEY)
    return str(ws)


def _imported(workspace: str) -> list[dict[str, Any]]:
    path = Path(workspace) / "memory" / "IMPORTED.md"
    return [b for b in parse_file(str(path)) if str(b.get("_id", "")).startswith("IMP-")] if path.exists() else []


def _cli(system: str, endpoint: str, collection: str, *extra: str) -> int:
    argv = ["import", "--from", system, "--endpoint", endpoint, "--collection", collection, "--api-key-env", "FIXTURE_KEY", *extra]
    return int(mm_cli.main(argv))


# --- Pinecone ----------------------------------------------------------------


def test_mm_import_pinecone_walks_list_and_fetch_and_lands_quarantined(server, workspace, capsys) -> None:
    _Handler.mode = "pinecone"
    assert _cli("pinecone", server, PINECONE["namespace"]) == 0, capsys.readouterr().err
    blocks = _imported(workspace)
    assert sorted(b["ExternalId"] for b in blocks) == sorted(PINECONE["records"])
    for block in blocks:
        record = PINECONE["records"][block["ExternalId"]]
        assert block["Statement"] == record["metadata"]["text"]
        assert block["Status"] == "quarantined"
        assert block["Source"] == "imported:pinecone"
        assert "pinecone_namespace=example-namespace" in block["Metadata"]
    paths = [r["path"] for r in _Handler.requests]
    assert paths == ["/vectors/list", "/vectors/fetch", "/vectors/list", "/vectors/fetch"]
    assert _Handler.requests[2]["query"]["paginationToken"] == ["c2Vjb25kY2FsbA=="]
    assert _Handler.requests[1]["query"]["ids"] == ["doc1#chunk1", "doc1#chunk2"]
    assert all(r["query"]["namespace"] == ["example-namespace"] for r in _Handler.requests)
    assert all(r["headers"].get("Api-Key") == KEY for r in _Handler.requests)
    assert all(r["headers"].get("X-Pinecone-Api-Version") == "2025-04" for r in _Handler.requests)
    corpus = (Path(workspace) / "memory" / "IMPORTED.md").read_text(encoding="utf-8")
    assert KEY not in corpus
    assert "0.11" not in corpus  # vector values are dropped on read


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("repeat_token", "pagination token"),
        ("drop_fetched", "did not return listed id"),
        ("redirect", "redirect"),
        ("duplicate_key", "duplicate JSON object keys"),
    ],
)
def test_pinecone_refuses_a_malformed_or_non_progressing_export(server, workspace, tamper, message) -> None:
    _Handler.mode, _Handler.tamper = "pinecone", tamper
    with pytest.raises(ImportParseError, match=message):
        run_import(workspace, "pinecone", "", endpoint=server, collection=PINECONE["namespace"])
    assert _imported(workspace) == []


def test_pinecone_record_and_request_bounds(server, workspace) -> None:
    _Handler.mode = "pinecone"
    with pytest.raises(ImportParseError, match="exceeds 2 records"):
        run_import(workspace, "pinecone", "", endpoint=server, collection=PINECONE["namespace"], qdrant_max_records=2)
    with pytest.raises(ImportParseError, match="3-request bound"):
        run_import(workspace, "pinecone", "", endpoint=server, collection=PINECONE["namespace"], qdrant_max_pages=3)
    assert _imported(workspace) == []


# --- Weaviate ----------------------------------------------------------------


def test_mm_import_weaviate_walks_the_cursor_and_lands_quarantined(server, workspace, capsys) -> None:
    _Handler.mode = "weaviate"
    assert _cli("weaviate", server, WEAVIATE["class"], "--page-size", "2") == 0, capsys.readouterr().err
    blocks = {b["ExternalId"]: b for b in _imported(workspace)}
    assert sorted(blocks) == sorted(o["id"] for o in WEAVIATE["objects"])
    first = blocks["1b7d2f0a-0000-4000-8000-000000000001"]
    assert first["Statement"] == "Prefers batched dependency upgrades."
    assert first["Status"] == "quarantined"
    assert first["Source"] == "imported:weaviate"
    assert first["Date"] == "2026-01-14"
    assert first["Timestamp"] == "2026-01-14T09:12:33.481Z"
    assert "weaviate_class=AgentMemory" in first["Metadata"]
    assert [r["query"].get("after") for r in _Handler.requests] == [None, ["1b7d2f0a-0000-4000-8000-000000000002"]]
    assert all(r["path"] == "/v1/objects" and r["query"]["class"] == ["AgentMemory"] for r in _Handler.requests)
    assert all(r["headers"].get("Authorization") == f"Bearer {KEY}" for r in _Handler.requests)
    assert all("include" not in r["query"] for r in _Handler.requests)  # vectors are never requested
    assert KEY not in (Path(workspace) / "memory" / "IMPORTED.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(("tamper", "message"), [("other_class", "another collection"), ("redirect", "redirect")])
def test_weaviate_refuses_a_malformed_export(server, workspace, tamper, message) -> None:
    _Handler.mode, _Handler.tamper = "weaviate", tamper
    with pytest.raises(ImportParseError, match=message):
        run_import(workspace, "weaviate", "", endpoint=server, collection=WEAVIATE["class"])
    assert _imported(workspace) == []


def test_weaviate_record_bound(server, workspace) -> None:
    _Handler.mode = "weaviate"
    with pytest.raises(ImportParseError, match="exceeds 1 records"):
        run_import(workspace, "weaviate", "", endpoint=server, collection=WEAVIATE["class"], qdrant_max_records=1)


# --- Shared endpoint rules ---------------------------------------------------


@pytest.mark.parametrize("system", ["pinecone", "weaviate"])
def test_endpoint_rules_refuse_before_any_request(server, workspace, system) -> None:
    with pytest.raises(ImportParseError, match="must not contain credentials"):
        run_import(workspace, system, "", endpoint=server + "/?x=1", collection="c")
    with pytest.raises(ImportParseError, match="do not accept a local path"):
        run_import(workspace, system, "dump.json", endpoint=server, collection="c")
    with pytest.raises(ImportParseError, match="require --endpoint and --collection"):
        run_import(workspace, system, "", endpoint=server, collection="")
    with pytest.raises(ImportParseError, match="is not set"):
        run_import(workspace, system, "", endpoint=server, collection="c", api_key_env="UNSET_FIXTURE_KEY_NAME")
    assert _Handler.requests == []
