# Copyright 2026 STARGA, Inc.
"""The sealed count marker, a graph alias that a proposal keeps, the hybrid leg's reader, and lone carriage returns.

* An indexed query on a workspace with no sealed file opens no extra
  connection to read the sealed count; a marker beside the index says when
  there is a count to read, and it goes only when that is safe.
* An entity stays in the graph while a staying proposal names it by an alias.
* The three corpus loads of the hybrid leg read through the scan leg's reader.
* Both readers that translate line ends give the blocks ``parse_file`` gives
  on a file with lone carriage returns.
"""

from __future__ import annotations

import ast
import json
import sqlite3
from pathlib import Path

import pytest
from _sealed_graph_helpers import OUTSIDE_SOURCE, SHARED, _approve, graph_tables, graph_workspace
from _sealed_workspace import PASSPHRASE, SEALED_ID, make_workspace, seal, unseal

from mind_mem import sealed_index, sqlite_index
from mind_mem.block_parser import parse_file

SRC = Path(__file__).resolve().parents[1] / "src" / "mind_mem"


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


def _connects(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    real = sqlite3.connect

    def counting(*args, **kwargs):  # type: ignore[no-untyped-def]
        seen.append(str(args[0] if args else kwargs.get("database")))
        return real(*args, **kwargs)

    class _Only:  # sqlite3 as sealed_index sees it, with connect counted; every other module keeps the real one
        def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
            return counting if name == "connect" else getattr(sqlite3, name)

    monkeypatch.setattr(sealed_index, "sqlite3", _Only())
    return seen


def test_a_plain_indexed_query_opens_no_connection_for_the_sealed_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = make_workspace(tmp_path)
    sqlite_index.build_index(str(ws), incremental=False)
    seen = _connects(monkeypatch)
    assert sealed_index.index_sealed_count(str(ws)) == 0
    sqlite_index.query_index(str(ws), "decision", limit=5)
    assert [p for p in seen if "recall.db" in p] == []


def test_the_marker_is_written_with_a_count_and_goes_only_when_safe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = make_workspace(tmp_path)
    marker = ws / sealed_index.MARKER_REL
    seal(ws)
    sqlite_index.build_index(str(ws), incremental=False)
    assert marker.is_file() and sealed_index.index_sealed_count(str(ws)) == 1
    unseal(ws)
    sqlite_index.build_index(str(ws), incremental=False)
    assert marker.is_file()  # the count it follows was above 0: a rolled-back build would keep that count
    assert sealed_index.index_sealed_count(str(ws)) == 0
    sqlite_index.build_index(str(ws), incremental=False)
    assert not marker.exists() and sealed_index.index_sealed_count(str(ws)) == 0


def test_one_function_writes_the_sealed_count() -> None:
    """A second writer of the count would store it with no marker, and a query would then read 0."""
    writers = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef):
                continue
            for call in ast.walk(fn):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "execute"
                    and call.args
                    and isinstance(call.args[0], ast.Constant)
                    and "INSERT" in str(call.args[0].value)
                    and "meta" in str(call.args[0].value)
                    and any(
                        isinstance(n, (ast.Name, ast.Attribute)) and "SEALED_COUNT_KEY" in ast.unparse(n)
                        for a in call.args[1:]
                        for n in ast.walk(a)
                    )
                ):
                    writers.append(f"{path.relative_to(SRC).as_posix()}::{fn.name}")
    assert writers == ["sealed_index.py::store_count"]


def test_an_entity_that_a_staying_proposal_names_by_an_alias_stays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.block_store_encrypted import encrypt_workspace
    from mind_mem.knowledge_graph import KnowledgeGraph
    from mind_mem.mcp.tools.graph import propose_edge

    ws = graph_workspace(tmp_path, monkeypatch)
    _approve("ambertollgate", SHARED, SEALED_ID, monkeypatch)
    with KnowledgeGraph(str(ws / "memory" / "knowledge_graph.db")) as kg:
        entity_id = kg.entities.lookup("ambertollgate")
        assert entity_id is not None
        kg.entities.add_alias("the old toll gate", entity_id)
    staged = json.loads(propose_edge("The Old Toll Gate", "supports", "lanternquay", f"{OUTSIDE_SOURCE}::F2", 0.5))
    assert staged["status"] == "staged", staged
    encrypt_workspace(str(ws))
    assert entity_id in [row["id"] for row in graph_tables(ws)["entities"]]


@pytest.mark.parametrize("name", ["_load_corpus_if_needed", "_maybe_graph_expand", "_maybe_kg_expand"])
def test_each_hybrid_corpus_load_reads_through_the_scan_reader(name: str) -> None:
    tree = ast.parse((SRC / "hybrid_recall.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    called = {
        (c.func.id if isinstance(c.func, ast.Name) else c.func.attr)
        for c in ast.walk(fn)
        if isinstance(c, ast.Call) and isinstance(c.func, (ast.Name, ast.Attribute))
    }
    assert "corpus_blocks" in called  # the seam's in-memory walk, which reads a sealed file through the store
    assert not called & {"MarkdownBlockStore", "parse_file", "get_all"}


def _lone_cr(path: Path) -> None:
    path.write_bytes(b"[D-20260601-001]\rStatement: lone carriage returns\rStatus: active\r\r")


def test_the_refusing_reader_reads_lone_carriage_returns_as_parse_file_does(tmp_path: Path) -> None:
    from mind_mem.storage.corpus_files import sealed_refusing_reader

    path = tmp_path / "DECISIONS.md"
    _lone_cr(path)
    want = [b.get("_id") for b in parse_file(str(path))]
    assert want == ["D-20260601-001"]
    assert [b.get("_id") for b in sealed_refusing_reader(str(path))] == want


def test_the_encrypted_store_reads_lone_carriage_returns_as_parse_file_does(tmp_path: Path) -> None:
    from mind_mem.block_store_encrypted import EncryptedBlockStore
    from mind_mem.encryption import EncryptionManager

    ws = make_workspace(tmp_path)
    path = ws / "decisions" / "DECISIONS.md"
    _lone_cr(path)
    want = [b.get("_id") for b in parse_file(str(path))]
    EncryptionManager(str(ws), PASSPHRASE).encrypt_file(str(path))
    store = EncryptedBlockStore(str(ws), passphrase=PASSPHRASE)
    assert [b.get("_id") for b in store._parse_maybe_encrypted(str(path))] == want
