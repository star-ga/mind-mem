"""No text from a sealed corpus file reaches a derived file on disk.

A workspace is sealed before its first build, then the recall index, the vector
index and the graph ingest all run over it. A byte search of every file except
the sealed file itself finds the planted token nowhere. The plain twin, built the
same way, holds the token in those same derived files: that control shows the
search can see what it looks for.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _sealed_workspace import PASSPHRASE, SEALED_ID, SEALED_SECRET, make_workspace, seal

from mind_mem.sqlite_index import build_index

SEALED_REL = Path("tasks") / "TASKS.md"


def _stub_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import recall_vector

    real_init = recall_vector.VectorBackend.__init__

    def init(self, config):  # noqa: ANN001
        real_init(self, config)
        monkeypatch.setattr(self, "embed", lambda texts: [[1.0, 0.0] for _ in texts])
        monkeypatch.setattr(self, "_embed_for_provider", lambda texts: [[1.0, 0.0] for _ in texts])

    monkeypatch.setattr(recall_vector.VectorBackend, "__init__", init)


def _every_word(text: str) -> list[dict]:
    """An extractor that turns each word into an edge, so any sealed word it is handed reaches the output."""
    words = [w.strip(".,") for w in text.split() if w.strip(".,").isalpha()]
    return [{"subject": w, "predicate": "part_of", "object": "corpus", "confidence": 0.9} for w in words]


def _build_everything(ws: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    from mind_mem import graph_ingest, recall_vector

    build_index(str(ws), incremental=False)
    _stub_embedder(monkeypatch)
    recall_vector.rebuild_index(str(ws))
    recall_vector.VectorBackend({}).index(str(ws))
    return graph_ingest.backfill(str(ws), extract_fn=_every_word, dry_run=False)


def _files_holding(ws: Path, token: str) -> list[str]:
    """Every file under *ws*, except the sealed corpus file, whose bytes hold *token*."""
    needle = token.encode("utf-8")
    found = []
    for path in ws.rglob("*"):
        rel = path.relative_to(ws)
        if path.is_file() and rel != SEALED_REL and needle in path.read_bytes().lower():
            found.append(str(rel))
    return sorted(found)


@pytest.mark.parametrize("sealed", [False, True], ids=["plain-twin-control", "sealed"])
def test_no_sealed_text_reaches_a_derived_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sealed: bool) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    ws = make_workspace(tmp_path)
    if sealed:
        seal(ws)
    report = _build_everything(ws, monkeypatch)
    found = _files_holding(ws, SEALED_SECRET)
    if sealed:
        assert found == []
        assert report["blocks_scanned"] == 1  # the graph extractor was never handed the sealed block
    else:
        # The control: the plain twin's index and vectors hold the token, and the extractor saw both blocks.
        assert any(name.startswith(".mind-mem-index/recall.db") for name in found), found
        assert any(name.startswith(".mind-mem-vectors") for name in found), found
        assert report["blocks_scanned"] == 2


def test_the_graph_ingest_stages_no_edge_from_a_sealed_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.graph_ingest import backfill

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    ws = make_workspace(tmp_path)
    seal(ws)
    seen: list[str] = []

    def extract(text: str) -> list[dict]:
        seen.append(text)
        return _every_word(text)

    backfill(str(ws), extract_fn=extract, dry_run=True)  # a dry run writes nothing, so it may read the sealed block
    assert any(SEALED_SECRET in text for text in seen)
    seen.clear()
    backfill(str(ws), extract_fn=extract, dry_run=False)
    assert seen and not any(SEALED_SECRET in text for text in seen)


def test_the_in_memory_legs_see_the_sealed_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Graph, knowledge-graph and entity-prefetch build their corpus in memory and
    # write nothing, so they read a sealed file as the scan leg reads it.
    from mind_mem.block_store import BlockStoreError
    from mind_mem.storage.corpus_files import corpus_blocks

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    ws = make_workspace(tmp_path)
    seal(ws)
    assert SEALED_ID in {b.get("_id") for b in corpus_blocks(str(ws), skip=lambda exc: None)}
    markdown = make_workspace(tmp_path / "md", backend="markdown")
    seal(markdown)
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")  # a passphrase alone selects the encrypted store
    with pytest.raises(BlockStoreError, match="sealed corpus file"):  # the in-memory legs take this as no corpus
        corpus_blocks(str(markdown), skip=lambda exc: None)
