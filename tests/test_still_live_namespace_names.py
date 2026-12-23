# Copyright 2026 STARGA, Inc.
"""``still_live`` names an id with a live copy whatever the name of the corpus that holds it.

A namespace is a directory name, so it can be spelled like a block id. The
check after the tombstone writes reads each touched corpus again and must
still name the live id when the namespace and the id are the same text.
"""

from __future__ import annotations

from pathlib import Path

from mind_mem.block_store import MarkdownBlockStore
from mind_mem.derivation_corpora import Copy, Corpus, corpus_copies, still_live
from mind_mem.init_workspace import init

BID = "D-20260101-721"


def _workspace(tmp_path: Path, status: str) -> str:
    ws = str(tmp_path / "ws")
    init(ws)
    path = Path(ws) / "decisions" / "DECISIONS.md"
    block = f"[{BID}]\nType: Decision\nDate: 2026-01-01\nStatement: s {BID}\nStatus: {status}\n\n"
    path.write_text(path.read_text(encoding="utf-8") + block, encoding="utf-8")
    return ws


def test_an_id_spelled_like_its_namespace_is_still_live(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, "active")
    corpus = Corpus(BID, MarkdownBlockStore(ws), ws)
    _blocks, now = corpus_copies([corpus])
    assert [copy.corpus.namespace for copy in now[BID]] == [BID], "premise: the corpus that holds the id has the same name"
    assert still_live({BID: now[BID]}) == [BID]


def test_an_id_spelled_like_its_namespace_is_not_live_once_tombstoned(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, "tombstoned")
    corpus = Corpus(BID, MarkdownBlockStore(ws), ws)
    assert still_live({BID: [Copy(corpus, None, "active")]}) == []
