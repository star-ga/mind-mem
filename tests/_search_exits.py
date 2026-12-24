# Copyright 2026 STARGA, Inc.
"""Shared setup of the search exit tests: a small workspace per backend, the changes of a block, and every exit.

The embedder is a fixed stub: no model is loaded and no network is used.
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mind_mem import _recall_core, recall_vector, sqlite_index
from mind_mem.hybrid_recall import HybridBackend
from mind_mem.init_workspace import init
from mind_mem.recall import recall
from mind_mem.recall_vector import VectorBackend, search_batch

SRC, DER, KEPT, OTHER = "D-20260101-001", "D-20260101-002", "D-20260101-003", "T-20260101-004"
DECISIONS = "decisions/DECISIONS.md"
QUERY = "zebra launch"
#: The words that only one block holds: what an exit may show of a block is read from them.
TEXT = {SRC: "SECRETSRC", DER: "SECRETDER", KEPT: "KEPTTEXT", OTHER: "OTHERTEXT"}
NEW = "EDITEDTEXT"

_VECTOR = {"backend": "vector", "index_path": ".mind-mem-vectors", "model": "stub", "dimension": 4, "vector_enabled": True}
BACKENDS: dict[str, dict[str, Any]] = {
    "scan": {},
    "sqlite": {"backend": "sqlite"},
    "local": {**_VECTOR, "provider": "local"},
    "sqlite_vec": {**_VECTOR, "provider": "sqlite_vec"},
    "hybrid": {**_VECTOR, "backend": "hybrid", "provider": "local"},
}


def _stub(_self: Any, texts: list[str]) -> list[list[float]]:
    """One fixed vector per text, near for each text, so that every block is a hit."""
    return [[1.0, len(t) % 7 / 20, t.count("e") % 5 / 20, t.count("a") % 3 / 20] for t in texts]


def blk(block_id: str, *lines: str) -> str:
    """A block whose statement and tags hold its words, with the extra field *lines*."""
    words, body = TEXT[block_id], "".join(f"{line}\n" for line in lines)
    return f"[{block_id}]\nDate: 2026-01-01\nStatus: active\nTags: PLAN, {words}\nStatement: {QUERY} {words}\n{body}\n"


def make(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str) -> str:
    """A source, a block derived from it, a block that nothing changes, and a task, indexed for *backend*."""
    if backend == "sqlite_vec":
        pytest.importorskip("sqlite_vec")
        if not hasattr(sqlite3.Connection, "enable_load_extension"):
            pytest.skip("this Python build has no loadable sqlite extensions")
    root = str(tmp_path / "ws")
    init(root)
    Path(root, DECISIONS).write_text(blk(SRC) + blk(DER, f"DerivedFrom: {SRC}") + blk(KEPT), encoding="utf-8")
    Path(root, "tasks/TASKS.md").write_text(blk(OTHER), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setattr(VectorBackend, "embed", _stub)
    monkeypatch.setattr(VectorBackend, "_embed_for_provider", _stub)
    config = Path(root, "mind-mem.json")
    config.write_text(json.dumps({**json.loads(config.read_text(encoding="utf-8")), "recall": BACKENDS[backend]}), encoding="utf-8")
    if backend == "scan":  # no index: each search reads the corpus
        return root
    sqlite_index.build_index(root)
    if backend != "sqlite":
        VectorBackend(BACKENDS[backend]).index(root)
    return root


def _rewrite(root: str, change: Callable[[str], str]) -> None:
    path = Path(root, DECISIONS)
    before = path.read_text(encoding="utf-8")
    after = change(before)
    assert after != before, "the change did not reach the corpus"
    path.write_text(after, encoding="utf-8")


def erase(root: str) -> None:
    """Delete the source through its door: the derived block gets a tombstone and keeps its text in the corpus."""
    from mind_mem.mcp.tools.memory_ops import delete_memory_item

    assert json.loads(delete_memory_item(SRC, "test"))["status"] == "deleted"
    corpus = Path(root, DECISIONS).read_text(encoding="utf-8")
    assert TEXT[SRC] not in corpus and TEXT[DER] in corpus and "tombstoned" in corpus


def quarantine(root: str) -> None:
    _rewrite(root, lambda text: text.replace("Status: active", "Status: quarantined", 2))


def remove(root: str) -> None:
    """The source and its derived block go out of the file by hand."""
    _rewrite(root, lambda text: re.sub(rf"\[(?:{SRC}|{DER})\]\n.*?\n\n", "", text, flags=re.S))


def edit(root: str) -> None:
    """The source gets a new text of another length, the derived block one of the SAME length."""
    _rewrite(root, lambda text: text.replace(TEXT[SRC], NEW).replace(TEXT[DER], "RENEWEDER"))


CHANGES: dict[str, Callable[[str], None]] = {"erase": erase, "quarantine": quarantine, "remove": remove, "edit": edit}


def _config(root: str) -> dict[str, Any]:
    config: dict[str, Any] = json.loads(Path(root, "mind-mem.json").read_text(encoding="utf-8"))["recall"]
    return config


#: What the command lines wrote to stderr, for each run of a command form: a partial answer says so there.
ERRS: list[str] = []


def _printed(main: Callable[[], None], argv: list[str], capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    """The rows of ``--json``, after the text form of the same command gave the same ids and no other text."""
    rows: list[dict[str, Any]] = []
    with pytest.MonkeyPatch.context() as patch:
        for form in ([], ["--json"]):
            patch.setattr(sys, "argv", ["exit", *argv, *form])
            capsys.readouterr()
            main()
            captured = capsys.readouterr()
            out = captured.out
            ERRS.append(captured.err)
            if form:
                rows = json.loads(out)
            else:
                shown = out
    ids = re.findall(r"^\[-?[\d.]+\] (\S+) \(", shown, flags=re.M)
    assert ids == [row["_id"] for row in rows]
    assert {w for w in (*TEXT.values(), NEW) if w in shown} <= {w for w in (*TEXT.values(), NEW) if w in json.dumps(rows)}
    return rows


def _console(root: str, capsys: Any) -> list[dict[str, Any]]:
    """``mind-mem-recall``."""
    return _printed(_recall_core.main, ["--query", QUERY, "--workspace", root], capsys)


def _fts_command(root: str, capsys: Any) -> list[dict[str, Any]]:
    """``python -m mind_mem.sqlite_index query``."""
    return _printed(sqlite_index.main, ["query", "--query", QUERY, "--workspace", root], capsys)


def _vector_command(root: str, capsys: Any) -> list[dict[str, Any]]:
    """``python -m mind_mem.recall_vector --query``."""
    return _printed(recall_vector.main, ["--query", QUERY, "--workspace", root], capsys)


def _hybrid(root: str, _capsys: Any) -> list[dict[str, Any]]:
    return HybridBackend(_config(root)).search(QUERY, root)


def _batch(root: str, _capsys: Any) -> list[dict[str, Any]]:
    return search_batch(root, QUERY, config=_config(root))


def _recall(root: str, _capsys: Any) -> list[dict[str, Any]]:
    return recall(root, QUERY)


EXITS: dict[str, Callable[[str, Any], list[dict[str, Any]]]] = {
    "mind-mem-recall": _console,
    "sqlite_index query": _fts_command,
    "recall_vector --query": _vector_command,
    "HybridBackend.search": _hybrid,
    "search_batch": _batch,
    "recall()": _recall,
}
_VECTOR_EXITS = ("mind-mem-recall", "recall_vector --query", "search_batch", "HybridBackend.search", "recall()")
#: Every ``(backend, exit)`` pair that reads an index of that backend.
PAIRS = [
    *(("sqlite", name) for name in ("mind-mem-recall", "sqlite_index query", "HybridBackend.search", "recall()")),
    *(("local", name) for name in _VECTOR_EXITS if name != "HybridBackend.search"),
    *(("sqlite_vec", name) for name in _VECTOR_EXITS),
    ("hybrid", "HybridBackend.search"),
]


#: The backends whose rows are vectors: a row of a block that changed after the vector build waits for the next build.
VECTOR_BACKENDS = ("local", "sqlite_vec")


def named(rows: Any) -> bool:
    """Whether the last exit said that blocks changed after the vector build: in its marker, or on stderr for a command."""
    from mind_mem.vector_row_source import CHANGED_SENTENCE, changed_note

    said = changed_note(rows) is not None or any(CHANGED_SENTENCE in err for err in ERRS)
    ERRS.clear()
    return said


def unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch out every bind of a row to its current block: the leg's (full text and vector) and the exit's.

    The stale check goes too: a full-text index whose files changed sends its query to the scan, which reads the corpus.
    """
    from mind_mem import index_row_source, index_serving, search_exits, vector_row_source

    monkeypatch.setattr(index_serving, "serve_reason", lambda *_a, **_k: None)
    monkeypatch.setattr(index_row_source, "_keep_current", lambda _ws, _table, rows, _ok: list(rows))
    monkeypatch.setattr(vector_row_source, "bind_rows", lambda _ws, rows, *_a, **_k: [dict(r) for r in rows])
    monkeypatch.setattr(search_exits, "current_rows", lambda rows, *_a, **_k: rows)


def shown(rows: list[dict[str, Any]]) -> dict[str, str]:
    """``id -> the whole row as text``."""
    return {row["_id"]: json.dumps(row, default=str) for row in rows}
