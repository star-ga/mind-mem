"""Helpers for the at-rest tests: a workspace indexed plain, a raw byte search
of every file under it and of the temp directory, and a count of the rows that
each derived store holds of one corpus file."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from _sealed_workspace import SEALED_ID, SEALED_SECRET, make_workspace

from mind_mem.sqlite_uri import read_only_uri

SEALED_REL = "tasks/TASKS.md"
#: Held only by a field that no FTS column takes, so only ``json_blob`` holds it.
JSON_TOKEN = "kestrelvaultjson"
TOKENS = (SEALED_SECRET, JSON_TOKEN)


def indexed_workspace(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace whose recall index and vector index were built while every file was plain."""
    from mind_mem import recall_vector
    from mind_mem.sqlite_index import build_index

    ws = make_workspace(root)
    corpus = ws / SEALED_REL
    corpus.write_text(corpus.read_text(encoding="utf-8").replace("Status:", f"Ledger: {JSON_TOKEN}\nStatus:"), encoding="utf-8")
    build_index(str(ws), incremental=False)
    real_init = recall_vector.VectorBackend.__init__

    def init(self, config):  # noqa: ANN001
        real_init(self, config)
        monkeypatch.setattr(self, "embed", lambda texts: [[1.0, 0.0] for _ in texts])
        monkeypatch.setattr(self, "_embed_for_provider", lambda texts: [[1.0, 0.0] for _ in texts])

    monkeypatch.setattr(recall_vector.VectorBackend, "__init__", init)
    recall_vector.VectorBackend({}).index(str(ws))
    return ws


def files_holding(ws: Path, token: str, *extra_dirs: Path) -> list[str]:
    """Each file under *ws* (the sealed corpus file aside) and under *extra_dirs* whose raw bytes hold *token*."""
    needle = token.lower().encode("utf-8")
    found = []
    for base in (ws, *extra_dirs):
        for path in base.rglob("*"):
            if not path.is_file() or (base == ws and path.relative_to(ws).as_posix() == SEALED_REL):
                continue
            if needle in path.read_bytes().lower():
                found.append(path.relative_to(base).as_posix())
    return sorted(found)


def rows_of(ws: Path, rel: str = SEALED_REL, ids: tuple[str, ...] = (SEALED_ID,)) -> dict[str, int]:
    """Rows that each derived store holds of *rel* and its block ids; empty when it holds none.

    Table names come from ``sqlite_master``: a row counts when any column equals
    the file path or a block id. ``file_state`` and ``meta`` are not content.
    """
    out: dict[str, int] = {}
    keys = {rel, *ids}
    db = ws / ".mind-mem-index" / "recall.db"
    if db.is_file():
        conn = sqlite3.connect(read_only_uri(str(db)), uri=True)
        try:
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
            for table in tables:
                if table in ("file_state", "meta"):
                    continue
                n = sum(1 for row in conn.execute(f'SELECT * FROM "{table}"') if keys & {v for v in row if isinstance(v, str)})  # nosec B608
                if n:
                    out[table] = n
        finally:
            conn.close()
    vec = ws / ".mind-mem-vectors" / "index.json"
    if vec.is_file():
        blocks = json.loads(vec.read_text(encoding="utf-8")).get("blocks", [])
        n = sum(1 for b in blocks if b.get("_id") in ids or b.get("file") == rel)
        if n:
            out["vectors"] = n
    return out
