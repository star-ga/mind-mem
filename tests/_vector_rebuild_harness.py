# Copyright 2026 STARGA, Inc.
"""Stand-ins for the vector rebuild tests: the vec0 table as a plain SQLite table, and embedders by model name.

The transactions are real SQLite transactions. Only the ``vec0`` module and the embedding servers are stood in for,
so a stop between two statements leaves what SQLite would leave.
"""

from __future__ import annotations

import math
import os
import re
import sqlite3
import struct
import sys
import types

import pytest

from mind_mem.recall_vector import VectorBackend

QUERY = "rotate the signing key"
DB = os.path.join(".mind-mem-index", "recall.db")


class Stop(BaseException):
    """A process that dies here: no handler of the code under test may catch it."""


def _blob(vector: list[float]) -> bytes:
    return struct.pack(f"{len(vector)}f", *vector)


def _distance(left: bytes, right: bytes) -> float:
    a, b = (struct.unpack(f"{len(blob) // 4}f", blob) for blob in (left, right))
    if len(a) != len(b):
        raise ValueError("dimension mismatch")
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return 1.0 - sum(x * y for x, y in zip(a, b)) / norm


class Vec0Conn(sqlite3.Connection):
    """``CREATE ... USING vec0`` makes a plain table and ``MATCH`` is a distance sort; ``stops`` kills a statement."""

    #: ``[part of the SQL, how many such statements still pass]``; empty for no stop.
    stops: list = []

    def execute(self, sql, parameters=()):  # type: ignore[override]
        text = sql
        if "USING vec0" in text:
            name = re.search(r"(\w+)\s+USING vec0", text).group(1)
            text = f"CREATE TABLE IF NOT EXISTS {name}(block_id TEXT PRIMARY KEY, embedding BLOB)"
        elif " MATCH " in text:
            table = re.search(r"FROM\s+(\w+)", text).group(1)
            text = f"SELECT block_id, vec_distance(embedding, ?1) AS distance FROM {table} ORDER BY distance, block_id LIMIT ?2"
        if Vec0Conn.stops and Vec0Conn.stops[0] in sql:
            if Vec0Conn.stops[1] == 0:
                raise Stop(Vec0Conn.stops[0])
            Vec0Conn.stops[1] -= 1
        return super().execute(text, parameters)


def _connect(self, workspace: str, readonly: bool = False):
    path = self._sqlite_vec_db_path(workspace)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, factory=Vec0Conn) if readonly else sqlite3.connect(path, factory=Vec0Conn)
    conn.create_function("vec_distance", 2, _distance)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


class Models:
    """The embedding providers. A vector depends on the model name, so two models never give the same vectors.

    ``down`` names providers that refuse; ``short`` drops that many vectors from the end of each ollama answer.
    """

    def __init__(self) -> None:
        self.down: set[str] = set()
        self.short = 0
        self.calls: list[tuple[str, str, int]] = []  # (provider, model, number of texts)

    def answer(self, provider: str, model: str, texts: list[str]) -> list[list[float]]:
        if provider in self.down:
            raise RuntimeError(f"{provider} is down")
        self.calls.append((provider, model, len(texts)))
        salt = float(sum(map(ord, model)) % 11 + 1)
        return [[1.0, float(len(text) % 5), salt] for text in texts]

    def texts_embedded(self, model: str) -> int:
        return sum(count for _provider, name, count in self.calls if name == model)


def install_embedders(monkeypatch: pytest.MonkeyPatch) -> Models:
    """Stand in for the providers only; the real fallback chain runs above them."""
    models = Models()

    def ollama(self, texts):
        vectors = models.answer("ollama", self.config.get("ollama_embed_model", self.model_name), texts)
        return vectors[: len(vectors) - models.short]

    monkeypatch.setattr(VectorBackend, "embed_ollama", ollama)
    monkeypatch.setattr(VectorBackend, "embed_fastembed", lambda self, texts: models.answer("fastembed", self.model_name, texts))
    monkeypatch.setattr(VectorBackend, "embed", lambda self, texts: models.answer("sentence-transformers", self.model_name, texts))
    return models


def install(monkeypatch: pytest.MonkeyPatch) -> Models:
    """The vec0 stand-in and the embedders."""
    Vec0Conn.stops = []
    stand_in = types.SimpleNamespace(serialize_float32=_blob, load=lambda _conn: None)
    monkeypatch.setitem(sys.modules, "sqlite_vec", stand_in)
    monkeypatch.setattr(VectorBackend, "_connect_sqlite_vec", _connect)
    return install_embedders(monkeypatch)


def backend(model: str = "model-a", provider: str = "sqlite_vec", **extra) -> VectorBackend:
    return VectorBackend({"provider": provider, "model": model, **extra})


def block(block_id: str, statement: str) -> str:
    return f"[{block_id}]\nDate: 2026-01-01\nStatus: active\nStatement: {statement}\n\n"


def corpus(workspace, decisions: dict[str, str], tasks: dict[str, str] | None = None) -> str:
    """Write the decision file (and the task file) of *workspace*; give the workspace path."""
    for folder, name, blocks in (("decisions", "DECISIONS.md", decisions), ("tasks", "TASKS.md", tasks)):
        if blocks is None:
            continue
        os.makedirs(os.path.join(str(workspace), folder), exist_ok=True)
        with open(os.path.join(str(workspace), folder, name), "w", encoding="utf-8") as handle:
            handle.write("".join(block(block_id, text) for block_id, text in blocks.items()))
    return str(workspace)


def state(workspace: str) -> dict:
    """Every vector table, every metadata row and every metadata file, as they are on disk."""
    conn = sqlite3.connect(os.path.join(workspace, DB))
    try:
        names = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE 'vec_blocks%'")]
        tables = {name: conn.execute(f"SELECT block_id, embedding FROM {name} ORDER BY block_id").fetchall() for name in names}
        meta = conn.execute("SELECT key, value FROM vec_meta_info ORDER BY key").fetchall()
    finally:
        conn.close()
    folder = os.path.join(workspace, ".mind-mem-index")
    files = {}
    for name in sorted(os.listdir(folder)):
        if name.startswith("vec_meta") and name.endswith(".json"):
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                files[name] = handle.read()
    return {"tables": tables, "meta": meta, "files": files}


def served(vector_backend: VectorBackend, workspace: str) -> list[tuple[str, str]]:
    """``(id, excerpt)`` of each hit, from the index rows, sorted by id."""
    return sorted((hit["_id"], hit["excerpt"]) for hit in vector_backend.search(workspace, QUERY, limit=10))
