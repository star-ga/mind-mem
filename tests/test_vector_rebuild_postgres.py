# Copyright 2026 STARGA, Inc.
"""The pgvector backfill writes every block or none, and a query never meets the vectors of another model.

The store is a stand-in with real transaction behaviour: what a transaction wrote is kept only when it ends
without an exception. No server and no psycopg are needed.
"""

from __future__ import annotations

import contextlib
import copy

import pytest

import mind_mem.block_store_postgres as pg
from mind_mem.recall_vector import VectorBackend
from mind_mem.vector_postgres_generation import backfill_vectors, embed_store_query
from mind_mem.vector_provenance import VectorIndexStale

BLOCKS = [{"_id": "D-20260101-001", "Statement": "one"}, {"_id": "D-20260101-002", "Statement": "two"}]


def test_maturity_select_has_fixed_fields_and_bound_conditions(monkeypatch):
    import ast
    import inspect
    import textwrap
    from types import SimpleNamespace
    from unittest.mock import Mock

    from mind_mem.recall_conditions import RecallConditions

    conditions_sql = pg.PostgresBlockStore._conditions_sql
    tree = ast.parse(textwrap.dedent(inspect.getsource(conditions_sql)))
    assert not any(isinstance(node, ast.JoinedStr) for node in ast.walk(tree))
    calls = []
    monkeypatch.setattr(pg, "_sql", lambda schema, template: template)
    cursor = Mock()
    cursor.execute.side_effect = lambda sql, values: calls.append((sql, list(values)))
    cursor.fetchall.return_value = []
    conditions = RecallConditions(event_id="event'7", min_maturity=0.5)
    where, bound = conditions_sql(SimpleNamespace(_schema="blocks"), cursor, conditions)
    [(sql, values)] = calls
    assert "metadata->'Maturity', metadata->'Status', metadata->'Lifecycle'" in sql
    assert "event'7" not in sql and values[-1] == "event'7"
    assert where.endswith(" AND id = ANY(%s)") and bound == [*values, []]


class Stop(BaseException):
    """A process that dies here."""


class _Result:
    def __init__(self, rows: list) -> None:
        self.rows = rows

    def fetchall(self) -> list:
        return self.rows

    def fetchone(self):
        return self.rows[0]


class _Db:
    """``vectors`` and ``meta`` are what is committed."""

    def __init__(self) -> None:
        self.vectors: dict[str, str] = {}
        self.meta: dict[str, str] | None = None
        self.stop_after_updates: int | None = None
        self._work: list | None = None

    @contextlib.contextmanager
    def connection(self):
        yield self

    @contextlib.contextmanager
    def transaction(self):
        before = copy.deepcopy((self.vectors, self.meta))
        try:
            yield
        except BaseException:
            self.vectors, self.meta = before
            raise

    @contextlib.contextmanager
    def cursor(self):
        yield _Cursor(self)

    def execute(self, sql: str, params: tuple = ()) -> _Result:
        if "to_regclass" in sql:
            return _Result([(None if self.meta is None else "vector_meta",)])
        if sql.startswith("CREATE TABLE"):
            self.meta = {} if self.meta is None else self.meta
        elif sql.startswith("SELECT key, value"):
            return _Result(list((self.meta or {}).items()))
        elif sql.startswith("SELECT COUNT"):
            return _Result([(sum(1 for block_id in self.vectors if block_id not in params[0]),)])
        elif sql.startswith("UPDATE"):
            if self.stop_after_updates == 0:
                raise Stop("in the middle of the inserts")
            if (self.stop_after_updates or 0) > 0:
                self.stop_after_updates -= 1
            self.vectors[params[1]] = params[0]
        elif sql.startswith("INSERT INTO"):
            if self.stop_after_updates == -1:
                raise Stop("between the vectors and the record")
            self.meta[params[0]] = params[1]
        return _Result([])


class _Cursor:
    def __init__(self, db: _Db) -> None:
        self.db = db
        self.result = _Result([])

    def execute(self, sql: str, params: tuple = ()) -> None:
        self.result = self.db.execute(sql, params)

    def fetchall(self) -> list:
        return self.result.fetchall()


class _Store:
    _schema = "mind_mem"
    _embedding_dim = 3

    def __init__(self, db: _Db) -> None:
        self.db = db

    def _get_pool(self) -> _Db:
        return self.db


@pytest.fixture()
def db(monkeypatch) -> _Db:
    monkeypatch.setattr(pg, "_sql", lambda schema, template: template)
    return _Db()


def _embed(texts: list[str], model: str) -> list[list[float]]:
    return [[1.0, float(len(model)), 2.0] for _ in texts]


def _run(db: _Db, model: str, embed=_embed, blocks: list | None = None):
    return backfill_vectors(_Store(db), BLOCKS if blocks is None else blocks, lambda b: b["Statement"], embed, model)


def _built(db: _Db) -> tuple:
    assert _run(db, "model-a") == (2, [])
    return copy.deepcopy((db.vectors, db.meta))


def test_a_complete_backfill_writes_vectors_and_record(db) -> None:
    """Positive control of the refusals below."""
    _built(db)
    assert sorted(db.vectors) == [b["_id"] for b in BLOCKS]
    assert db.meta == {"model_name": "model-a", "provider": "ollama", "dimension": "3"}


@pytest.mark.parametrize("fault", ["fails", "part"])
def test_a_failed_or_partial_embedding_writes_nothing(db, fault) -> None:
    """Planted fault: write each vector as soon as it arrives."""
    before = _built(db)

    def embed(texts: list[str], model: str) -> list[list[float]]:
        if texts == ["two"]:
            if fault == "fails":
                raise RuntimeError("down")
            return []
        return _embed(texts, model)

    written, errors = _run(db, "model-b", embed)
    assert written == 0 and [error["id"] for error in errors] == ["D-20260101-002"]
    assert (db.vectors, db.meta) == before


@pytest.mark.parametrize("updates", [1, -1], ids=["inserts", "metadata"])
def test_a_stop_inside_the_write_keeps_the_old_vectors_and_record(db, updates) -> None:
    before = _built(db)
    db.stop_after_updates = updates
    with pytest.raises(Stop):
        _run(db, "model-b")
    assert (db.vectors, db.meta) == before


def test_a_new_model_does_not_join_the_vectors_of_the_old_one(db) -> None:
    before = _built(db)
    written, errors = _run(db, "model-b", blocks=BLOCKS[:1])
    assert written == 0 and "model-a" in errors[0]["error"]
    assert (db.vectors, db.meta) == before


def test_a_query_is_embedded_with_the_recorded_model_or_not_at_all(db, monkeypatch) -> None:
    _built(db)
    asked: list[str] = []

    def ollama(self, texts):
        asked.append(self.config.get("ollama_embed_model", self.model_name))
        return [[1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(VectorBackend, "embed_ollama", ollama)
    assert embed_store_query(VectorBackend({"model": "model-a"}), _Store(db), "q") == [1.0, 0.0, 0.0]
    with pytest.raises(VectorIndexStale) as refused:
        embed_store_query(VectorBackend({"model": "model-b"}), _Store(db), "q")
    assert refused.value.leg_reason == "index_model_mismatch"
    assert asked == ["model-a"]
