# Copyright 2026 STARGA, Inc.
"""Property suite of the 5.0.4 write class: seeded door processes against an apply with a fault, checked by lineage.

Default run: 20 seeds on Markdown and on Postgres, 4 seeds on encrypted
Markdown. ``-m stress``: 400 seeds on each of Markdown and Postgres. Each
failure names its seed and the JSON file of its history. The oracle is
:mod:`write_class.lineage_oracle` (no lost write, no silent leftover,
untouched records stay byte-identical, no stray file removal, replies name
every kept record). The Postgres legs read ``MIND_MEM_TEST_PG_DSN`` and skip
without it.
"""

from __future__ import annotations

import json
import multiprocessing
import os

import pytest
from write_class.harness import PASSPHRASE, make_workspace, run

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
SEEDS = {"markdown": range(1, 21), "postgres": range(1, 21), "encrypted": range(1, 5)}


@pytest.fixture(scope="module")
def pool():
    from _write_workers import warm_worker

    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(3) as workers:
        for job in [workers.apply_async(warm_worker) for _ in range(3)]:
            job.get(timeout=120)
        yield workers


def _drop(schema: str | None) -> None:
    if schema:
        import psycopg

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _one(backend: str, seed: int, pool, tmp_path, monkeypatch) -> None:
    if backend == "postgres" and not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    if backend == "encrypted":
        monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    ws, schema = make_workspace(str(tmp_path), backend, seed, _DSN)
    try:
        with monkeypatch.context() as patch:
            history, final, violations = run(ws, pool, seed, str(tmp_path / f"marks-{seed}"), patch)
    finally:
        _drop(schema)
    if violations:
        out = tmp_path / f"history-{backend}-{seed}.json"
        out.write_text(json.dumps({"history": history, "final": final, "violations": violations}, indent=2), encoding="utf-8")
        pytest.fail(f"seed {seed} on {backend}: {violations} (history: {out})")


@pytest.mark.parametrize("backend,seed", [(b, s) for b, seeds in SEEDS.items() for s in seeds])
def test_no_lost_write_and_no_silent_leftover(backend, seed, pool, tmp_path, monkeypatch) -> None:
    _one(backend, seed, pool, tmp_path, monkeypatch)


@pytest.mark.stress
@pytest.mark.parametrize("backend,seed", [(b, s) for b in ("markdown", "postgres") for s in range(1000, 1400)])
def test_no_lost_write_and_no_silent_leftover_stress(backend, seed, pool, tmp_path, monkeypatch) -> None:
    _one(backend, seed, pool, tmp_path, monkeypatch)
