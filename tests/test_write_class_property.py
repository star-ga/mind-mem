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
STRESS = {"markdown": range(1000, 1400), "postgres": range(1000, 1400)}
#: Per seed set, the least number of successful operator rollbacks and of undos that put a record back (N9):
#: a schedule that refuses every rollback or restores nothing tests nothing, so a set below its floor fails.
FLOORS = {"markdown": (1, 4), "postgres": (1, 4), "encrypted": (0, 1), "markdown-stress": (10, 80), "postgres-stress": (10, 80)}
STATS: dict[str, dict[str, int]] = {}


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
    meta = history[0]
    stats = STATS.setdefault(backend + ("-stress" if seed >= 1000 else ""), {"seeds": 0, "rollbacks_ok": 0, "restores": 0, "crash": 0})
    stats["seeds"] += 1
    stats["rollbacks_ok"] += int(meta.get("rollbacks_ok", 0))
    stats["restores"] += int(meta.get("restores", 0))
    stats["crash"] += int(meta.get("fault") == "crash")
    if violations:
        out = tmp_path / f"history-{backend}-{seed}.json"
        out.write_text(json.dumps({"history": history, "final": final, "violations": violations}, indent=2), encoding="utf-8")
        pytest.fail(f"seed {seed} on {backend}: {violations} (history: {out})")


@pytest.mark.parametrize("backend,seed", [(b, s) for b, seeds in SEEDS.items() for s in seeds])
def test_no_lost_write_and_no_silent_leftover(backend, seed, pool, tmp_path, monkeypatch) -> None:
    _one(backend, seed, pool, tmp_path, monkeypatch)


@pytest.mark.stress
@pytest.mark.parametrize("backend,seed", [(b, s) for b, seeds in STRESS.items() for s in seeds])
def test_no_lost_write_and_no_silent_leftover_stress(backend, seed, pool, tmp_path, monkeypatch) -> None:
    _one(backend, seed, pool, tmp_path, monkeypatch)


def _floor(name: str, seeds: range) -> None:
    stats = STATS.get(name, {})
    if stats.get("seeds", 0) < len(seeds):
        pytest.skip(f"the whole {name} seed set did not run in this session ({stats.get('seeds', 0)} of {len(seeds)})")
    rollbacks, restores = FLOORS[name]
    print(f"seed set {name}: {stats}")
    assert stats["rollbacks_ok"] >= rollbacks and stats["restores"] >= restores, f"{name} is below its floor {FLOORS[name]}: {stats}"


@pytest.mark.parametrize("backend", sorted(SEEDS))
def test_the_seed_set_reaches_its_floor_of_rollbacks_and_restores(backend) -> None:
    """Runs after the seeds of its set (file order); a partial run skips, a full run below the floor fails."""
    _floor(backend, SEEDS[backend])


@pytest.mark.stress
@pytest.mark.parametrize("backend", sorted(STRESS))
def test_the_stress_seed_set_reaches_its_floor(backend) -> None:
    _floor(f"{backend}-stress", STRESS[backend])
