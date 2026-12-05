# Copyright 2026 STARGA, Inc.
"""Property suite of the 5.0.4 write class: seeded door processes against an apply with a fault, checked by lineage.

Default run: 20 seeds on Markdown and on Postgres, 4 seeds on encrypted
Markdown. ``-m stress``: 400 seeds on each of Markdown and Postgres. Each
failure names its seed and the JSON file of its history. A seed set that ran
in pieces (``-k``, one process each) is checked against its floor by a last
run of the floor test with the same ``MIND_MEM_PROPERTY_STATS`` file, which
every seed appends its counts to. The oracle is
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
from write_class.harness import PASSPHRASE, RECORDS, fault_of, make_workspace, run, same_target

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
SEEDS = {"markdown": range(1, 21), "postgres": range(1, 21), "encrypted": range(1, 5)}
STRESS = {"markdown": range(1000, 1400), "postgres": range(1000, 1400)}
#: Per seed set, the least number of undos that put a record back (N9; measured, with a margin). The least number of
#: successful operator rollbacks is every forced one of the set (F9): a seed set below either floor fails.
RESTORES = {"markdown": 6, "postgres": 6, "encrypted": 1, "markdown-stress": 120, "postgres-stress": 120}
STATS: dict[str, dict[str, int]] = {}
_STATS_FILE = os.environ.get("MIND_MEM_PROPERTY_STATS", "")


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
    name = backend + ("-stress" if seed >= 1000 else "")
    row = {"set": name, "seed": seed, "rollbacks_ok": int(meta.get("rollbacks_ok", 0)), "restores": int(meta.get("restores", 0))}
    _add(STATS.setdefault(name, {}), row)
    if _STATS_FILE:
        with open(_STATS_FILE, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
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


def _add(stats: dict[str, int], row: dict) -> None:
    for key in ("rollbacks_ok", "restores"):
        stats[key] = stats.get(key, 0) + row[key]
    stats["seeds"] = stats.get("seeds", 0) + 1


def _from_file(name: str, seeds: range) -> dict[str, int]:
    """The counts of seed set *name* from the stats file of a run in pieces (the last row of each seed)."""
    rows: dict[int, dict] = {}
    with open(_STATS_FILE, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["set"] == name and row["seed"] in seeds:
                rows[row["seed"]] = row
    stats: dict[str, int] = {}
    for row in rows.values():
        _add(stats, row)
    return stats


def _floor(name: str, seeds: range) -> None:
    stats = STATS.get(name, {})
    if stats.get("seeds", 0) < len(seeds) and _STATS_FILE and os.path.isfile(_STATS_FILE):
        stats = _from_file(name, seeds)
    if stats.get("seeds", 0) < len(seeds):
        pytest.skip(f"the whole {name} seed set did not run in this session ({stats.get('seeds', 0)} of {len(seeds)})")
    floor = (sum(1 for s in seeds if fault_of(s) == "rollback"), RESTORES[name])
    print(f"seed set {name}: {stats}, floor {floor}")
    assert floor[0] > 0, f"{name} has no forced rollback: its floor tests nothing"
    assert stats["rollbacks_ok"] >= floor[0] and stats["restores"] >= floor[1], f"{name} is below its floor {floor}: {stats}"


def test_a_gap_only_proposal_still_gets_a_same_content_target() -> None:
    """B1: a staged proposal of gap ops only has no record nonces; the same-content door write picks a test record."""
    import random

    assert same_target(random.Random(1082), {}) in RECORDS[:3]


@pytest.mark.parametrize("backend", sorted(SEEDS))
def test_the_seed_set_reaches_its_floor_of_rollbacks_and_restores(backend) -> None:
    """Runs after the seeds of its set (file order); a partial run skips, a full run below the floor fails."""
    _floor(backend, SEEDS[backend])


@pytest.mark.stress
@pytest.mark.parametrize("backend", sorted(STRESS))
def test_the_stress_seed_set_reaches_its_floor(backend) -> None:
    _floor(f"{backend}-stress", STRESS[backend])
