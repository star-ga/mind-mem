# Copyright 2026 STARGA, Inc.
"""B34 with a second process: ``mm wal-replay`` refuses while another process holds an apply lock, and writes nothing.

A crashed apply leaves its journal ``running`` (one op written). Another
process then holds ONE lock only: on Postgres the database apply lock (an
apply in another workspace folder on the same schema), on Markdown the
workspace apply lock. ``mm wal-replay`` in a third process must exit 1 and
change nothing; once the holder lets go, the replay undoes the dead apply.
Up to the 5.0.4 approval the B34 test held the lock in a thread and covered
Markdown only, so a replay that took the workspace lock alone stayed green
(mutant MB34db). The Postgres leg reads ``MIND_MEM_TEST_PG_DSN``.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
from test_undo_journal_crash_points import CHILD, _env, _stage
from write_class.harness import RECORDS, lineage, make_workspace

from mind_mem import undo_journal
from mind_mem.storage import get_block_store

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
_HOLD_PG = (
    "import sys, psycopg; c = psycopg.connect(sys.argv[1], autocommit=True);"
    " c.execute('SELECT pg_advisory_lock(hashtextextended(%s, 0))', (sys.argv[2],)); print('held', flush=True); sys.stdin.read()"
)
_HOLD_MD = (
    "import sys; from mind_mem.mind_filelock import FileLock\nwith FileLock(sys.argv[1]):\n    print('held', flush=True); sys.stdin.read()"
)
_REPLAY = (
    "import sys; from mind_mem import apply_state, mm_cli, rollback_rows; apply_state.ROLLBACK_LOCK_WAIT = 1;"
    " rollback_rows.APPLY_LOCK_WAIT = 2; sys.exit(mm_cli.main(['wal-replay', sys.argv[1]]))"
)


def _replay(ws: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", _REPLAY, ws], env=_env(), capture_output=True, text=True, encoding="utf-8", timeout=120)


@pytest.mark.parametrize("backend", ["markdown", "postgres"])
def test_wal_replay_refuses_while_another_process_holds_one_apply_lock(backend, tmp_path, monkeypatch) -> None:
    if backend == "postgres" and not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    ws, schema = make_workspace(str(tmp_path), backend, 34, _DSN)
    holder = None
    try:
        pid = _stage(ws)
        crashed = subprocess.run([sys.executable, CHILD, ws, "between_ops", pid, "apply"], env=_env(), capture_output=True, timeout=120)
        assert crashed.returncode == 17, crashed.stderr[-2000:]
        mid = lineage(get_block_store(ws).get_by_id(RECORDS[0]))
        assert "c1" in mid, mid  # the dead apply's first op landed; its journal is running
        if backend == "postgres":  # only the database apply lock (another folder's apply on this schema)
            args = [sys.executable, "-c", _HOLD_PG, _DSN, f"mind_mem.apply:{schema}"]
        else:  # only the workspace apply lock
            args = [sys.executable, "-c", _HOLD_MD, os.path.join(os.path.realpath(ws), ".mind-mem-apply")]
        holder = subprocess.Popen(args, env=_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        refused = _replay(ws)
        assert refused.returncode == 1, refused.stdout + refused.stderr[-2000:]
        assert lineage(get_block_store(ws).get_by_id(RECORDS[0])) == mid, "the replay wrote while an apply held a lock"
        assert len(undo_journal.pending(ws)) == 1
        holder.communicate("", timeout=60)  # the holder lets go
        holder = None
        settled = _replay(ws)
        assert settled.returncode == 0, settled.stdout + settled.stderr[-2000:]
        assert "c1" not in lineage(get_block_store(ws).get_by_id(RECORDS[0])) and undo_journal.pending(ws) == []
    finally:
        if holder is not None:
            holder.kill()
        if schema:
            import psycopg

            with psycopg.connect(_DSN, autocommit=True) as conn:
                conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
