"""Outcome-attribution persistence over the calibration store.

The SQL half of :mod:`mind_mem.outcome_attribution`. These are plain
functions over the **same** :class:`~mind_mem.connection_manager.ConnectionManager`
that :class:`mind_mem.calibration.CalibrationManager` already owns — same
``.mind-mem-index/recall.db``, same schema script — split out only to keep
``calibration.py`` inside the module size budget.
:class:`~mind_mem.calibration.CalibrationManager` exposes each of them as a
method; nothing here opens a second store.

Determinism: every read is unwindowed (no clock, no rolling window), so the
counts the recall validity gate scores on are a pure function of stored
state. The one clock value written (``recorded_at``) is provenance and is
injectable.

Copyright (c) STARGA, Inc.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any

from .approval_identity import identity_of, is_verified_actor
from .calibration import _DB_REL_PATH, _MAX_OUTCOME_PAGE, _OUTCOME_TO_FEEDBACK
from .connection_manager import ConnectionManager
from .observability import get_logger, metrics
from .outcome_actors import ANONYMOUS_ACTOR, init_outcome_schema, read_actor_signals
from .outcome_attribution import (
    MIN_OUTCOME_EVIDENCE,
    OutcomeSignal,
    bounded_field,
    canonical_outcome_id,
    normalize_block_ids,
    validate_outcome,
)
from .outcome_folds import open_fold

_log = get_logger("outcome_store")

__all__ = [
    "get_outcome_signals",
    "get_outcome_stats",
    "list_outcomes",
    "record_outcome",
]

#: Calibration-projection identity used when a report carries no ``actor_id``.
#: Unattributed reports deliberately share this one vote instead of each
#: minting a fresh one, so an anonymous reporter can never outvote a named one.
_ANONYMOUS_ACTOR = ANONYMOUS_ACTOR

#: Ceiling applied to per-block outcome counts before they reach a score.
#: Twice :data:`MIN_OUTCOME_EVIDENCE` — enough for a pattern to be visible and
#: for a majority to be readable, and no more.
_OUTCOME_COUNT_CAP = 2 * MIN_OUTCOME_EVIDENCE


def _projection_query_id(actor_id: str) -> str:
    """Return the ``calibration_feedback.query_id`` one reporter votes under.

    The opt-in calibration projection is keyed on the **reporter**, not on the
    outcome id, so the store's pre-existing ``UNIQUE(query_id, block_id,
    feedback)`` constraint collapses every report one caller makes about a
    given block+verdict into a single vote. Keying on the outcome id instead
    minted a fresh vote per distinct report, which let one caller move a
    block's calibration weight without bound.

    The actor is folded as every identity is (strip, casefold, legacy name),
    so one reporter is one vote whatever its spelling. A blank or unverified
    ``actor_id`` falls back to the fixed
    :data:`_ANONYMOUS_ACTOR` sentinel: such reports share one vote.
    """
    return f"outcome:{identity_of(actor_id) or _ANONYMOUS_ACTOR}"


def _workspace_of(mgr: ConnectionManager) -> str:
    """Recover the workspace root from the manager's database path.

    The inverse of ``calibration._db_path``, spelled with the same constant
    so the two cannot drift: if the index ever moves, this follows it rather
    than pointing at a stale ancestor. Used by explicit served-run validation and the OFF-by-default
    profile leg below.
    """
    db_path = os.path.abspath(mgr.db_path)
    suffix = os.sep + _DB_REL_PATH.replace("/", os.sep)
    if db_path.endswith(suffix):
        return db_path[: -len(suffix)]
    return os.path.dirname(os.path.dirname(db_path))


def _profiled(verdict: str) -> bool:
    """Whether a report of *verdict* goes into the per-provider noise profile. OFF by default, probed quietly."""
    try:
        from .outcome_folds import wanted

        return wanted(verdict)
    except Exception as exc:  # pragma: no cover — degradation path
        _log.warning("llm_noise_profile_update_failed", error=str(exc))
        return False


def _fold_into_noise_profile(
    mgr: ConnectionManager,
    ids: list[str],
    verdict: str,
    *,
    outcome_id: str,
    actor_id: str,
    tool_id: str,
    recorded_at: str,
) -> None:
    """Feed one report into the per-provider noise profile, once (``v4.llm_noise_profile``).

    Four properties this call site owns, rather than the profiler:

    * it folds only a report whose fold is open: the transaction that inserted
      the report opened it, and the fold closes it. A replay of a folded report
      moves no reliability, and a replay of one whose process ended before the
      fold does it now (:mod:`mind_mem.outcome_folds`);
    * a build with the flag unset does not call it: no log line, no file, no
      change to the returned envelope;
    * it runs strictly after the transaction commits, so a profile write
      can never roll the outcome back;
    * it reads no block content — only the ids the caller already named —
      so it needs no ``admit_corpus`` pass and cannot serve quarantined
      material.
    """
    try:
        from .outcome_folds import fold

        fold(mgr, _workspace_of(mgr), outcome_id, ids, verdict, tool_id=tool_id, actor_id=actor_id, recorded_at=recorded_at)
    except Exception as exc:  # pragma: no cover — degradation path
        # The outcome row is already committed and returned; a sidecar
        # profile must never turn a successful write into a failure.
        _log.warning("llm_noise_profile_update_failed", error=str(exc))


def _resolve_run_binding(
    workspace: str,
    block_ids: Iterable[str] | None,
    query_id: str,
    run_id: str,
) -> tuple[tuple[str, ...], str, str]:
    """Resolve an explicit served-run identity before opening a write path.

    ``query_id`` remains a legacy, caller-supplied label.  Only ``run_id`` is
    validated against this workspace's append-only served ledger.  The
    physical outcome column is still named ``query_id`` for old rows and
    readers; the returned third value is the explicit semantic run binding.
    """
    if not run_id:
        return normalize_block_ids(block_ids), query_id, ""

    if query_id and query_id != run_id:
        raise ValueError("query_id and run_id disagree; refusing a conflicting outcome binding")
    if len(run_id) != 64 or any(char not in "0123456789abcdef" for char in run_id):
        raise ValueError("run_id must be a 64-character lowercase hexadecimal served-run identity")

    from .served_ledger import (
        _append_lock,
        ledger_enabled,
        ledger_path,
        read_served_runs,
        verify_served_chain,
    )

    if not ledger_enabled(workspace):
        raise ValueError("run_id cannot be validated because the served-set ledger is disabled")
    if not os.path.isdir(os.path.dirname(ledger_path(workspace))):
        raise ValueError("run_id does not identify a served run in this workspace")

    # All ledger writers use this lock.  Validate the chain and select the row
    # from one stable snapshot, so a concurrent append cannot change the file
    # between integrity verification and membership selection.
    with _append_lock(workspace):
        chain = verify_served_chain(workspace)
        if not chain.ok:
            raise ValueError(f"served-run ledger integrity check failed: {chain.reason}")
        served_run = next((row for row in read_served_runs(workspace) if row.run_id == run_id), None)
        if served_run is None:
            raise ValueError("run_id does not identify a served run in this workspace")

    ids = normalize_block_ids(served_run.ids if block_ids is None else block_ids)
    served_ids = set(served_run.ids)
    outside = sorted(set(ids) - served_ids)
    if outside:
        raise ValueError(f"block_ids are not in the served run: {outside}")
    # Store the explicit identity in the historical physical column so all
    # existing run_precision readers continue to join it.
    return ids, run_id, run_id


def record_outcome(
    mgr: ConnectionManager,
    block_ids: Iterable[str] | None,
    outcome: str,
    *,
    query_id: str = "",
    run_id: str = "",
    task_id: str = "",
    actor_id: str = "",
    session_id: str = "",
    tool_id: str = "",
    evidence: str = "",
    recorded_at: str | None = None,
    project_to_calibration: bool = False,
) -> dict[str, Any]:
    """Record whether acting on ``block_ids`` actually worked.

    Appends to ``recall_outcome``. With ``project_to_calibration`` the
    same verdicts are additionally written into ``calibration_feedback``
    (success -> accepted, failure -> rejected, neutral -> ignored) so
    the pre-existing per-block weight loop sees utility too.

    That projection is **opt-in** on purpose: ``_recall_core`` applies
    calibration weights unconditionally, so projecting by default would
    move recall scores for callers who never enabled the validity-gate
    outcome signal. Default-off keeps flag-off byte-identical; the
    deterministic, unwindowed ``recall_outcome`` counts are what the
    validity gate reads either way.

    Idempotent: the outcome id is the SHA-256 of the canonical payload,
    so a replay conflicts on the primary key and changes nothing —
    including the originally stored ``recorded_at``.

    Bounded per reporter: the projected feedback row is keyed on
    ``actor_id`` (see :func:`_projection_query_id`), not on the outcome id,
    so one reporter contributes at most one calibration vote per
    block+verdict no matter how many distinct reports it files. Its whole
    influence on a block is therefore three rows — one ``accepted``, one
    ``rejected``, one ``ignored`` — and ``projected`` is 0 on every report
    after the first for that pair.

    Never mutates block content: the only writes are to this sidecar
    index database. Corpus changes go through ``propose_update``.

    One further sidecar, OFF by default (``v4.llm_noise_profile``): a report
    is folded once into the per-provider reliability profile, by the call that
    inserted it or, when that one ended early, by a replay — see
    :func:`_fold_into_noise_profile`. With the flag unset
    nothing is read, written or logged, and the returned envelope is
    unchanged.
    """
    verdict = validate_outcome(outcome)
    query_id = bounded_field("query_id", query_id)
    run_id = bounded_field("run_id", run_id)
    ids, query_id, bound_run_id = _resolve_run_binding(_workspace_of(mgr), block_ids, query_id, run_id)
    task_id = bounded_field("task_id", task_id)
    actor_id = bounded_field("actor_id", actor_id)
    session_id = bounded_field("session_id", session_id)
    tool_id = bounded_field("tool_id", tool_id)
    evidence = bounded_field("evidence", evidence)

    outcome_id, payload_hash = canonical_outcome_id(
        ids,
        verdict,
        run_id=bound_run_id,
        task_id=task_id,
        actor_id=actor_id,
        session_id=session_id,
        tool_id=tool_id,
        evidence=evidence,
    )
    stamp = recorded_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    feedback = _OUTCOME_TO_FEEDBACK[verdict]
    verified = int(is_verified_actor(actor_id))  # an unverified actor_id is kept for audit and votes as the anonymous actor
    projected_query_id = _projection_query_id(actor_id if verified else "")
    recorded = 0
    projected = 0
    profiled = _profiled(verdict)

    with mgr.write_lock:
        conn = mgr.get_write_connection()
        conn.row_factory = sqlite3.Row
        init_outcome_schema(conn)
        if profiled:
            open_fold(conn, outcome_id)  # in the transaction of the rows; only for a report that is new
        for bid in ids:
            cur = conn.execute(
                """INSERT INTO recall_outcome
                   (outcome_id, block_id, outcome, query_id, task_id, actor_id,
                    session_id, tool_id, evidence, payload_hash, recorded_at, actor_verified)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(outcome_id, block_id) DO UPDATE SET actor_verified = 1
                   WHERE excluded.actor_verified = 1 AND recall_outcome.actor_verified = 0
                   AND recall_outcome.actor_id = excluded.actor_id""",  # a verified replay upgrades only its own actor's row
                (outcome_id, bid, verdict, query_id, task_id, actor_id, session_id, tool_id, evidence, payload_hash, stamp, verified),
            )
            recorded += max(0, cur.rowcount)

            # Opt-in projection into the pre-existing feedback loop.
            if project_to_calibration:
                projected += max(
                    0,
                    conn.execute(
                        """INSERT INTO calibration_feedback
                           (query_id, query_text, query_type, block_id, feedback, created_at)
                           VALUES (?, '', 'OUTCOME', ?, ?, ?)
                           ON CONFLICT(query_id, block_id, feedback) DO NOTHING""",
                        (projected_query_id, bid, feedback, stamp),
                    ).rowcount,
                )

        conn.commit()

        stored = conn.execute(
            """SELECT recorded_at FROM recall_outcome
               WHERE outcome_id = ? ORDER BY block_id LIMIT 1""",
            (outcome_id,),
        ).fetchone()

    effective_stamp = stored["recorded_at"] if stored else stamp

    if profiled:
        _fold_into_noise_profile(
            mgr,
            list(ids),
            verdict,
            outcome_id=outcome_id,
            actor_id=actor_id,
            tool_id=tool_id,
            recorded_at=effective_stamp,
        )

    metrics.inc("outcome_recorded", recorded)
    _log.info(
        "outcome_recorded",
        outcome_id=outcome_id,
        outcome=verdict,
        blocks=len(ids),
        recorded=recorded,
    )

    return {
        "outcome_id": outcome_id,
        "payload_hash": payload_hash,
        "outcome": verdict,
        "block_ids": list(ids),
        "blocks": len(ids),
        "recorded": recorded,
        "duplicate": len(ids) - recorded,
        "idempotent": recorded == 0,
        "recorded_at": effective_stamp,
        "projected": projected,
        "calibration_feedback": feedback if project_to_calibration else "",
        "query_id": query_id,
        "run_id": bound_run_id,
        "task_id": task_id,
        "actor_id": actor_id,
        "session_id": session_id,
        "tool_id": tool_id,
        "evidence": evidence,
    }


def get_outcome_signals(mgr: ConnectionManager, block_ids: list[str]) -> dict[str, OutcomeSignal]:
    """Batch per-block utility evidence, keyed by block id.

    Unwindowed on purpose: this feeds the validity gate, whose scored
    path must contain no clock. Blocks with no attributed outcome are
    simply absent (the caller reads absence as neutral).

    Saturating by contract: every returned count is clamped to
    :data:`_OUTCOME_COUNT_CAP` (twice :data:`MIN_OUTCOME_EVIDENCE`, i.e.
    ``6``). One thousand reports of the same verdict on a block therefore
    read as ``6`` — a stated invariant, not an accident of the arithmetic.
    Volume past the cap buys no further movement in either direction, so
    reporting the same verdict harder cannot promote or bury a block. The
    clamp is a no-op at honest volumes (any count at or below the cap is
    returned unchanged) and is applied only on this scored path;
    :func:`get_outcome_stats` still reports true totals for operators.
    ``corroborated`` counts DISTINCT actors (:mod:`mind_mem.outcome_actors`).
    """
    if not block_ids:
        return {}

    conn = mgr.get_read_connection()
    conn.row_factory = sqlite3.Row
    try:
        return dict(read_actor_signals(conn, list(block_ids), cap=_OUTCOME_COUNT_CAP))
    except sqlite3.OperationalError:
        return {}


def list_outcomes(
    mgr: ConnectionManager,
    block_id: str = "",
    task_id: str = "",
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Return recorded outcomes with full provenance, newest first.

    Ordering is fully specified — ``recorded_at``, then ``outcome_id``,
    then ``block_id`` — so two identical stores list identically.
    """
    limit = max(1, min(int(limit), _MAX_OUTCOME_PAGE))
    clauses: list[str] = []
    params: list[Any] = []
    if block_id:
        clauses.append("block_id = ?")
        params.append(bounded_field("block_id", block_id))
    if task_id:
        clauses.append("task_id = ?")
        params.append(bounded_field("task_id", task_id))
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    conn = mgr.get_read_connection()
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            f"""SELECT outcome_id, block_id, outcome, query_id, task_id, actor_id,
                       session_id, tool_id, evidence, payload_hash, recorded_at
                FROM recall_outcome
                {where}
                ORDER BY recorded_at DESC, outcome_id ASC, block_id ASC
                LIMIT ?""",  # nosec B608 — `where` is built from fixed literals; all values are bind params
            [*params, limit],
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    return [dict(row) for row in rows]


def _abstention_section(mgr: ConnectionManager) -> dict[str, Any] | None:
    """The abstention scoring section, or ``None`` when no verdict was ever recorded.

    Absent rather than empty: a workspace that never asked for a verdict gets
    the exact health report it always got -- no key, no new table read beyond
    one COUNT that fails cheaply when the table does not exist.
    """
    try:
        from .abstention_store import stats_from_manager

        stats = stats_from_manager(mgr)
    except Exception as exc:  # pragma: no cover -- a sidecar read must not break the report
        _log.warning("abstention_stats_unavailable", error=str(exc))
        return None
    return stats if stats["predictions"] else None


def get_outcome_stats(mgr: ConnectionManager, top_n: int = 20) -> dict[str, Any]:
    """Utility health report — totals, corroborated blocks, implicated blocks."""
    top_n = max(1, min(int(top_n), _MAX_OUTCOME_PAGE))
    conn = mgr.get_read_connection()
    conn.row_factory = sqlite3.Row

    try:
        signals = list(read_actor_signals(conn).values())
        reports = conn.execute("SELECT COUNT(DISTINCT outcome_id) AS cnt FROM recall_outcome").fetchone()["cnt"]
    except (sqlite3.OperationalError, TypeError):
        return {
            "total_outcomes": 0,
            "unique_reports": 0,
            "unique_blocks": 0,
            "corroborated": [],
            "implicated": [],
            "message": "No outcome data available.",
        }

    corroborated = sorted(
        (s for s in signals if s.corroborated),
        key=lambda s: (-s.success, s.block_id),
    )[:top_n]
    implicated = sorted(
        (s for s in signals if s.factor < 1.0),
        key=lambda s: (s.factor, s.block_id),
    )[:top_n]

    report: dict[str, Any] = {
        "total_outcomes": sum(s.total for s in signals),
        "unique_reports": reports,
        "unique_blocks": len(signals),
        "min_evidence": MIN_OUTCOME_EVIDENCE,
        "corroborated": [s.as_dict() for s in corroborated],
        "implicated": [s.as_dict() for s in implicated],
    }
    abstention = _abstention_section(mgr)
    if abstention is not None:
        report["abstention"] = abstention
    return report
