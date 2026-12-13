"""Outcome signals that count distinct reporters for corroboration.

``recall_outcome`` keeps one row per report. Row counts still drive the
utility factor (a failure pattern is a failure pattern), but
**corroboration** is a claim of *independent* confirmation, so it is
counted over distinct VERIFIED actors: three reports by one actor are one
confirmation, not three. A report's actor is verified only when the
transport bound that principal (``actor_verified``, written by the store
from :func:`~mind_mem.approval_identity.is_verified_actor`). Every other
report, whatever ``actor_id`` it declares, folds into the one
:data:`ANONYMOUS_ACTOR` identity; the declared value stays in the row for
audit only. Identities compare as approvals do (strip, casefold, blank).

Reads take the caller's connection; no clock. Split out of
:mod:`mind_mem.outcome_store` to keep that module inside its size budget.

Copyright (c) STARGA, Inc.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .approval_identity import identity_of
from .calibration import _init_calibration_schema
from .outcome_attribution import OutcomeSignal, is_corroborated

__all__ = ["ANONYMOUS_ACTOR", "ActorOutcomeSignal", "counted_actor", "init_outcome_schema", "read_actor_signals"]

#: The identity every unverified or blank report shares.
ANONYMOUS_ACTOR = "anonymous"
#: ``recall_outcome`` column: 1 when the transport verified ``actor_id``.
VERIFIED_COLUMN = "actor_verified"


def _has_verified_column(conn: sqlite3.Connection) -> bool:
    return any(row[1] == VERIFIED_COLUMN for row in conn.execute("PRAGMA table_info(recall_outcome)"))


def init_outcome_schema(conn: sqlite3.Connection) -> None:
    """The calibration schema, plus :data:`VERIFIED_COLUMN` on an older ``recall_outcome`` (its rows stay unverified)."""
    _init_calibration_schema(conn)
    if not _has_verified_column(conn):
        conn.execute(f"ALTER TABLE recall_outcome ADD COLUMN {VERIFIED_COLUMN} INTEGER NOT NULL DEFAULT 0")
        conn.commit()


def counted_actor(actor_id: Any, verified: bool) -> str:
    """The identity a report counts as: its normalised actor when verified, else :data:`ANONYMOUS_ACTOR`."""
    return (identity_of(actor_id) if verified else "") or ANONYMOUS_ACTOR


@dataclass(frozen=True)
class ActorOutcomeSignal(OutcomeSignal):
    """An :class:`OutcomeSignal` that also knows how many distinct actors reported.

    ``success`` / ``failure`` / ``neutral`` stay row counts (they feed the
    utility factor). ``corroborated`` compares distinct success actors with
    distinct failure actors, so one actor is one vote on either side.
    """

    success_actors: int = 0
    failure_actors: int = 0

    @property
    def corroborated(self) -> bool:
        """True when enough DISTINCT actors report success — see :func:`is_corroborated`."""
        return is_corroborated(self.success_actors, self.failure_actors)

    def as_dict(self) -> dict[str, Any]:
        return {**super().as_dict(), "success_actors": self.success_actors, "failure_actors": self.failure_actors}


def read_actor_signals(
    conn: sqlite3.Connection,
    block_ids: Optional[Sequence[str]] = None,
    *,
    cap: Optional[int] = None,
) -> dict[str, ActorOutcomeSignal]:
    """Per-block signals with row counts and distinct-actor counts.

    *block_ids* ``None`` reads every block. *cap* clamps every count (rows
    and actors) when given. Raises :class:`sqlite3.OperationalError` when
    the table is absent; callers keep their own degradation path.
    """
    params: list[Any] = []
    where = ""
    if block_ids is not None:
        where = f"WHERE block_id IN ({','.join('?' for _ in block_ids)})"
        params.extend(block_ids)
    has_column = _has_verified_column(conn)  # a table without it holds no verified row
    verified, group = (VERIFIED_COLUMN, f", {VERIFIED_COLUMN}") if has_column else ("0", "")
    rows = conn.execute(
        f"""SELECT block_id, outcome, actor_id, {verified}, COUNT(*) FROM recall_outcome {where}
            GROUP BY block_id, outcome, actor_id{group}""",  # nosec B608 — `where` is `?` placeholders; the rest are constants
        params,
    ).fetchall()

    def clamp(value: int) -> int:
        return value if cap is None else min(value, cap)

    tally: dict[str, dict[str, tuple[int, frozenset[str]]]] = {}
    for block_id, outcome, actor_id, is_verified, count in rows:
        total, actors = tally.setdefault(block_id, {}).get(outcome, (0, frozenset()))
        tally[block_id][outcome] = (total + int(count), actors | {counted_actor(actor_id, bool(is_verified))})
    rows_by_block = {
        block_id: {outcome: (clamp(total), clamp(len(actors))) for outcome, (total, actors) in bucket.items()}
        for block_id, bucket in tally.items()
    }
    return {
        block_id: ActorOutcomeSignal(
            block_id=block_id,
            success=bucket.get("success", (0, 0))[0],
            failure=bucket.get("failure", (0, 0))[0],
            neutral=bucket.get("neutral", (0, 0))[0],
            success_actors=bucket.get("success", (0, 0))[1],
            failure_actors=bucket.get("failure", (0, 0))[1],
        )
        for block_id, bucket in rows_by_block.items()
    }
