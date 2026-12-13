"""Outcome signals that count distinct reporters for corroboration.

``recall_outcome`` keeps one row per report. Row counts still drive the
utility factor (a failure pattern is a failure pattern), but
**corroboration** is a claim of *independent* confirmation, so it is
counted over distinct ``actor_id`` values: three reports by one actor are
one confirmation, not three. A blank ``actor_id`` folds into the one
:data:`ANONYMOUS_ACTOR` identity — the same rule the calibration
projection applies — so unattributed reports add at most one actor.

Pure SQL over the caller's connection; no clock, no write. Split out of
:mod:`mind_mem.outcome_store` to keep that module inside its size budget.

Copyright (c) STARGA, Inc.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .outcome_attribution import OutcomeSignal, is_corroborated

__all__ = ["ANONYMOUS_ACTOR", "ActorOutcomeSignal", "read_actor_signals"]

#: The identity every report with a blank ``actor_id`` shares.
ANONYMOUS_ACTOR = "anonymous"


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
    params: list[Any] = [ANONYMOUS_ACTOR]
    where = ""
    if block_ids is not None:
        where = f"WHERE block_id IN ({','.join('?' for _ in block_ids)})"
        params.extend(block_ids)
    rows = conn.execute(
        f"""SELECT block_id, outcome, COUNT(*) AS cnt,
                   COUNT(DISTINCT CASE WHEN actor_id IS NULL OR actor_id = '' THEN ? ELSE actor_id END) AS actors
            FROM recall_outcome {where}
            GROUP BY block_id, outcome""",  # nosec B608 — `where` is `?` placeholders only; every value is a bind param
        params,
    ).fetchall()

    def clamp(value: int) -> int:
        return value if cap is None else min(value, cap)

    rows_by_block: dict[str, dict[str, tuple[int, int]]] = {}
    for block_id, outcome, count, actors in rows:
        rows_by_block.setdefault(block_id, {})[outcome] = (clamp(int(count)), clamp(int(actors)))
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
