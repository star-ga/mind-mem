# Copyright 2026 STARGA, Inc.
"""Each outcome report goes into the provider reliability profile one time, also when a process ends in between.

The report is a row of the outcome database and the profile is a file, so no transaction holds both. The transaction that
inserts a new report also opens its fold (:func:`open_fold`): a row that says "not in the profile yet". :func:`fold`
writes the profile, then closes the row. A repeated report whose fold is still open does it then. The profile file names
the reports of open folds, in the write that counts them, so a stop between the two writes of a fold counts nothing twice.

A report that was stored while the profile was switched off, or by 5.0.7 or older, has no open fold and is not counted
later: nothing says whether it was. All of it runs only with the flag ``v4.llm_noise_profile``.
"""

from __future__ import annotations

import os
import sqlite3
from typing import TYPE_CHECKING

from .private_files import make_dirs

if TYPE_CHECKING:
    from .connection_manager import ConnectionManager

__all__ = ["fold", "open_fold", "wanted"]

_SCHEMA = "CREATE TABLE IF NOT EXISTS outcome_open_folds (outcome_id TEXT PRIMARY KEY)"


def wanted(verdict: str) -> bool:
    """Whether the profile counts a report of *verdict*: the flag is on, and the verdict says something of the provider."""
    from .llm_noise_profile import counts, profiling_enabled

    return counts(verdict) and profiling_enabled()


def open_fold(conn: sqlite3.Connection, outcome_id: str) -> None:
    """Before the first row of a report, in its transaction: open the fold of *outcome_id* unless the report is stored."""
    conn.execute(_SCHEMA)
    conn.execute(
        """INSERT OR IGNORE INTO outcome_open_folds (outcome_id)
           SELECT ? WHERE NOT EXISTS (SELECT 1 FROM recall_outcome WHERE outcome_id = ?)""",
        (outcome_id, outcome_id),
    )


def _open_folds(mgr: ConnectionManager) -> set[str]:
    with mgr.write_lock:
        return {str(row[0]) for row in mgr.get_write_connection().execute("SELECT outcome_id FROM outcome_open_folds")}


def fold(
    mgr: ConnectionManager,
    workspace: str,
    outcome_id: str,
    block_ids: list[str],
    verdict: str,
    *,
    tool_id: str,
    actor_id: str,
    recorded_at: str,
) -> None:
    """Count the report *outcome_id* in the profile file and close its fold; nothing when the fold is closed."""
    from .llm_noise_profile import profile_path, record_report
    from .mind_filelock import FileLock

    if outcome_id not in _open_folds(mgr):
        return
    path = profile_path(workspace)
    make_dirs(os.path.dirname(path))
    with FileLock(path):  # load, count and save are one step: two reports at one time lose none
        still_open = _open_folds(mgr)
        if outcome_id not in still_open:
            return
        done = record_report(
            workspace,
            block_ids,
            verdict,
            tool_id=tool_id,
            actor_id=actor_id,
            recorded_at=recorded_at,
            outcome_id=outcome_id,
            unfolded=still_open,
        )
        if done["observations"]:  # 0: the file could not be written, and the next report of it tries again
            with mgr.write_lock:
                conn = mgr.get_write_connection()
                conn.execute("DELETE FROM outcome_open_folds WHERE outcome_id = ?", (outcome_id,))
                conn.commit()
