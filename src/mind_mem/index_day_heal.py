# Copyright 2026 STARGA, Inc.
"""Give a day to the rows that an index of an earlier parser left undated.

A build reads only the files that changed, so such a row would stay undated until its file changes.
"""

from __future__ import annotations

import sqlite3

from .block_parser import canonical_day

__all__ = ["heal_undated_rows"]

#: ``PRAGMA user_version`` of an index whose days were read by the current parser.
_DAY_VERSION = 1


def heal_undated_rows(conn: sqlite3.Connection) -> None:
    """Read the ``Date`` of each undated row of *conn* again, once for one index."""
    if conn.execute("PRAGMA user_version").fetchone()[0] >= _DAY_VERSION:
        return
    conn.create_function("mm_day", 1, canonical_day, deterministic=True)
    for table in ("blocks", "ns_blocks"):
        day = "mm_day(json_extract(json_blob, '$.Date'))"  # a row with no JSON has no date to read
        conn.execute(f"UPDATE {table} SET date = {day} WHERE date = '' AND json_valid(json_blob)")  # nosec B608 - fixed names
    conn.execute(f"PRAGMA user_version = {_DAY_VERSION}")
