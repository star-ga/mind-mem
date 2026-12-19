# Copyright 2026 STARGA, Inc.
"""Open a SQLite connection and set its pragmas, closing it when a pragma fails.

``sqlite3.connect`` opens a file that is not a database without error; the
first statement then raises ``sqlite3.DatabaseError``. A caller that sets its
pragmas after the connect and lets that error escape leaves the connection
open until the garbage collector runs. This closes it before the error goes on.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from typing import Any


def connect_with_pragmas(path: str, pragmas: Iterable[str], **kwargs: Any) -> sqlite3.Connection:
    """``sqlite3.connect(path, **kwargs)`` with each ``PRAGMA`` of *pragmas* run; closed on any failure."""
    conn: sqlite3.Connection = sqlite3.connect(path, **kwargs)
    try:
        for pragma in pragmas:
            conn.execute(f"PRAGMA {pragma}")
    except BaseException:
        conn.close()
        raise
    return conn


__all__ = ["connect_with_pragmas"]
