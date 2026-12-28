# Copyright 2026 STARGA, Inc.
"""Read the deletion journal of a workspace: each deleted block, the time of its delete and its text.

A Markdown or encrypted store appends to ``memory/deleted_blocks.jsonl`` before the block leaves its file. A PostgreSQL
store writes ``<schema>.deleted_blocks`` in the transaction of the delete. Reads only, and no schema step.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Final

__all__ = ["JOURNAL", "Deleted", "in_database", "parse_time", "read_journal"]

JOURNAL: Final = os.path.join("memory", "deleted_blocks.jsonl")
_CONNECT_SECONDS: Final = 5


@dataclass(frozen=True)
class Deleted:
    """One row of the journal."""

    block_id: str
    at: datetime
    content: str


def parse_time(value: Any) -> datetime | None:
    """*value* as a time in UTC; ``None`` when it is none."""
    try:
        time = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return time.replace(tzinfo=timezone.utc) if time.tzinfo is None else time.astimezone(timezone.utc)


def _databases(store: Any) -> list[Any]:
    """The PostgreSQL stores behind *store*: itself, the primary of a replicated one, each shard. Empty for local files."""
    if (primary := getattr(store, "_primary", None)) is not None:
        return _databases(primary)
    if isinstance(shards := getattr(store, "_stores", None), dict):
        return [database for shard in shards.values() for database in _databases(shard)]
    return [store] if hasattr(store, "_dsn") and hasattr(store, "_schema") else []


def in_database(store: Any) -> bool:
    """Whether the journal of *store* is a table, written in the transaction of the delete."""
    return bool(_databases(store))


def _rows_of(database: Any, since: datetime) -> list[Deleted]:
    import psycopg
    from psycopg import sql as pgsql

    query = pgsql.SQL("SELECT block_id, deleted_at, content FROM {} WHERE deleted_at >= %s").format(
        pgsql.Identifier(database._schema, "deleted_blocks")
    )
    with psycopg.connect(database._dsn, connect_timeout=_CONNECT_SECONDS, autocommit=True) as conn:
        try:
            found = conn.execute(query, (since,)).fetchall()
        except psycopg.errors.UndefinedTable:  # no store was made there yet, so nothing was deleted
            return []
    return [Deleted(str(bid), at, str(content or "")) for bid, stamp, content in found if (at := parse_time(stamp))]


def _lines_of(workspace: str) -> list[Deleted]:
    path = os.path.join(workspace, JOURNAL)
    if not os.path.isfile(path):
        return []
    out = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:  # a line that a full disk cut
                continue
            if isinstance(row, dict) and row.get("block_id") and (at := parse_time(row.get("deleted_at"))):
                out.append(Deleted(str(row["block_id"]), at, str(row.get("content") or "")))
    return out


def read_journal(workspace: str, store: Any, since: datetime | None = None) -> list[Deleted]:
    """The rows of the journal since *since*, the oldest first.

    Raises:
        Exception: the journal is there and can not be read (a database that does not answer, a file of another account).
    """
    first = since or datetime.min.replace(tzinfo=timezone.utc)
    databases = _databases(store)
    rows = [row for database in databases for row in _rows_of(database, first)] if databases else _lines_of(workspace)
    return sorted((row for row in rows if row.at >= first), key=lambda row: row.at)
