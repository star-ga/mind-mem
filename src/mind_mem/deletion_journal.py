# Copyright 2026 STARGA, Inc.
"""Read the deletion journal of a workspace: each deleted block, its text, and the admission of the delete that took it.

A Markdown or encrypted store appends to ``memory/deleted_blocks.jsonl`` before the block leaves its file, and to
``memory/deleted_blocks_left.jsonl`` after it did (:func:`note_left`). An entry with no such line can be of a delete that
ended in between. A PostgreSQL store writes ``<schema>.deleted_blocks`` in the transaction of the delete, so its row is proof.

``admission`` is the evidence id of the delete. Several nodes can use one PostgreSQL schema, and each has an evidence chain
of its own: the id says which node deleted the block. An entry of 5.0.7 or older has none. The readers run no schema step.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Final

from .mind_filelock import FileLock, LockTimeout
from .observability import get_logger
from .private_files import line_break, owner_only

__all__ = ["EVER", "JOURNAL", "LEFT", "Deleted", "in_database", "note_left", "parse_time", "read_journal"]

_log = get_logger("deletion_journal")

JOURNAL: Final = os.path.join("memory", "deleted_blocks.jsonl")
LEFT: Final = os.path.join("memory", "deleted_blocks_left.jsonl")
#: As *since*: every entry.
EVER: Final = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ADMISSION: Final = re.compile(r'"admission": "([^"]+)"')


@dataclass(frozen=True)
class Deleted:
    """One entry of the journal. *left* is true when the block is known to have left the store with this delete."""

    block_id: str
    at: datetime
    content: str
    admission: str = ""
    left: bool = False


def parse_time(value: Any) -> datetime | None:
    """*value* as a time in UTC; ``None`` when it is none."""
    try:
        time = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return time.replace(tzinfo=timezone.utc) if time.tzinfo is None else time.astimezone(timezone.utc)


def note_left(workspace: str, block_id: str, admission: str) -> None:
    """After the file without *block_id* is in its place. The delete stands, so an error here is a line of the log."""
    if not admission:
        return
    path = os.path.join(workspace, LEFT)
    try:
        with FileLock(path), open(path, "a", encoding="utf-8", opener=owner_only) as handle:
            handle.write(line_break(path) + json.dumps({"block_id": block_id, "admission": admission}) + "\n")
    except (OSError, LockTimeout) as exc:
        _log.warning("deletion_not_noted", error=type(exc).__name__)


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


def _rows_of(database: Any, admissions: list[str], since: datetime | None) -> list[Deleted]:
    import psycopg
    from psycopg import sql as pgsql

    table = pgsql.Identifier(database._schema, "deleted_blocks")
    query = pgsql.SQL(
        "SELECT block_id, deleted_at, CASE WHEN {all} OR admission_id = ANY(%s) THEN content ELSE '' END, admission_id"
        " FROM {table} WHERE admission_id = ANY(%s) OR deleted_at >= %s"
    ).format(table=table, all=pgsql.Literal(not admissions))
    first = since or datetime.max.replace(tzinfo=timezone.utc)
    old = pgsql.SQL("SELECT block_id, deleted_at, content, '' FROM {table} WHERE deleted_at >= %s").format(table=table)
    try:
        with database._get_pool().connection() as conn:
            found = conn.execute(query, (admissions, admissions, first)).fetchall()
    except psycopg.errors.UndefinedTable:
        return []
    except psycopg.errors.UndefinedColumn:  # the table of 5.0.7: its rows name no admission
        with database._get_pool().connection() as conn:
            found = conn.execute(old, (first,)).fetchall()
    return [Deleted(str(bid), at, str(text or ""), str(own or ""), True) for bid, stamp, text, own in found if (at := parse_time(stamp))]


def _json_lines(path: str) -> Iterator[tuple[str, str]]:
    """``(admission, line)`` of the file at *path*, with no parse of a line."""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:  # the key is behind the text, and a quote inside of a text is escaped
            found = _ADMISSION.search(line, max(0, len(line) - 200)) or _ADMISSION.search(line)
            yield (found.group(1) if found else ""), line


def _object(line: str) -> dict[str, Any]:
    try:
        row = json.loads(line)
    except ValueError:  # a line that a full disk cut
        return {}
    return row if isinstance(row, dict) else {}


def _lines_of(workspace: str, admissions: Collection[str], since: datetime | None) -> list[Deleted]:
    left = {(own, str(_object(line).get("block_id"))) for own, line in _json_lines(os.path.join(workspace, LEFT)) if own in admissions}
    out = []
    for own, line in _json_lines(os.path.join(workspace, JOURNAL)):
        if own not in admissions and since is None:
            continue
        row = _object(line)
        own = str(row.get("admission") or "")
        if row.get("block_id") and (at := parse_time(row.get("deleted_at"))) and (own in admissions or (since and at >= since)):
            bid = str(row["block_id"])
            out.append(Deleted(bid, at, str(row.get("content") or ""), own, (own, bid) in left))
    return out


def read_journal(workspace: str, store: Any, admissions: Collection[str] = (), since: datetime | None = None) -> list[Deleted]:
    """The entries of *admissions*, and with *since* also every other one from then on, the oldest first.

    Raises:
        Exception: the journal is there and can not be read (a database that does not answer, a file of another account).
    """
    if databases := _databases(store):
        rows = [row for database in databases for row in _rows_of(database, sorted(admissions), since)]
    else:
        rows = _lines_of(workspace, frozenset(admissions), since)
    return sorted(rows, key=lambda row: row.at)
