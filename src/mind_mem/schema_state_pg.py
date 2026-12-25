# Copyright 2026 STARGA, Inc.
"""What a PostgreSQL store already has, read without a table lock, and the one locked step that adds the rest.

Up to 5.0.5 each new store ran every ``CREATE ... IF NOT EXISTS`` and
``ALTER TABLE ... ADD COLUMN IF NOT EXISTS`` at its first statement.
PostgreSQL takes the ACCESS EXCLUSIVE lock of an ALTER before it looks at
``IF NOT EXISTS``. One open read transaction therefore made the ALTER wait,
and each later reader of the table waited behind it.

:func:`read_schema_state` asks the catalog and ``schema_migrations`` with
plain SELECTs. :func:`run_schema_step` runs only when something is missing:
one process at a time, in one transaction, with a short limit on each lock.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

#: How long the step waits for one table lock. A reader that arrives in this time waits as long.
LOCK_WAIT_MS = 2_000
#: How often the step is tried, with a pause between two tries in which the waiting readers go on.
STEP_TRIES = 5
TRY_PAUSE_S = 0.5
#: How long a process waits while another process runs the step. This wait stops no reader. Below the
#: statement limit of a pooled connection (30 s), which would end the wait without saying why.
TURN_WAIT_MS = 20_000

_CATALOG = (
    "SELECT ''::text FROM pg_namespace WHERE nspname = %s"
    " UNION ALL SELECT c.relname::text FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace"
    " WHERE n.nspname = %s AND c.relkind IN ('r', 'p', 'i', 'I')"
    " UNION ALL SELECT c.relname || '.' || a.attname FROM pg_attribute a"
    " JOIN pg_class c ON c.oid = a.attrelid JOIN pg_namespace n ON n.oid = c.relnamespace"
    " WHERE n.nspname = %s AND c.relkind IN ('r', 'p') AND a.attnum > 0 AND NOT a.attisdropped"
)


class SchemaBusyError(RuntimeError):
    """The schema step did not get its locks in time. It changed nothing."""


def migration_key(version: int) -> str:
    """The name of a recorded migration in a schema state."""
    return f"#{version}"


def _text(name: str | bytes) -> str:
    """A catalog name; a database with the SQL_ASCII encoding gives bytes."""
    return name.decode("utf-8", "surrogateescape") if isinstance(name, bytes) else str(name)


def read_schema_state(conn: Any, schema: str) -> frozenset[str]:
    """What *schema* has: ``""`` (the schema), ``table`` or ``index``, ``table.column``, and ``#version`` of each recorded migration."""
    from psycopg import sql as pgsql

    have = {_text(row[0]) for row in conn.execute(_CATALOG, (schema, schema, schema)).fetchall()}
    if "schema_migrations" in have:
        versions = conn.execute(pgsql.SQL("SELECT version FROM {s}.schema_migrations").format(s=pgsql.Identifier(schema)))
        have |= {migration_key(int(row[0])) for row in versions.fetchall()}
    return frozenset(have)


def is_lock_failure(exc: BaseException) -> bool:
    """True when *exc* says that a lock was not free: try again, do not degrade."""
    from psycopg import errors

    return isinstance(exc, (errors.LockNotAvailable, errors.DeadlockDetected))


def _limit_lock_wait(conn: Any, milliseconds: int) -> None:
    conn.execute("SELECT set_config('lock_timeout', %s, true)", (f"{milliseconds}ms",))  # true: this transaction only


def run_schema_step(conn: Any, schema: str, is_current: Callable[[frozenset[str]], bool], apply: Callable[[frozenset[str]], None]) -> bool:
    """Run *apply* on what *schema* has, all or nothing. False: another process brought the schema up first.

    *conn* is in autocommit mode. The state is read again after the turn is
    taken, so of many processes that start together one runs the step.
    """
    for attempt in range(1, STEP_TRIES + 1):
        has_turn = False
        try:
            with conn.transaction():
                _limit_lock_wait(conn, TURN_WAIT_MS)
                conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"mind_mem:schema_step:{schema}",))
                has_turn = True
                have = read_schema_state(conn, schema)
                if is_current(have):
                    return False
                _limit_lock_wait(conn, LOCK_WAIT_MS)
                apply(have)
            return True
        except Exception as exc:
            if not is_lock_failure(exc):
                raise
            if not has_turn:
                raise SchemaBusyError(
                    f"the schema step of {schema!r} did not get its turn in {TURN_WAIT_MS / 1000:g} s:"
                    " another process runs it. Nothing was changed here. Start again when that process has ended."
                ) from exc
            if attempt == STEP_TRIES:
                raise SchemaBusyError(
                    f"the schema step of {schema!r} did not get a table lock in {STEP_TRIES} tries of {LOCK_WAIT_MS / 1000:g} s."
                    " Nothing was changed. Another session keeps a transaction open on a table that must change:"
                    " find it in pg_stat_activity (state 'idle in transaction'), end it, and start again."
                ) from exc
        time.sleep(TRY_PAUSE_S * attempt)
    raise AssertionError("unreachable: the last try returns or raises")
