"""PostgresBlockStore — PostgreSQL-backed BlockStore for mind-mem v3.2.0.

Full implementation of the BlockStore protocol against PostgreSQL 14+.
Opt-in via ``block_store.backend = "postgres"`` in mind-mem.json.

Dependencies (optional extras):
    pip install "mind-mem[postgres]"
    # or: pip install "psycopg[binary]>=3.2,<4.0" "pgvector>=0.3,<1.0"

Psycopg is imported lazily inside each method so the module can be
imported cleanly without the optional dependencies installed.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import re
import threading
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    pass  # No runtime-only type imports needed; psycopg is a dynamic dependency.

from .admissibility import is_admissible_status
from .admission import require_admission, require_delete_admission, require_restore_admission
from .block_create import undo_landing_on_error
from .block_parser import DAY_SQL_PATTERN
from .block_provenance import extract_provenance
from .block_store import BlockStoreError, PostgresCreateMixin, resolve_snapshot_target  # noqa: F401  (BlockStoreError re-exported)
from .deleted_journal_pg import JOURNAL_INSERT, MIGRATION_JOURNAL_KEY, deleted_blocks_ddl, migrate_deleted_journal
from .operator_text import redact_pool_log
from .recall_conditions import ACTIVE_ONLY_STATUSES, VECTOR_CANDIDATE_CAP, RecallConditions
from .rollback_rows import before_row_delete, restore_rows_in_tx, snapshot_manifest, write_row
from .schema_state_pg import is_lock_failure, migration_key, read_schema_state, run_schema_step
from .schema_step import schema_step_is_off
from .undo_journal_pg import DDL_STEPS as UNDO_DDL_STEPS
from .undo_journal_pg import ensure as ensure_undo_journal
from .write_version import note_clock

_log = logging.getLogger("mind_mem.block_store_postgres")

__all__ = ["PostgresBlockStore", "BlockStoreError"]

# ─── Process-wide connection-pool registry (thread-leak fix) ─────────────────
#
# ``storage.get_block_store()`` is a factory: every recall() / hybrid_search()
# / _check_workspace() call on a Postgres-backed workspace constructs a
# *fresh* PostgresBlockStore (by design — construction itself is free, see
# __init__ below). ``_get_pool()`` used to open a brand-new
# ``psycopg_pool.ConnectionPool(..., open=True)`` on that fresh instance's
# first real query. Opening a pool spawns a scheduler thread plus
# ``num_workers`` (default 3) worker threads that run until ``.close()`` is
# called — and nothing on the per-MCP-tool-call path ever called it, since
# the ephemeral PostgresBlockStore went out of scope as soon as the tool
# call returned. The 4 background threads per call were only reclaimed
# incidentally whenever Python's garbage collector happened to collect the
# discarded pool, which is not guaranteed to keep pace under sustained
# traffic. Production symptom: 76,479 accumulated threads / ~32GB RSS over
# 2.6 days on a long-running `mcp_server.py` process (~1 leaked thread set
# per tool call), exhausting the box's fork/thread capacity.
#
# Fix: key pools by (dsn, schema) in a process-wide registry so every
# PostgresBlockStore pointed at the same database shares one long-lived
# pool, regardless of how many wrapper instances the factory constructs.
_pool_registry: dict[tuple[str, str], Any] = {}
_pool_registry_lock = threading.Lock()
_pool_registry_shutdown = False


def _reset_pooled_connection(conn: Any) -> None:
    """Restore the intended connection state before it re-enters the pool.

    Second layer under the scoped restoration in ``_ensure_schema``. Measured
    against the installed psycopg_pool 3.3.1 rather than assumed: the pool
    invokes this on EVERY check-in, including the exceptional exits, and it
    has already rolled the connection back to IDLE first -- a connection left
    INTRANS or INERROR arrives here IDLE and usable. So this callback never
    has to unwind an active or failed transaction; it only has to put the
    session mode back.

    Without it, one ``conn.autocommit = True`` anywhere leaks into every later
    checkout of that pooled connection, and bare statements outside an explicit
    ``conn.transaction()`` would self-commit.

    **This function must NOT swallow a restoration failure.** Read from the
    installed psycopg_pool 3.3.1 ``_reset_connection`` rather than assumed:

        try:
            self._reset(conn)
            if conn.pgconn.transaction_status != IDLE: raise ProgrammingError(...)
        except CLIENT_EXCEPTIONS as ex:          # CLIENT_EXCEPTIONS is Exception
            logger.warning("error resetting connection: %s", ex)
            self._close_connection(conn)

    So raising is the ONLY way to reach the pool's discard path. The pool's own
    post-check inspects transaction_status, which cannot see a wrong autocommit
    -- a connection whose restoration failed is still IDLE and would be handed
    straight back out. An earlier version caught everything and logged at debug,
    which meant a failed restoration returned a poisoned connection to the pool
    and reported success. Let the exception propagate.
    """
    conn.autocommit = False
    if conn.autocommit:
        # The setter reported success but the state did not take. Raise so the
        # pool discards rather than recycling a connection we cannot vouch for.
        raise RuntimeError("pooled connection refused autocommit restoration; discarding rather than returning it to the pool")


def _shutdown_pool_registry() -> None:
    """Close every shared pool before late interpreter finalization.

    The registry deliberately keeps pools alive for the process lifetime so
    repeated MCP calls reuse their worker threads.  At process exit, however,
    leaving those workers to ``ConnectionPool.__del__`` is too late: Python
    3.14 refuses to join daemon threads during finalization.  Detach all pools
    atomically, then close them without holding the registry lock so a close
    callback cannot deadlock by re-entering registry code.

    Setting the shutdown flag in the same critical section prevents an
    in-flight or re-entrant factory call from publishing a new pool after the
    final snapshot.  Duplicate pool references are closed once, and repeated
    or concurrent shutdown calls are harmless.
    """
    global _pool_registry_shutdown
    with _pool_registry_lock:
        _pool_registry_shutdown = True
        pools = {id(pool): pool for pool in _pool_registry.values()}
        _pool_registry.clear()

    for pool in pools.values():
        try:
            pool.close()
        except Exception as exc:
            _log.debug("pg_pool_shutdown_failed: %s", exc)


atexit.register(_shutdown_pool_registry)

# ─── Fast-fail connection bounds (#140) ───────────────────────────────────────
# A down / unreachable Postgres must fail *fast and loud*, never stall the
# caller (the MCP recall tool was observed hanging ~30s — psycopg_pool's
# default checkout ``timeout`` — because libpq's default ``connect_timeout=0``
# means "wait forever" and the pool then waits its full 30s for a connection
# that can never be established). Both bounds are overridable via env for
# operators on genuinely slow links.
_DEFAULT_PG_CONNECT_TIMEOUT = 5.0  # libpq per-connection connect() bound (s)
_DEFAULT_PG_POOL_TIMEOUT = 10.0  # pool checkout wait bound (s); < psycopg_pool's 30s
_DEFAULT_PG_STATEMENT_TIMEOUT_MS = 30000.0  # server-side per-statement abort (ms); 0 disables


def _env_float(name: str, default: float) -> float:
    """Read a positive float from env *name*, falling back to *default*.

    Non-numeric / non-positive values are ignored (return *default*) so a
    typo in the environment cannot re-introduce an unbounded wait.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    return val if val > 0 else default


def _pool_connect_kwargs(dsn: str) -> dict[str, Any]:
    """psycopg connect kwargs for pooled connections, with two bounds so a
    slow/unreachable Postgres cannot hang a caller indefinitely:

      * ``connect_timeout`` — libpq per-connection connect() bound (#140).
      * ``options='-c statement_timeout=<ms>'`` — server-side cap on any
        single statement so a stuck query is aborted rather than waited on
        forever (audit finding 9).

    Operator intent in the DSN wins: an existing ``connect_timeout`` /
    ``options`` in the DSN is left untouched (the ``?options=-csearch_path=``
    schema form is therefore never clobbered — and supplying your own
    ``options`` is the escape hatch to run without a statement_timeout). libpq
    treats ``connect_timeout`` as an integer number of seconds and any value
    below 2 as 2, so the bound is floored to an int ≥ 1. The statement bound
    is overridable via ``MIND_MEM_PG_STATEMENT_TIMEOUT_MS`` (a non-positive /
    non-numeric value is ignored → the safe default, per ``_env_float``, so a
    typo can never re-introduce an unbounded wait), and the connect bound via
    ``MIND_MEM_PG_CONNECT_TIMEOUT``.
    """
    kwargs: dict[str, Any] = {}
    if "connect_timeout" not in dsn:
        kwargs["connect_timeout"] = int(max(1.0, _env_float("MIND_MEM_PG_CONNECT_TIMEOUT", _DEFAULT_PG_CONNECT_TIMEOUT)))
    if "options" not in dsn:
        stmt_ms = int(max(0.0, _env_float("MIND_MEM_PG_STATEMENT_TIMEOUT_MS", _DEFAULT_PG_STATEMENT_TIMEOUT_MS)))
        if stmt_ms > 0:
            kwargs["options"] = f"-c statement_timeout={stmt_ms}"
    return kwargs


def _pool_checkout_timeout() -> float:
    """Bounded wait (seconds) for a pooled connection checkout (#140).

    psycopg_pool defaults to 30s, which is the observed MCP recall stall when
    the backend is unreachable. Overridable via ``MIND_MEM_PG_POOL_TIMEOUT``.
    """
    return _env_float("MIND_MEM_PG_POOL_TIMEOUT", _DEFAULT_PG_POOL_TIMEOUT)


# Schema names must be safe Postgres identifiers (no injection surface).
_SAFE_SCHEMA_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")

# Postgres identifier allowlist: letters, digits, underscore, dollar sign.
# Max 63 bytes (Postgres internal limit). No quoting is applied — the schema
# name is embedded directly into DDL/DML f-strings, so we must reject any
# value that could escape the identifier context.
_SAFE_PG_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]{0,62}$")


def _validate_schema_name(name: str) -> str:
    """Raise ValueError if *name* is not a safe Postgres schema identifier."""
    if not _SAFE_PG_IDENTIFIER_RE.match(name):
        raise ValueError(f"Unsafe Postgres schema name {name!r}. Schema must match [A-Za-z_][A-Za-z0-9_$]{{{{0,62}}}}.")
    return name


# ─── Sentinel: lazy import guard ──────────────────────────────────────────────

_psycopg: Any = None
_psycopg_pool: Any = None
_import_lock = threading.Lock()


def _require_psycopg() -> tuple[Any, Any]:
    """Return (psycopg, psycopg_pool), importing once and caching."""
    global _psycopg, _psycopg_pool
    # BOTH globals gate the cache, and NEITHER is assigned until BOTH
    # imports succeed. Assigning _psycopg as soon as it imported meant a
    # missing psycopg_pool left the module half-initialised: the first call
    # raised the right ImportError, and every call after it short-circuited
    # on the already-set _psycopg and returned (psycopg, None) WITHOUT
    # raising. The caller then ran ConnectionPool(...) on None and got
    # "TypeError: 'NoneType' object is not callable" -- which mind-mem-recall
    # swallowed as "backend error, falling back to scan", so recall silently
    # degraded to a linear scan and answered with unrelated blocks instead of
    # naming the missing dependency. A guard that fires once and never again
    # is worse than no guard.
    if _psycopg is not None and _psycopg_pool is not None:
        return _psycopg, _psycopg_pool
    with _import_lock:
        if _psycopg is not None and _psycopg_pool is not None:
            return _psycopg, _psycopg_pool
        try:
            import psycopg as _ps
        except ModuleNotFoundError as exc:
            raise ImportError('The PostgreSQL backend requires psycopg. Install it with: pip install "mind-mem[postgres]"') from exc
        try:
            from psycopg_pool import ConnectionPool as _CP
        except ModuleNotFoundError as exc:
            raise ImportError('The PostgreSQL backend requires psycopg_pool. Install it with: pip install "mind-mem[postgres]"') from exc
        # Publish only once both halves are in hand.
        _psycopg, _psycopg_pool = _ps, _CP
    return _psycopg, _psycopg_pool


# ─── DDL ──────────────────────────────────────────────────────────────────────


DEFAULT_EMBEDDING_DIM = 1024  # mxbai-embed-large native dim; matches workspace default.


def _ddl(schema: str) -> Any:
    """Return the whole base DDL of :func:`_ddl_steps` as one batch."""
    from psycopg import sql as pgsql

    return pgsql.SQL(";\n").join(statement for _, statement in _ddl_steps(schema))


def _ddl_steps(schema: str) -> list[tuple[str, Any]]:
    """Return ``(what it creates, psycopg Composable)`` of each base DDL statement, the schema safely quoted.

    What a statement creates is named as in :func:`~mind_mem.schema_state_pg.read_schema_state`,
    so the schema step runs only the statements whose object is missing.

    All schema references use ``psycopg.sql.Identifier`` so the schema name
    can never act as an SQL injection vector.  ``_validate_schema_name`` is
    also enforced at ``__init__`` time for defence-in-depth.

    Note: this DDL only creates the base schema. The pgvector embedding
    column + IVFFlat index are added by ``_ddl_pgvector()`` after a
    server-side capability check, so deployments without pgvector still
    get a working BM25-only schema.
    """
    from psycopg import sql as pgsql

    s = pgsql.Identifier(schema)
    return [
        ("", pgsql.SQL("CREATE SCHEMA IF NOT EXISTS {s}").format(s=s)),
        (
            "blocks",
            pgsql.SQL(
                "CREATE TABLE IF NOT EXISTS {s}.blocks ("
                "    id           TEXT PRIMARY KEY,"
                "    file_path    TEXT NOT NULL,"
                "    content      TEXT NOT NULL,"
                # '{{}}' escapes psycopg's positional {} placeholder so
                # the JSONB literal '{}' reaches the server unmangled.
                "    metadata     JSONB NOT NULL DEFAULT '{{}}',"
                "    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),"
                "    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),"
                "    active       BOOLEAN NOT NULL DEFAULT TRUE"
                ")"
            ).format(s=s),
        ),
        ("blocks_file_path", pgsql.SQL("CREATE INDEX IF NOT EXISTS blocks_file_path ON {s}.blocks(file_path)").format(s=s)),
        ("blocks_active", pgsql.SQL("CREATE INDEX IF NOT EXISTS blocks_active ON {s}.blocks(active) WHERE active").format(s=s)),
        # GIN index over the SAME tsvector expression that search() and
        # hybrid_search() use in their WHERE clauses — content + the
        # Statement field from JSONB metadata. Without character-for-
        # character match the planner falls back to a sequential scan
        # with per-row tsvector recomputation. v3.8.13 had a
        # ``to_tsvector('english', content)`` index that never matched.
        (
            "blocks_fts",
            pgsql.SQL(
                "CREATE INDEX IF NOT EXISTS blocks_fts ON {s}.blocks USING GIN ("
                "to_tsvector('english', content || ' ' || COALESCE(metadata->>'Statement', ''))"
                ")"
            ).format(s=s),
        ),
        # updated_at DESC: supports time-range queries without a seq-scan.
        ("blocks_updated_at", pgsql.SQL("CREATE INDEX IF NOT EXISTS blocks_updated_at ON {s}.blocks(updated_at DESC)").format(s=s)),
        # Covering partial index: makes list_blocks() an index-only scan.
        (
            "blocks_active_file_path",
            pgsql.SQL("CREATE INDEX IF NOT EXISTS blocks_active_file_path ON {s}.blocks(file_path) WHERE active").format(s=s),
        ),
        (
            "snapshots",
            pgsql.SQL(
                "CREATE TABLE IF NOT EXISTS {s}.snapshots ("
                "    snap_id    TEXT PRIMARY KEY,"
                "    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),"
                "    manifest   JSONB NOT NULL"
                ")"
            ).format(s=s),
        ),
        (
            "snapshot_blocks",
            pgsql.SQL(
                "CREATE TABLE IF NOT EXISTS {s}.snapshot_blocks ("
                "    snap_id   TEXT REFERENCES {s}.snapshots(snap_id) ON DELETE CASCADE,"
                "    block_id  TEXT NOT NULL,"
                "    content   TEXT NOT NULL,"
                "    metadata  JSONB NOT NULL,"
                # file_path is stored as a dedicated column: _source_file is an
                # underscore-internal key stripped from snapshot metadata, so
                # restore() cannot recover the path from metadata. Without this
                # column every restored block gets file_path='' (silent routing-
                # metadata corruption on the first restore).
                "    file_path TEXT NOT NULL DEFAULT '',"
                "    PRIMARY KEY (snap_id, block_id)"
                ")"
            ).format(s=s),
        ),
        # Back-fill the column on schemas created before it existed.
        (
            "snapshot_blocks.file_path",
            pgsql.SQL("ALTER TABLE {s}.snapshot_blocks ADD COLUMN IF NOT EXISTS file_path TEXT NOT NULL DEFAULT ''").format(s=s),
        ),
        # expires_at: prevents indefinite lock hold when the holder is killed.
        (
            "workspace_lock",
            pgsql.SQL(
                "CREATE TABLE IF NOT EXISTS {s}.workspace_lock ("
                "    lock_id     TEXT PRIMARY KEY,"
                "    holder      TEXT NOT NULL,"
                "    acquired_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),"
                "    expires_at  TIMESTAMPTZ NOT NULL"
                "                    DEFAULT NOW() + INTERVAL '5 minutes'"
                ")"
            ).format(s=s),
        ),
        (
            "workspace_lock_expires_at",
            pgsql.SQL("CREATE INDEX IF NOT EXISTS workspace_lock_expires_at ON {s}.workspace_lock(expires_at)").format(s=s),
        ),
        # Schema versioning table: enables safe future ALTER TABLE migrations.
        (
            "schema_migrations",
            pgsql.SQL(
                "CREATE TABLE IF NOT EXISTS {s}.schema_migrations ("
                "    version     INTEGER PRIMARY KEY,"
                "    applied_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),"
                "    description TEXT NOT NULL"
                ")"
            ).format(s=s),
        ),
        # Deletion journal: delete_block() records removed rows here for
        # audit/recovery. It MUST exist — when absent, the best-effort
        # INSERT in delete_block() aborts the surrounding transaction and
        # silently rolls back the DELETE (psycopg3 aborts a transaction on
        # any failed statement). delete_block() also guards the INSERT with
        # a SAVEPOINT for defence-in-depth on legacy schemas.
        ("deleted_blocks", deleted_blocks_ddl(s)),  # keyed by (block_id, deleted_at): every deletion of an id is kept
    ]


def _sql(schema: str, template: str, **parts: Any) -> Any:
    """Return a psycopg Composable for *template* with ``{s}`` replaced by the
    safely-quoted schema identifier.

    Row values must still be passed as ``%s`` bind parameters — this helper
    only secures the schema name, not row data.

    *parts* substitutes further named ``{placeholders}`` with Composables
    the caller built (never raw text): the only user is the ``active``
    derivation from :func:`_active_from_status_sql`, which has to appear
    in a SELECT list and a WHERE clause where a bind parameter cannot go.
    """
    from psycopg import sql as pgsql

    return pgsql.SQL(template).format(s=pgsql.Identifier(schema), **parts)


_TS_TERM_RE = re.compile(r"[A-Za-z0-9]+")


def _tsquery_or_terms(query: str, *, max_terms: int = 32) -> str | None:
    """Build an OR-of-terms ``to_tsquery`` string from free text.

    ``plainto_tsquery`` ANDs every term, so a multi-term natural-language
    query ("mind-nerve gemv beat pytorch byte-identical") matches only the
    blocks that contain ALL terms — usually none — which silently collapses
    the BM25 arm and drops RRF fusion to the ``1/(k+rank)`` single-arm noise
    floor. Mirror the sqlite FTS path (which ORs its tokens) by OR-joining
    the query's alphanumeric terms for ``to_tsquery``. Each term is matched
    by ``[A-Za-z0-9]+`` and is therefore purely alphanumeric, so the joined
    string carries no tsquery operators and is injection-safe.

    Returns ``None`` when the query has no usable terms (the caller then
    skips the BM25 arm entirely instead of issuing an empty tsquery).
    """
    seen: dict[str, None] = {}
    for tok in _TS_TERM_RE.findall(query.lower()):
        if tok not in seen:
            seen[tok] = None
        if len(seen) >= max_terms:
            break
    if not seen:
        return None
    return " | ".join(seen)


def _detect_vector_schema(conn: Any) -> str | None:
    """Return the schema name in which the ``vector`` extension is installed.

    pgvector installs its ``vector`` type, operator classes and operators
    into a single namespace (whatever schema was current at
    ``CREATE EXTENSION`` time — almost always ``public``). When the DSN
    pins ``search_path`` to an isolated workspace schema (the recommended
    multi-tenant isolation pattern), that namespace drops off the path and
    the *unqualified* ``vector`` type/operator-class can no longer resolve,
    even though the extension exists.

    Resolving the namespace serves two purposes:
      * schema-qualify the DDL (``<ns>.vector`` / ``<ns>.vector_cosine_ops``)
        so the embedding column and HNSW index can be created regardless of
        ``search_path`` (see :func:`_ddl_pgvector`); and
      * append the namespace to each pooled connection's ``search_path``
        (see :func:`_configure_vector_search_path`) so the runtime ``vector``
        type, the ``<=>`` cosine operator and the ``::vector`` casts in
        :meth:`PostgresBlockStore.hybrid_search` / ``write_block`` /
        ``backfill_embedding`` all resolve. Qualifying the operator would
        require verbose ``OPERATOR(<ns>.<=>)`` syntax everywhere and could
        defeat HNSW index matching, so appending the schema is preferred.

    Returns the namespace name (e.g. ``"public"``) or ``None`` when the
    extension is not present. Leaves the connection in a clean state.
    """
    try:
        cur = conn.execute("SELECT extnamespace::regnamespace::text FROM pg_extension WHERE extname = 'vector'")
        row = cur.fetchone()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            _log.debug("rollback during error cleanup failed", exc_info=True)
        return None
    if not row or not row[0]:
        return None
    return str(row[0])


def _configure_vector_search_path(conn: Any) -> None:
    """Pool ``configure`` callback: append the pgvector schema to ``search_path``.

    Runs once per newly-created pooled connection. When the ``vector``
    extension lives in a schema that is NOT already on the connection's
    ``search_path`` (the schema-isolation case where the DSN pins
    ``search_path`` to just the workspace schema and ``public`` drops off),
    the bare ``vector`` type, the ``<=>`` operator and ``vector_cosine_ops``
    operator class cannot resolve and every embedded read/write fails with
    ``UndefinedObject`` / ``UndefinedFunction``.

    This callback detects the extension's namespace and, if absent from the
    current path, re-issues ``SET search_path`` with that namespace appended
    *after* the existing entries — so the operator/type/opclass resolve
    while the workspace schema stays primary for unqualified object
    creation. It is a best-effort, fail-soft hook: any error is swallowed
    (the connection still works for BM25-only paths).

    psycopg_pool requires the ``configure`` callback to leave the connection
    in a clean (IDLE, not INTRANS) state, so the ``SET`` — which is
    transactional — is committed before returning. ``SET`` (without
    ``LOCAL``) persists for the rest of the session once committed.
    """
    from psycopg import sql as pgsql

    try:
        ns = _detect_vector_schema(conn)
        if not ns:
            conn.rollback()  # leave IDLE for the pool (the SELECT opened a txn).
            return
        current = conn.execute("SELECT current_setting('search_path', true)").fetchone()
        current_path = (current[0] if current and current[0] else "") or ""
        # Parse the existing path into individual schema names, stripping
        # the optional double-quotes Postgres uses for non-simple idents.
        existing_names = [p.strip().strip('"') for p in current_path.split(",") if p.strip()]
        if ns in existing_names:
            conn.rollback()  # already reachable; leave IDLE for the pool.
            return
        # Rebuild the path entirely from quoted Identifiers (never splice
        # the raw current_setting text into SQL) with the vector schema
        # appended last so the workspace schema stays primary.
        all_names = [*existing_names, ns]
        idents = pgsql.SQL(", ").join(pgsql.Identifier(n) for n in all_names)
        conn.execute(pgsql.SQL("SET search_path = {p}").format(p=idents))
        # Commit so the SET persists and the connection is returned to the
        # pool in IDLE state (configure must not leave it INTRANS).
        conn.commit()
    except Exception as exc:
        # Fail-soft: a missing/un-appendable vector schema must not break
        # connection setup. Embedded paths degrade to BM25-only.
        try:
            conn.rollback()
        except Exception:
            _log.debug("rollback during error cleanup failed", exc_info=True)
        _log.debug("pg_vector_search_path_configure_skipped: %s", exc)


def _try_create_extension_vector(conn: Any) -> str | None:
    """Ensure pgvector is usable and return the schema it lives in.

    Attempts ``CREATE EXTENSION IF NOT EXISTS vector`` (a no-op when the
    extension already exists), then *verifies the type is actually
    resolvable* by detecting its namespace and round-tripping a
    schema-qualified ``'[1]'::<ns>.vector`` cast. The roundtrip is the
    load-bearing check: ``CREATE EXTENSION`` succeeds idempotently when the
    extension already exists in some *other* schema, which would otherwise
    make us claim vector support that the current ``search_path`` cannot
    reach.

    Returns the extension's schema name on success, or ``None`` when the
    extension is unavailable / unusable. The failure path leaves the
    transaction in a clean state for the caller.
    """
    # CREATE EXTENSION is best-effort: it succeeds when we have privileges
    # and pgvector is available, and is a harmless no-op when the extension
    # already exists (possibly in another schema). We do NOT trust its
    # return value to mean "usable here" — the namespace probe + cast
    # roundtrip below is what actually decides has_vector.
    try:
        with conn.transaction():  # a savepoint inside the schema step: a refusal here does not end the step
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    except Exception as exc:
        if is_lock_failure(exc):
            raise
        # Insufficient privilege / not available. The extension may still
        # already exist (installed by an admin), so fall through to detect.
        _log.debug("pg_create_extension_vector_refused", exc_info=True)
    return _usable_vector_schema(conn)


def _usable_vector_schema(conn: Any) -> str | None:
    """The schema of an installed and usable pgvector, or ``None``. Reads only."""
    from psycopg import sql as pgsql

    ns = _detect_vector_schema(conn)
    if ns is None:
        return None

    # Verify the qualified type genuinely resolves under the current
    # search_path. This catches the case where the extension exists in a
    # namespace that is off the path AND the qualified name is somehow
    # still unreachable (defence-in-depth; normally a qualified reference
    # always resolves).
    try:
        with conn.transaction():
            conn.execute(pgsql.SQL("SELECT '[1]'::{t}").format(t=pgsql.Identifier(ns, "vector")))
    except Exception:
        _log.debug("pg_vector_type_not_usable", exc_info=True)
        return None
    return ns


#: What :func:`_ddl_pgvector` creates. Without both, a store has no vector arm.
_VECTOR_OBJECTS: Final = ("blocks.embedding", "blocks_embedding")


def _ddl_pgvector(
    schema: str,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    *,
    vector_schema: str = "public",
    have: frozenset[str] = frozenset(),
) -> Any:
    """Return DDL that adds the embedding column + HNSW cosine index.

    Run this only after :func:`_try_create_extension_vector` confirmed
    pgvector is available on the server (and supplied the namespace it
    lives in via *vector_schema*). The ALTER TABLE is idempotent
    (``ADD COLUMN IF NOT EXISTS``) so re-runs are safe, but it takes the
    ACCESS EXCLUSIVE lock also when the column exists: a statement whose
    object is in *have* is left out.

    The ``vector`` type and the ``vector_cosine_ops`` operator class are
    schema-qualified with *vector_schema* (e.g. ``public.vector``) so the
    DDL works even when the DSN's ``search_path`` excludes the extension's
    schema — the schema-isolation pattern where this used to silently
    disable embeddings (``has_vector=False``).

    Index choice: HNSW (pgvector >= 0.5.0). HNSW builds incrementally
    on insert so the index quality is independent of when we run the
    DDL relative to row population — fixing the IVFFlat-on-empty-table
    bug v3.8.13 had where centroids were built before any rows existed.
    HNSW is also more forgiving on small corpora than IVFFlat.
    Defaults ``m=16, ef_construction=64`` are pgvector's documented
    starting point.

    The integer dimension is rendered through ``pgsql.Literal`` so the
    SQL composition stays inside the Composable API; we never glue
    user-controlled values into raw SQL text. The vector schema name is
    validated and rendered as a quoted ``Identifier`` so it can never act
    as an injection vector.
    """
    from psycopg import sql as pgsql

    s = pgsql.Identifier(schema)
    dim_lit = pgsql.Literal(int(embedding_dim))
    vec_ns = _validate_schema_name(vector_schema)
    vector_type = pgsql.Identifier(vec_ns, "vector")
    cosine_ops = pgsql.Identifier(vec_ns, "vector_cosine_ops")
    column, index = _VECTOR_OBJECTS
    steps: list[tuple[str, Any]] = [
        (column, pgsql.SQL("ALTER TABLE {s}.blocks ADD COLUMN IF NOT EXISTS embedding {vt}({d})").format(s=s, vt=vector_type, d=dim_lit)),
        # HNSW with cosine. lists/m tuning replaces the brittle
        # IVFFlat lists=100 default that mis-bucketed any corpus
        # smaller than ~100k rows.
        (
            index,
            pgsql.SQL(
                "CREATE INDEX IF NOT EXISTS blocks_embedding ON {s}.blocks USING hnsw (embedding {ops}) WITH (m=16, ef_construction=64)"
            ).format(s=s, ops=cosine_ops),
        ),
    ]
    return pgsql.SQL(";\n").join(statement for name, statement in steps if name not in have)


# ─── The ``active`` column: one derivation, two languages ────────────────────
#
# ``blocks.active`` is a *cache* of a governance fact — "would admission
# serve this block?" — and the fact itself is
# :func:`mind_mem.admissibility.is_admissible_status`. Two places have to
# compute it: ``write_block`` (in Python, per row, at the door) and the
# one-time backfill for rows written before the column meant anything (in
# SQL, set-at-a-time, over ``metadata->'Status'``). Both are derived from
# the same allow-list below, so a status added to the vocabulary cannot
# be recognised by one and withheld by the other.
#
# The SQL form mirrors ``is_admissible_status`` case for case over the
# shapes a JSON status can take: absent, JSON null, empty array, and
# string (empty or in the allow-list) are admissible; a populated array,
# a number, an object and an unrecognised string are not. It differs in
# exactly one place: Python's ``str.strip()`` also strips Unicode
# whitespace, ``btrim`` here strips only the ASCII set. That divergence
# is fail-CLOSED (a Unicode-padded status is withheld by the column and
# admitted by Python), it can only affect rows written before this
# landed, and the enumeration path does not consult the column at all —
# it re-runs ``admit_corpus``. Every row written from here on gets its
# value from the Python predicate itself.

#: ASCII whitespace ``btrim`` strips, matching ``str.strip()``'s ASCII set.
_STATUS_TRIM_CHARS: Final = " \t\n\r\v\f"

#: A row's Status as ``block_parser.get_active`` compares it; the parameter is :data:`_STATUS_TRIM_CHARS`.
_STATUS_SQL: Final = "lower(btrim(COALESCE(metadata->>'Status', ''), %s))"

#: ``schema_migrations.version`` for the backfill that derives
#: ``blocks.active`` from the block's Status. The table has existed since
#: v3.2.0 for exactly this ("enables safe future ALTER TABLE migrations")
#: and had no rows; this is its first user.
_MIGRATION_ACTIVE_FROM_STATUS: Final = 1
_MIGRATION_ACTIVE_FROM_STATUS_DESC: Final = "derive blocks.active from the block's governance Status"

#: What a read of ``blocks`` needs. A store that has it is read as it stands; the next write brings its schema up.
_READABLE: Final = frozenset({"blocks", migration_key(_MIGRATION_ACTIVE_FROM_STATUS)})


def _current_objects(schema: str) -> frozenset[str]:
    """Everything the schema step creates or records, without the vector objects."""
    names = {name for name, _ in _ddl_steps(schema)} | {name for name, _ in UNDO_DDL_STEPS}
    return frozenset(names | {migration_key(_MIGRATION_ACTIVE_FROM_STATUS), migration_key(MIGRATION_JOURNAL_KEY)})


def _active_from_status_sql(*, table: str | None = None, column: str = "metadata") -> Any:
    """SQL boolean: would admission serve the block in this row?

    Composed from :data:`~mind_mem.admissibility.RECOGNISED_STATUSES`
    (which already has :data:`~mind_mem.admissibility.UNADMITTED`
    subtracted) rendered as quoted literals, so it cannot drift from the
    Python predicate — ``tests/test_postgres_active_admission.py`` fails
    the build if a recognised status is missing from the rendered SQL or
    a withheld one appears in it.

    Args:
        table:  Optional table alias to qualify the metadata column with
                (``restore`` reads ``sb.metadata``).
        column: The JSONB column holding the block's non-private fields.
    """
    from psycopg import sql as pgsql

    from .admissibility import RECOGNISED_STATUSES

    m = pgsql.Identifier(table, column) if table else pgsql.Identifier(column)
    # '' is the *unstated* spelling: a bare ``Status:`` line. It joins the
    # allow-list rather than getting an arm of its own so the two
    # admissible-string cases stay one comparison.
    literals = pgsql.SQL(", ").join(pgsql.Literal(v) for v in ["", *sorted(RECOGNISED_STATUSES)])
    return pgsql.SQL(
        "(({m} -> 'Status') IS NULL"
        " OR jsonb_typeof({m} -> 'Status') = 'null'"
        " OR (jsonb_typeof({m} -> 'Status') = 'array' AND jsonb_array_length({m} -> 'Status') = 0)"
        " OR (jsonb_typeof({m} -> 'Status') = 'string'"
        "     AND btrim(lower({m} ->> 'Status'), {ws}) IN ({statuses})))"
    ).format(m=m, ws=pgsql.Literal(_STATUS_TRIM_CHARS), statuses=literals)


# ─── Row → block dict ─────────────────────────────────────────────────────────


def _row_to_block(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a database row dict to the block dict shape expected by callers.

    The ``metadata`` column stores all non-primary fields as JSONB.
    The synthetic ``_id`` field is synthesised from the ``id`` column,
    and ``_source_file`` is populated from ``file_path``.
    """
    meta: dict[str, Any] = row.get("metadata") or {}
    block: dict[str, Any] = {
        "_id": row["id"],
        "_source_file": row.get("file_path", ""),
        **meta,
    }
    # Preserve database timestamps as ISO strings for callers that log them.
    if row.get("created_at"):
        block.setdefault("_created_at", str(row["created_at"]))
    if row.get("updated_at"):
        block.setdefault("_updated_at", str(row["updated_at"]))
    # Internal/column-derived field — underscore-prefixed like _id /
    # _source_file / _created_at so it is uniformly excluded from
    # reconstructed metadata. (Exposing it as a plain "active" key caused
    # it to leak into snapshot metadata, making diff() report unchanged
    # blocks as modified on a metadata::text mismatch.)
    if "active" in row:
        block.setdefault("_active", row["active"])
    return block


#: The most rows that one read of the vector index can be asked for (the server's bound of ``hnsw.ef_search``).
_INDEX_ROWS: Final = 1000
#: From this version of the extension on, an index read goes on until the limit is met.
_READS_ON: Final = "{0,8}"


def _nearest_sql(cur: Any, conditions: RecallConditions | None, asked: int) -> str:
    """The order of a vector query for *asked* rows, after its transaction was told how many the index has to give.

    By default the index hands on 40 rows, whatever the limit is. A query with
    conditions, or for more rows than an index read can give, compares every
    row: the index loses each match behind its own bound. The ``+ 0`` keeps the
    query away from that index.
    """
    if conditions is not None or asked > _INDEX_ROWS:
        return "(embedding <=> %s::vector) + 0"
    cur.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(max(asked, 40)),))
    cur.execute(  # rows that are not served do not use up the limit
        "SELECT set_config('hnsw.iterative_scan', 'strict_order', true) FROM pg_extension"
        " WHERE extname = 'vector' AND (string_to_array(split_part(extversion, '-', 1), '.')::int[])[1:2] >= %s::int[]",
        (_READS_ON,),
    )
    return "embedding <=> %s::vector"


def _embedding_to_pg(embedding: list[float]) -> str:
    """Render a Python float list as the pgvector text literal ``[a,b,...]``.

    pgvector accepts ``'[1,2,3]'::vector`` and parses without requiring
    the pgvector psycopg adapter to be installed — keeps the dependency
    surface to plain ``psycopg``.

    Rejects NaN/Inf at the boundary. Postgres + pgvector silently accept
    ``'[nan,inf]'::vector`` but every cosine distance involving such a
    row returns NaN, which silently poisons RRF ranking in
    :meth:`PostgresBlockStore.hybrid_search`. Catching here is cheaper
    than chasing NaN-tainted recall scores later.
    """
    import math

    for x in embedding:
        if not math.isfinite(float(x)):
            raise ValueError(f"non-finite value in embedding: {x!r}")
    return "[" + ",".join(format(float(x), ".7g") for x in embedding) + "]"


def _block_to_row(block: dict[str, Any]) -> tuple[str, str, str, str]:
    """Return (id, file_path, content, metadata_json) extracted from *block*.

    ``content`` is the plain-text representation of the block (``Statement``
    field when present, otherwise a JSON dump of non-private keys).
    ``metadata`` is the full block dict minus private ``_`` keys.
    """
    block_id: str = str(block.get("_id", ""))
    if not block_id:
        raise ValueError("block is missing '_id'; cannot persist to Postgres")

    file_path: str = str(block.get("_source_file", ""))

    # Content for FTS: prefer Statement, fall back to JSON text.
    content: str = str(block.get("Statement") or block.get("content") or "")
    if not content:
        content = " ".join(str(v) for k, v in block.items() if not k.startswith("_"))

    # Metadata: everything that is not a private field.
    metadata: dict[str, Any] = {k: v for k, v in block.items() if not k.startswith("_")}
    return block_id, file_path, content, json.dumps(metadata, default=str)


# ─── Main class ───────────────────────────────────────────────────────────────


class PostgresBlockStore(PostgresCreateMixin):
    """BlockStore implementation backed by PostgreSQL 14+.

    Thread-safe: uses ``psycopg_pool.ConnectionPool`` which serialises
    concurrent callers at the connection-checkout level. Individual
    write operations are wrapped in explicit transactions.

    Args:
        dsn:       psycopg connection string, e.g.
                   ``"postgresql://user:pw@localhost:5432/mydb"``.
        schema:    Postgres schema to use (default ``mind_mem``).
        workspace: Optional workspace path; used only to derive
                   ``snap_id`` basenames and write MANIFEST.json for
                   cross-backend compatibility.
    """

    def __init__(
        self,
        dsn: str,
        *,
        schema: str = "mind_mem",
        workspace: str | None = None,
    ) -> None:
        self._dsn = dsn
        self._schema = _validate_schema_name(schema)
        self._workspace = workspace
        self._pool: Any = None
        self._schema_ready = False
        self._read_ready = False  # ``blocks`` can be read, the rest of the schema was not checked
        # RLock so _ensure_schema() can call _get_pool() while still
        # holding this lock without self-deadlocking. Both methods
        # acquire it for the same purpose (one-time init), and the
        # cost of re-entrance is zero compared to the cost of the
        # bug it fixes (any first call from a single thread hangs).
        self._init_lock = threading.RLock()
        # v3.8.13: pgvector wiring. Default dim matches mxbai-embed-large
        # (1024). If the deployment uses a different embedder, set this
        # before _ensure_schema() runs (constructor arg or attr write).
        self._embedding_dim: int = DEFAULT_EMBEDDING_DIM
        self._has_vector: bool = False
        # Namespace the pgvector extension lives in (resolved at
        # _ensure_schema time). Used to schema-qualify the ``vector`` type
        # and ``vector_cosine_ops`` operator class so embeddings keep
        # working when the DSN's search_path excludes the extension's
        # schema (e.g. ?options=-csearch_path=<workspace_schema>). Defaults
        # to "public" — the conventional pgvector install schema.
        self._vector_schema: str = "public"

    # ─── Lifecycle ────────────────────────────────────────────────────────────

    def _get_pool(self) -> Any:
        """Return the connection pool, creating (or reusing) it on first call.

        Pools are cached process-wide in ``_pool_registry``, keyed by
        ``(dsn, schema)`` — see the module-level note above. This avoids
        opening a brand-new ``ConnectionPool`` (and its background
        scheduler + worker threads) for every ephemeral PostgresBlockStore
        the ``storage.get_block_store()`` factory constructs. ``self._pool``
        still caches the resolved pool locally so repeated calls on the
        same instance skip the registry lookup.
        """
        # The registry lock makes the fast path participate in the same
        # lifecycle boundary as shutdown: once shutdown detaches the registry,
        # no caller can return or publish another shared pool.
        with _pool_registry_lock:
            if _pool_registry_shutdown:
                raise RuntimeError("Postgres connection-pool registry is shut down")
            if self._pool is not None:
                return self._pool
        _, ConnectionPool = _require_psycopg()
        with self._init_lock:
            key = (self._dsn, self._schema)
            with _pool_registry_lock:
                if _pool_registry_shutdown:
                    raise RuntimeError("Postgres connection-pool registry is shut down")
                if self._pool is not None:
                    return self._pool
                pool = _pool_registry.get(key)
                if pool is None or pool.closed:
                    redact_pool_log(self._dsn)
                    pool = ConnectionPool(
                        self._dsn,
                        min_size=1,
                        max_size=10,
                        open=True,
                        # Fast-fail bounds (#140): a bounded libpq ``connect_timeout`` on each pooled
                        # connection plus a bounded checkout ``timeout`` (< psycopg_pool's 30s default) so an
                        # unreachable Postgres surfaces in seconds instead of stalling the MCP recall turn.
                        kwargs=_pool_connect_kwargs(self._dsn),
                        timeout=_pool_checkout_timeout(),
                        # Every check-in restores the session mode; see
                        # _reset_pooled_connection for the measured semantics.
                        reset=_reset_pooled_connection,
                        # Append the pgvector extension's schema to each
                        # connection's search_path so the bare ``vector``
                        # type, ``<=>`` operator and ``vector_cosine_ops``
                        # opclass resolve even when the DSN isolates
                        # search_path to a single workspace schema (bug-6:
                        # embeddings silently disabled / hybrid_search
                        # crashed under isolation).
                        configure=_configure_vector_search_path,
                    )
                    _pool_registry[key] = pool
                self._pool = pool
        return self._pool

    def ping(self, *, timeout: float = 5.0) -> dict[str, Any]:
        """Actively verify the Postgres backend is reachable and provisioned.

        Normal operations open a *pooled* connection lazily and only
        surface a down/misconfigured backend at call time — which, when a
        SQLite recall cache is serving reads, can keep the failure
        invisible to the operator for days. ``ping`` instead opens a
        single short-lived connection with a bounded ``connect_timeout``
        so a broken backend fails *fast and loud*. It never raises; the
        status is returned as a dict suitable for ``mm doctor`` and
        health endpoints.

        Args:
            timeout: Connection timeout in seconds (floored to ≥1; libpq
                     treats 0 as "wait forever", which would reintroduce
                     the very hang this probe exists to avoid).

        Returns:
            ``{"backend": "postgres", "ok": bool, "schema": str,
            "blocks_table": bool, "block_count": int | None,
            "error": str | None}``.
        """
        status: dict[str, Any] = {
            "backend": "postgres",
            "ok": False,
            "schema": self._schema,
            "blocks_table": False,
            "block_count": None,
            "error": None,
        }
        try:
            psycopg, _ = _require_psycopg()
        except ImportError as exc:  # the [postgres] extra is not installed
            status["error"] = str(exc)
            return status

        from psycopg import sql as _sql_mod

        connect_timeout = max(1, int(timeout))
        try:
            with psycopg.connect(self._dsn, connect_timeout=connect_timeout, autocommit=True) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    blocks_tbl = _sql_mod.Identifier(self._schema, "blocks")
                    try:
                        cur.execute(_sql_mod.SQL("SELECT count(*) FROM {tbl}").format(tbl=blocks_tbl))
                        row = cur.fetchone()
                        status["blocks_table"] = True
                        status["block_count"] = int(row[0]) if row else 0
                    except Exception as tbl_exc:
                        # Reachable, but the schema/table is missing — a
                        # real misconfiguration, not a healthy backend.
                        status["error"] = f"blocks table unavailable: {str(tbl_exc).strip()}"
                        return status
            status["ok"] = True
        except Exception as exc:
            status["error"] = str(exc).strip() or exc.__class__.__name__
        return status

    def _ensure_schema(self) -> None:
        """Bring the schema up on the first call of this store; a current schema is only read.

        Sets ``self._has_vector`` so downstream paths (write_block,
        hybrid_search) can route on it.
        """
        if self._schema_ready or schema_step_is_off():
            return
        with self._init_lock:
            if self._schema_ready:
                return
            _require_psycopg()
            try:
                self._with_autocommit(self._bring_schema_up)
            except Exception as exc:
                raise BlockStoreError(f"Schema migration failed: {exc}") from exc
            self._schema_ready = True
            _log.info(
                "postgres_block_store_schema_ready",
                extra={"schema": self._schema, "has_vector": self._has_vector},
            )

    def _ensure_readable(self) -> None:
        """Before a read of ``blocks``: never the schema step while the table can be read as it stands."""
        if self._schema_ready or self._read_ready or schema_step_is_off():
            return
        with self._init_lock:
            _require_psycopg()
            try:
                self._read_ready = self._with_autocommit(self._look_at_schema)
            except Exception as exc:
                raise BlockStoreError(f"Schema check failed: {exc}") from exc
        if not self._read_ready:
            self._ensure_schema()

    def _with_autocommit(self, act: Any) -> Any:
        """``act(conn)`` on a pooled connection in autocommit mode."""
        with self._get_pool().connection() as conn:
            # DDL wants autocommit, but this connection is POOLED and goes back into a process-wide registry.
            # Left set, the next checkout's bare statements self-commit, defeating any claim/lease not wrapped
            # in conn.transaction(). Restored in finally; the pool's reset callback is the second layer.
            _prior_autocommit = conn.autocommit
            conn.autocommit = True
            try:
                return act(conn)
            finally:
                conn.autocommit = _prior_autocommit

    def _look_at_schema(self, conn: Any) -> bool:
        """True when ``blocks`` can be read as it stands. Takes no lock that stops another session."""
        have = read_schema_state(conn, self._schema)
        if not _READABLE <= have:
            return False
        self._note_vector(have, _usable_vector_schema(conn))
        return True

    def _note_vector(self, have: frozenset[str], vector_schema: str | None) -> None:
        # The namespace the extension lives in (e.g. "public") qualifies all vector references, so embeddings
        # work even when the DSN's search_path excludes that namespace (the schema-isolation case).
        if vector_schema is not None:
            self._vector_schema = vector_schema
        self._has_vector = vector_schema is not None and have.issuperset(_VECTOR_OBJECTS)

    def _bring_schema_up(self, conn: Any) -> None:
        wanted = _current_objects(self._schema)
        have = read_schema_state(conn, self._schema)
        # Before the schema exists the step itself asks for the extension: under an isolated search_path it goes there.
        vector_schema = _try_create_extension_vector(conn) if "" in have else None

        def is_current(state: frozenset[str]) -> bool:
            return wanted <= state and (vector_schema is None or state.issuperset(_VECTOR_OBJECTS))

        if not is_current(have):
            if run_schema_step(conn, self._schema, is_current, lambda state: self._apply_schema(conn, state)):
                _log.info("postgres_block_store_schema_step_applied", extra={"schema": self._schema})
            have = read_schema_state(conn, self._schema)
            vector_schema = _usable_vector_schema(conn)
        self._note_vector(have, vector_schema)

    def _apply_schema(self, conn: Any, have: frozenset[str]) -> None:
        """Add what *have* lacks, in the transaction of the schema step. The locks on ``blocks`` come last and are held shortest."""
        from psycopg import sql as pgsql

        missing = [statement for name, statement in _ddl_steps(self._schema) if name not in have]
        if missing:
            conn.execute(pgsql.SQL(";\n").join(missing))
        ensure_undo_journal(conn, self._schema, have)  # the apply undo journal table (undo_journal_pg)
        self._backfill_active_from_status(conn)
        migrate_deleted_journal(conn, self._schema)
        vector_schema = _try_create_extension_vector(conn)
        if vector_schema is None or have.issuperset(_VECTOR_OBJECTS):
            return
        try:
            with conn.transaction():
                conn.execute(_ddl_pgvector(self._schema, self._embedding_dim, vector_schema=vector_schema, have=have))
        except Exception as vec_exc:
            if is_lock_failure(vec_exc):
                raise
            # Vector ext present but DDL failed (e.g. dim mismatch with an existing column). Don't fail the
            # whole migration; degrade to BM25-only and surface in the log.
            _log.warning(
                "postgres_pgvector_ddl_failed",
                extra={"schema": self._schema, "error": str(vec_exc)[:200]},
            )

    def _backfill_active_from_status(self, conn: Any) -> None:
        """One-time: derive ``blocks.active`` for rows written before it meant anything.

        Rows written by any released version up to 5.0.1 carry the
        column's ``DEFAULT TRUE``, whatever their governance Status —
        no INSERT named the column and nothing ever updated it. New
        writes are correct by construction (``write_block``); the rows
        already on disk need this one statement.

        Claimed through ``<schema>.schema_migrations``, the versioning
        table this module has created since v3.2.0 "to enable safe
        future ALTER TABLE migrations" and that nothing had yet used.
        The claim and the UPDATE share one transaction, so:

        * a second process finds the row taken and does nothing (its
          conflicting INSERT blocks until the first commits, then
          returns no row), and
        * a failure part-way rolls the claim back with the data, so the
          next start retries rather than recording a migration that did
          not happen.

        This is why the backfill is not simply an idempotent statement in
        :func:`_ddl`: ``_ensure_schema`` runs per store instance, and the
        factory builds a fresh instance per recall / drift / dream call,
        so an unguarded full-table UPDATE would be paid on every one.
        """
        active_expr = _active_from_status_sql()
        claim = _sql(
            self._schema,
            "INSERT INTO {s}.schema_migrations (version, description) VALUES (%s, %s) ON CONFLICT (version) DO NOTHING RETURNING version",
        )
        backfill = _sql(
            self._schema,
            "UPDATE {s}.blocks SET active = {expr} WHERE active IS DISTINCT FROM {expr}",
            expr=active_expr,
        )
        with conn.transaction():
            claimed = conn.execute(claim, (_MIGRATION_ACTIVE_FROM_STATUS, _MIGRATION_ACTIVE_FROM_STATUS_DESC)).fetchone()
            if claimed is None:
                return
            conn.execute(backfill)
        _log.info(
            "postgres_block_store_migration_applied",
            extra={"schema": self._schema, "version": _MIGRATION_ACTIVE_FROM_STATUS},
        )

    # ─── Read surface ─────────────────────────────────────────────────────────

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        """Return all blocks; ``active_only`` keeps the admissible ones whose Status is ``active``."""
        self._ensure_readable()
        pool = self._get_pool()
        psycopg, _ = _require_psycopg()
        where = f" WHERE active AND {_STATUS_SQL} = 'active'" if active_only else ""
        params = (_STATUS_TRIM_CHARS,) if active_only else ()
        sql = _sql(
            self._schema,
            "SELECT id, file_path, content, metadata, created_at, updated_at, active FROM {s}.blocks" + where + " ORDER BY id",
        )
        try:
            with pool.connection() as conn:
                with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
                    cur.execute(sql, params)
                    return [_row_to_block(dict(r)) for r in cur.fetchall()]
        except Exception as exc:
            raise BlockStoreError(f"get_all failed: {exc}") from exc

    def get_by_id(self, block_id: str) -> dict[str, Any] | None:
        """Return a single block by primary key, or None if absent."""
        self._ensure_readable()
        pool = self._get_pool()
        psycopg, _ = _require_psycopg()
        sql = _sql(
            self._schema,
            "SELECT id, file_path, content, metadata, created_at, updated_at, active FROM {s}.blocks WHERE id = %s",
        )
        try:
            with pool.connection() as conn:
                with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
                    cur.execute(sql, (block_id,))
                    row = cur.fetchone()
                    if row is None:
                        return None
                    return _row_to_block(dict(row))
        except Exception as exc:
            raise BlockStoreError(f"get_by_id failed: {exc}") from exc

    def search(self, query: str, *, limit: int = 10, conditions: RecallConditions | None = None) -> list[dict[str, Any]]:
        """Full-text search over content + Statement metadata field.

        Uses ``plainto_tsquery`` when the ``pg_trgm`` / text search
        index exists. Falls back to ``ILIKE`` when Postgres raises an
        error (e.g., the text index is missing on a fresh schema). Serves
        active rows only, as :meth:`hybrid_search` does.
        """
        self._ensure_readable()
        pool = self._get_pool()
        psycopg, _ = _require_psycopg()
        fts_sql = (
            "SELECT id, file_path, content, metadata, created_at, updated_at, active,"
            "       ts_rank("
            "           to_tsvector('english', content || ' '"
            "               || COALESCE(metadata->>'Statement', '')),"
            "           plainto_tsquery('english', %s)"
            "       ) AS rank"
            " FROM {s}.blocks"
            " WHERE active AND to_tsvector('english', content || ' '"
            "           || COALESCE(metadata->>'Statement', ''))"
            "       @@ plainto_tsquery('english', %s){where}"
            " ORDER BY rank DESC"
            " LIMIT %s"
        )
        ilike_sql = (
            "SELECT id, file_path, content, metadata, created_at, updated_at, active"
            " FROM {s}.blocks"
            " WHERE active AND (content ILIKE %s OR metadata->>'Statement' ILIKE %s){where}"
            " LIMIT %s"
        )
        try:
            with pool.connection() as conn:
                with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
                    where, bound = self._conditions_sql(conn.cursor(), conditions)
                    try:
                        cur.execute(_sql(self._schema, fts_sql.replace("{where}", where)), (query, query, *bound, limit))
                    except Exception:
                        # Roll back the failed statement and fall back to ILIKE.
                        conn.rollback()
                        pattern = f"%{query}%"
                        cur.execute(_sql(self._schema, ilike_sql.replace("{where}", where)), (pattern, pattern, *bound, limit))
                    return [_row_to_block(dict(r)) for r in cur.fetchall()]
        except Exception as exc:
            raise BlockStoreError(f"search failed: {exc}") from exc

    def hybrid_search(
        self,
        query: str,
        *,
        query_embedding: list[float] | None = None,
        limit: int = 10,
        rrf_k: int = 60,
        candidate_pool: int = 100,
        conditions: RecallConditions | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid BM25 + cosine recall fused with reciprocal rank fusion.

        v3.8.13 — runs both halves server-side in a single CTE batch:
          * BM25-style: ``ts_rank`` over the indexed tsvector.
          * Vector:     ``embedding <=> query_embedding`` cosine distance.

        Each half retrieves the top-``candidate_pool`` rows; ranks are
        fused per-id with RRF (``1 / (rrf_k + rank)``). Returns the
        ``limit`` highest-scored merged rows.

        Falls back to BM25-only when:
          * pgvector is not installed on the server, OR
          * ``query_embedding`` is None, OR
          * the column is empty (every row has NULL embedding — no
            backfill yet).

        ``conditions`` go into the WHERE clause of both halves, so each half
        takes its top rows among the blocks that meet them.

        Search semantics intentionally match the canonical mind-mem
        retrieval pipeline so callers can swap backends without
        re-tuning weights.
        """
        self._ensure_readable()
        psycopg, _ = _require_psycopg()

        # Bound caller-controlled values so a runaway agent can't trigger
        # an OOM via huge candidate_pool / limit values. Enforced before SQL.
        # Each half reads at least as many candidates as the caller asks for.
        limit = min(int(limit), VECTOR_CANDIDATE_CAP)
        candidate_pool = min(max(int(candidate_pool), limit), VECTOR_CANDIDATE_CAP)

        # Treat None and empty list distinctly: empty-list is a caller bug
        # (likely an embedder regression) and should fail loudly rather
        # than silently degrade to BM25-only.
        if query_embedding is not None and len(query_embedding) != self._embedding_dim:
            raise BlockStoreError(f"query_embedding dim mismatch: got {len(query_embedding)}, schema expects {self._embedding_dim}")
        do_vector = query_embedding is not None and self._has_vector
        # Validate the vector before opening a pool.  The empty/mismatched
        # vector path is locally decidable and must not create connection-pool
        # workers for a request that will be refused.
        emb_lit = _embedding_to_pg(query_embedding) if do_vector and query_embedding is not None else None
        pool = self._get_pool()

        # BM25 lexical arm: OR the query terms (via to_tsquery) instead of
        # plainto_tsquery's implicit AND. plainto ANDs every term, so a
        # multi-term query matched ~0 blocks and the arm went dark, dropping
        # RRF to the 1/(k+rank) single-arm noise floor (uniform ~0.016). The
        # OR form mirrors the sqlite FTS path and keeps the arm live so
        # fusion actually discriminates. ``None`` => no usable terms => skip.
        bm25_tsquery = _tsquery_or_terms(query)
        bm25_sql = (
            "SELECT id, ts_rank("
            "    to_tsvector('english', content || ' ' || COALESCE(metadata->>'Statement', '')),"
            "    to_tsquery('english', %s)"
            ") AS rank"
            " FROM {s}.blocks"
            " WHERE active"
            "   AND to_tsvector('english', content || ' ' || COALESCE(metadata->>'Statement', ''))"
            "       @@ to_tsquery('english', %s){where}"
            " ORDER BY rank DESC"
            " LIMIT %s"
        )
        cos_sql = (
            "SELECT id, (embedding <=> %s::vector) AS dist"
            " FROM {s}.blocks"
            " WHERE active AND embedding IS NOT NULL{where}"
            " ORDER BY {nearest}"
            " LIMIT %s"
        )
        fetch_sql = _sql(
            self._schema,
            "SELECT id, file_path, content, metadata, created_at, updated_at, active FROM {s}.blocks WHERE id = ANY(%s)",
        )

        try:
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    where, bound = self._conditions_sql(cur, conditions)
                    bm25_rows: list[tuple[str, float]] = []
                    if bm25_tsquery is not None:
                        cur.execute(
                            _sql(self._schema, bm25_sql.replace("{where}", where)), (bm25_tsquery, bm25_tsquery, *bound, candidate_pool)
                        )
                        bm25_rows = cur.fetchall()  # [(id, rank), ...]
                    cos_rows: list[tuple[str, float]] = []
                    if do_vector:
                        if emb_lit is None:
                            raise BlockStoreError("vector execution requires a validated embedding literal")
                        nearest = _nearest_sql(cur, conditions, candidate_pool)
                        cur.execute(
                            _sql(self._schema, cos_sql.replace("{where}", where).replace("{nearest}", nearest)),
                            (emb_lit, *bound, emb_lit, candidate_pool),
                        )
                        cos_rows = cur.fetchall()

                    # RRF fusion. Both halves contribute 1/(k+rank); rank
                    # is 1-based to match the standard formulation. Ties
                    # broken by sum of contributions (already handled by
                    # accumulation). ``fusion_sources`` records the per-arm
                    # 1-based rank each id came from, so a genuinely fused hit
                    # (names >=2 arms) is distinguishable from a single-arm
                    # noise-floor hit downstream.
                    fused: dict[str, float] = {}
                    fusion_sources: dict[str, dict[str, int]] = {}
                    for rank, (bid, _r) in enumerate(bm25_rows, start=1):
                        fused[bid] = fused.get(bid, 0.0) + 1.0 / (rrf_k + rank)
                        fusion_sources.setdefault(bid, {})["bm25"] = rank
                    for rank, (cid, _d) in enumerate(cos_rows, start=1):
                        fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
                        fusion_sources.setdefault(cid, {})["vector"] = rank

                    if not fused:
                        return []
                    top = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:limit]
                    top_ids = [bid for bid, _ in top]
                    score_by_id = dict(top)

                    with conn.cursor(row_factory=psycopg.rows.dict_row) as fcur:
                        fcur.execute(fetch_sql, (top_ids,))
                        rows_by_id = {r["id"]: dict(r) for r in fcur.fetchall()}

                    # Honest retrieval-source label (audit finding 1b). The
                    # label must reflect what actually contributed to fusion,
                    # not what was *requested*: stamping ``hybrid_pgvector``
                    # whenever ``do_vector`` was true silently lied on a
                    # workspace whose ``embedding`` column is un-backfilled
                    # (every row NULL → ``cos_rows`` empty → RRF fused BM25
                    # alone at 1/(k+1), yet the caller saw ``hybrid_pgvector``).
                    #   * ``hybrid_pgvector`` — the vector CTE returned rows and
                    #     genuinely contributed to fusion.
                    #   * ``bm25_fallback``   — vector was requested (embedding
                    #     supplied + pgvector present) but the CTE returned 0
                    #     rows (no backfill / leg failed): BM25-only, and LOUD.
                    #   * ``bm25_only``       — no embedding supplied; BM25 by
                    #     design (caller never asked for the vector leg).
                    vector_contributed = bool(cos_rows)
                    if vector_contributed:
                        retrieval_source = "hybrid_pgvector"
                    elif do_vector:
                        retrieval_source = "bm25_fallback"
                        _log.warning(
                            "pg_hybrid_vector_leg_empty_bm25_fallback",
                            extra={
                                "schema": self._schema,
                                "has_vector": self._has_vector,
                                "advice": (
                                    "pgvector cosine leg returned 0 rows — the "
                                    "embedding column is not backfilled or the "
                                    "embedder is unavailable; results are BM25-only. "
                                    "Run backfill_embedding / reindex."
                                ),
                            },
                        )
                    else:
                        retrieval_source = "bm25_only"

                    out: list[dict[str, Any]] = []
                    for bid in top_ids:
                        row = rows_by_id.get(bid)
                        if row is None:
                            continue  # raced delete; skip silently.
                        block = _row_to_block(row)
                        block["_score"] = score_by_id[bid]
                        block["_retrieval_source"] = retrieval_source
                        block["fusion_sources"] = dict(fusion_sources.get(bid, {}))
                        out.append(block)
                    return out
        except Exception as exc:
            raise BlockStoreError(f"hybrid_search failed: {exc}") from exc

    def _conditions_sql(self, cur: Any, conditions: RecallConditions | None) -> tuple[str, list[Any]]:
        """The *conditions* as a SQL fragment for a WHERE clause of ``blocks`` plus its parameters; empty for none.
        The fragment is made of constants of this function only: each value of the caller is a parameter.

        The date, the lifecycle, the event id and ``active_only`` are compared in SQL, as the filters of
        ``recall()`` and the SQLite index compare them. The source file and the maturity are decisions of
        Python code, so it decides on the distinct values first and the query gets the names that passed.
        """
        if conditions is None:
            return "", []
        parts: list[str] = []
        bound: list[Any] = []
        if conditions.since is not None or conditions.until is not None:
            parts.append(" AND jsonb_typeof(metadata->'Date') = 'string' AND substring(metadata->>'Date' from %s) IS NOT NULL")
            bound.append(DAY_SQL_PATTERN)
            for bound_day, operator in ((conditions.since, ">="), (conditions.until, "<=")):
                if bound_day:
                    parts.append(" AND replace(substring(metadata->>'Date' from %s), '/', '-') COLLATE \"C\" " + operator + " %s")
                    bound += [DAY_SQL_PATTERN, bound_day]
        if conditions.lifecycle is not None:
            parts.append(" AND lower(btrim(COALESCE(NULLIF(NULLIF(metadata->>'Lifecycle', ''), '[]'), 'durable'), %s)) = %s")
            bound += [_STATUS_TRIM_CHARS, conditions.lifecycle.strip().lower()]
        if conditions.event_id is not None:
            parts.append(" AND lower(btrim(COALESCE(NULLIF(metadata->>'EventId', '[]'), ''), %s)) = %s")
            bound += [_STATUS_TRIM_CHARS, conditions.event_id.strip().lower()]
        if conditions.active_only:
            parts.append(" AND " + _STATUS_SQL + " = ANY(%s)")  # a constant of this module
            bound += [_STATUS_TRIM_CHARS, list(ACTIVE_ONLY_STATUSES)]
        if conditions.readable is not None:
            cur.execute(_sql(self._schema, "SELECT DISTINCT file_path FROM {s}.blocks WHERE active"))
            parts.append(" AND file_path = ANY(%s)")
            bound.append([row[0] for row in cur.fetchall() if conditions.readable(row[0])])
        if conditions.min_maturity is not None:
            select = "SELECT id, metadata->'Maturity', metadata->'Status', metadata->'Lifecycle' FROM {s}.blocks WHERE active"
            query = select + "".join(parts)  # nosec B608 - only fixed predicates and operators vary. All values are bound.
            cur.execute(_sql(self._schema, query), bound)
            only = RecallConditions(min_maturity=conditions.min_maturity)
            names = ("_id", "Maturity", "Status", "Lifecycle")
            parts.append(" AND id = ANY(%s)")
            bound.append([block["_id"] for block in only.keep_blocks([dict(zip(names, row)) for row in cur.fetchall()])])
        return "".join(parts), bound

    def vector_search(
        self,
        query_embedding: list[float],
        *,
        limit: int = 10,
        conditions: RecallConditions | None = None,
    ) -> list[dict[str, Any]]:
        """Vector-only cosine recall against the pgvector ``embedding`` column.

        Returns the ``limit`` nearest active blocks by cosine distance,
        each annotated with ``_score`` (``1 - cosine_distance``, higher =
        closer) and ``_retrieval_source = "pgvector"``. Returns ``[]`` when
        pgvector is unavailable or no row has an embedding (un-backfilled
        column) — never silently mislabels.

        Single-leg counterpart to :meth:`hybrid_search`. Lets a caller that
        runs its own BM25 leg (the HybridBackend RRF path via
        ``VectorBackend.search``) obtain a real pgvector leg for a Postgres
        workspace instead of the old ``ValueError: Unknown provider:
        postgres`` that ``search_batch`` swallowed to ``[]`` (audit 1a).
        """
        self._ensure_readable()
        psycopg, _ = _require_psycopg()
        if not self._has_vector or not query_embedding:
            return []
        if len(query_embedding) != self._embedding_dim:
            raise BlockStoreError(f"query_embedding dim mismatch: got {len(query_embedding)}, schema expects {self._embedding_dim}")
        limit = min(int(limit), VECTOR_CANDIDATE_CAP)
        cos_sql = (
            "SELECT id, file_path, content, metadata, created_at, updated_at, active,"
            "       (embedding <=> %s::vector) AS dist"
            " FROM {s}.blocks"
            " WHERE active AND embedding IS NOT NULL{where}"
            " ORDER BY {nearest}"
            " LIMIT %s"
        )
        pool = self._get_pool()
        emb_lit = _embedding_to_pg(query_embedding)
        try:
            with pool.connection() as conn:
                with conn.cursor() as plain:
                    where, bound = self._conditions_sql(plain, conditions)
                with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
                    nearest = _nearest_sql(cur, conditions, limit)
                    cur.execute(
                        _sql(self._schema, cos_sql.replace("{where}", where).replace("{nearest}", nearest)),
                        (emb_lit, *bound, emb_lit, limit),
                    )
                    rows = [dict(r) for r in cur.fetchall()]
            out: list[dict[str, Any]] = []
            for row in rows:
                dist = float(row.pop("dist", 1.0) or 0.0)
                block = _row_to_block(row)
                block["_score"] = round(1.0 - dist, 6)
                block["_retrieval_source"] = "pgvector"
                out.append(block)
            return out
        except Exception as exc:
            raise BlockStoreError(f"vector_search failed: {exc}") from exc

    def state_stamp(self) -> str:
        """The number of rows and the newest change: it moves with each write and each delete."""
        self._ensure_readable()
        sql = _sql(self._schema, "SELECT count(*), max(updated_at) FROM {s}.blocks")
        with self._get_pool().connection() as conn, conn.cursor() as cur:
            cur.execute(sql)
            row = cur.fetchone()
        return f"{row[0]}:{row[1]}"

    def list_blocks(self) -> list[str]:
        """Return distinct ``file_path`` values for all active blocks."""
        self._ensure_readable()
        pool = self._get_pool()
        sql = _sql(
            self._schema,
            "SELECT DISTINCT file_path FROM {s}.blocks WHERE active = TRUE ORDER BY file_path",
        )
        try:
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql)
                    return [row[0] for row in cur.fetchall()]
        except Exception as exc:
            raise BlockStoreError(f"list_blocks failed: {exc}") from exc

    # ─── Write surface ────────────────────────────────────────────────────────

    @undo_landing_on_error
    def write_block(self, block: dict[str, Any], *, embedding: list[float] | None = None) -> str:
        """Upsert a block. Returns the block's ``_id``.

        INSERT … ON CONFLICT (id) DO UPDATE is executed in a single
        transaction so it is genuinely atomic (no lost-update window).

        v3.8.13: when ``embedding`` is provided AND the schema has the
        pgvector column (``self._has_vector``), the embedding is upserted
        atomically with the row. Without an embedding the column stays
        NULL — backfill via ``backfill_embedding`` later.

        Raises:
            UngatedWriteError: no governance admission is open for this
                block. See :mod:`mind_mem.admission`.
        """
        require_admission(str(block.get("_id") or ""), status=block.get("Status"), provenance=extract_provenance(block))
        self._ensure_schema()
        block_id, file_path, content, metadata_json = _block_to_row(block)
        # The ``active`` column is written, not defaulted: a column no INSERT named
        # let every row, quarantined ones included, satisfy ``WHERE active``.
        # It is derived from the predicate the recall allow-list applies.
        active = is_admissible_status(block.get("Status"))
        if embedding is not None and self._has_vector:
            if len(embedding) != self._embedding_dim:
                raise BlockStoreError(f"embedding dim mismatch: got {len(embedding)}, schema expects {self._embedding_dim}")
            embedding_literal = _embedding_to_pg(embedding)
            sql = _sql(
                self._schema,
                "INSERT INTO {s}.blocks (id, file_path, content, metadata, embedding, active, updated_at)"
                " VALUES (%s, %s, %s, %s::jsonb, %s::vector, %s, NOW())"
                " ON CONFLICT (id) DO UPDATE"
                "     SET file_path  = EXCLUDED.file_path,"
                "         content    = EXCLUDED.content,"
                "         metadata   = EXCLUDED.metadata,"
                "         embedding  = EXCLUDED.embedding,"
                "         active     = EXCLUDED.active,"
                "         updated_at = EXCLUDED.updated_at",
            )
            params: tuple[Any, ...] = (block_id, file_path, content, metadata_json, embedding_literal, active)
        else:
            sql = _sql(
                self._schema,
                "INSERT INTO {s}.blocks (id, file_path, content, metadata, active, updated_at)"
                " VALUES (%s, %s, %s, %s::jsonb, %s, NOW())"
                " ON CONFLICT (id) DO UPDATE"
                "     SET file_path  = EXCLUDED.file_path,"
                "         content    = EXCLUDED.content,"
                "         metadata   = EXCLUDED.metadata,"
                "         active     = EXCLUDED.active,"
                "         updated_at = EXCLUDED.updated_at",
            )
            params = (block_id, file_path, content, metadata_json, active)
        # All refusal-capable input validation is complete before opening the
        # pool.  A malformed block or embedding must not create workers.
        pool = self._get_pool()
        try:
            with pool.connection() as conn:
                with conn.transaction():
                    write_row(conn, self._schema, block_id, sql, params)  # write gate, stale check, before-image, apply note
            _log.debug("block_store_write", extra={"block_id": block_id, "embedded": embedding is not None})
            return block_id
        except Exception as exc:
            raise BlockStoreError(f"write_block failed for {block_id!r}: {exc}") from exc

    def backfill_embedding(self, block_id: str, embedding: list[float]) -> None:
        """Set the embedding for an existing row without touching content.

        Used by ``mm migrate-store --with-embeddings`` to populate the
        vector column post-hoc. Idempotent — overwrites whatever is
        there. Raises ``BlockStoreError`` if pgvector is not available.
        """
        self._ensure_schema()
        if not self._has_vector:
            raise BlockStoreError("pgvector not available; cannot backfill embeddings")
        if len(embedding) != self._embedding_dim:
            raise BlockStoreError(f"embedding dim mismatch: got {len(embedding)}, schema expects {self._embedding_dim}")
        pool = self._get_pool()
        sql = _sql(
            self._schema,
            "UPDATE {s}.blocks SET embedding = %s::vector, updated_at = NOW() WHERE id = %s",
        )
        try:
            with pool.connection() as conn:
                with conn.transaction():
                    conn.execute(sql, (_embedding_to_pg(embedding), block_id))
        except Exception as exc:
            raise BlockStoreError(f"backfill_embedding failed for {block_id!r}: {exc}") from exc

    def delete_block(self, block_id: str) -> bool:
        """Delete a block by id. Returns True if a row was removed.

        Requires an open ``DELETE`` admission covering *block_id*
        (:meth:`~mind_mem.governance_gate.GovernanceGate.admit_delete`).
        Checked before the schema is touched, so an ungated caller
        cannot learn from a timing or error difference whether the row
        was there.

        Journals the content to ``<schema>.deleted_blocks`` in the same
        transaction; when that write fails, the delete fails and the row
        stays. That journal is local recovery — the audit fact
        is the chain record written from the removal reported here.
        """
        receipt = require_delete_admission(str(block_id))
        self._ensure_schema()
        pool = self._get_pool()
        sql_delete = _sql(
            self._schema,
            "DELETE FROM {s}.blocks WHERE id = %s RETURNING id, content",
        )
        sql_log = _sql(self._schema, JOURNAL_INSERT)
        try:
            with pool.connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        before_row_delete(cur, self._schema, block_id)  # write gate; a compare-and-set delete is checked on the locked row
                        cur.execute(sql_delete, (block_id,))
                        deleted_row = cur.fetchone()
                        if deleted_row is None:
                            return False
                        deleted_content = deleted_row[1] if len(deleted_row) > 1 else ""
                        # In the DELETE's transaction: a journal write that fails fails the delete (the row stays).
                        cur.execute(sql_log, (block_id, deleted_content))
                        note_clock(cur)  # the time the readback of the door compares a re-created row with
            # Reported after the transaction commits: a removal recorded
            # for a DELETE that then rolled back would put a death in the
            # chain that never happened.
            receipt.record_removal(str(block_id), deleted_content if isinstance(deleted_content, str) else str(deleted_content))
            _log.debug("block_store_delete", extra={"block_id": block_id})
            return True
        except Exception as exc:
            raise BlockStoreError(f"delete_block failed for {block_id!r}: {exc}") from exc

    # ─── Snapshot surface ─────────────────────────────────────────────────────

    def snapshot(
        self,
        snap_dir: str | None = None,
        *,
        snap_id: str | None = None,
        files_touched: list[str] | None = None,
    ) -> dict[str, Any]:
        """Capture a point-in-time snapshot.

        **Addressing.** Pass ``snap_id`` — a snapshot on this backend
        needs no filesystem at all. ``snap_dir`` keeps working unchanged
        (the identity is its basename); pass both and they must agree.

        **Where the manifest lives.** In ``<schema>.snapshots.manifest``,
        beside the rows it describes, written in the *same transaction*
        as ``<schema>.snapshot_blocks``. That is the only place it can
        live for this backend and still be true: the blocks of record are
        rows, so a manifest on one host's disk is a second, unsynchronised
        copy that no other host can read — which is the whole defect this
        signature closes. A snapshot taken with ``snap_id`` alone is
        complete in the database, travels with a dump or a replica, and
        can be restored from any host that can reach the DSN.

        ``snap_dir``, when given, additionally *exports* the manifest to
        ``snap_dir/MANIFEST.json`` — unchanged behaviour, kept because a
        ``MarkdownBlockStore`` can restore from that file. The export is a
        copy, never the record.

        Returns the manifest dict
        (``{"files": [...], "version": 2, "snap_id": ...}``).
        """
        self._ensure_schema()
        pool = self._get_pool()
        psycopg, _ = _require_psycopg()
        snap_dir, snap_id = resolve_snapshot_target(snap_dir, snap_id)

        # Collect all live blocks.
        all_blocks = self.get_all(active_only=False)

        if files_touched:
            fp_set = set(files_touched)
            blocks_to_snap = [b for b in all_blocks if b.get("_source_file", "") in fp_set]
        else:
            blocks_to_snap = all_blocks

        # Build the manifest file list.
        files_in_snap: list[str] = sorted({b.get("_source_file", "") for b in blocks_to_snap if b.get("_source_file")})
        # ``snap_id`` is carried in the manifest so a snapshot that exists
        # only as rows still names itself: the manifest is the record, and a
        # record that does not say which snapshot it describes is only
        # identifiable by the row it happens to sit in.
        manifest: dict[str, Any] = snapshot_manifest(files_in_snap, snap_id, files_touched)
        manifest_json = json.dumps(manifest, default=str)

        sql_snap = _sql(
            self._schema,
            "INSERT INTO {s}.snapshots (snap_id, manifest)"
            " VALUES (%s, %s::jsonb)"
            " ON CONFLICT (snap_id) DO UPDATE"
            "     SET manifest   = EXCLUDED.manifest,"
            "         created_at = NOW()",
        )
        sql_del_blocks = _sql(
            self._schema,
            "DELETE FROM {s}.snapshot_blocks WHERE snap_id = %s",
        )
        sql_blocks = _sql(
            self._schema,
            "INSERT INTO {s}.snapshot_blocks (snap_id, block_id, content, metadata, file_path)"
            " VALUES (%s, %s, %s, %s::jsonb, %s)"
            " ON CONFLICT (snap_id, block_id) DO UPDATE"
            "     SET content   = EXCLUDED.content,"
            "         metadata  = EXCLUDED.metadata,"
            "         file_path = EXCLUDED.file_path",
        )
        try:
            with pool.connection() as conn:
                with conn.transaction():
                    conn.execute(sql_snap, (snap_id, manifest_json))
                    # Remove stale snapshot_blocks from a previous overwrite.
                    conn.execute(sql_del_blocks, (snap_id,))
                    with conn.cursor() as cur:
                        for b in blocks_to_snap:
                            bid = b.get("_id", "")
                            content = b.get("Statement") or b.get("content") or ""
                            meta = {k: v for k, v in b.items() if not k.startswith("_")}
                            file_path = b.get("_source_file", "")
                            cur.execute(sql_blocks, (snap_id, bid, content, json.dumps(meta, default=str), file_path))
        except Exception as exc:
            raise BlockStoreError(f"snapshot failed for snap_id={snap_id!r}: {exc}") from exc

        # Export MANIFEST.json for cross-backend compatibility — only when the
        # caller named a directory. An id-addressed snapshot touches no
        # filesystem: that is the point, and creating a directory anyway
        # would put the cross-host deployment back where it started.
        if snap_dir is not None:
            os.makedirs(snap_dir, exist_ok=True)
            manifest_path = os.path.join(snap_dir, "MANIFEST.json")
            with open(manifest_path, "w", encoding="utf-8") as fh:
                json.dump(manifest, fh)

        _log.info("postgres_block_store_snapshot", extra={"snap_id": snap_id, "block_count": len(blocks_to_snap)})
        return manifest

    def restore(self, snap_dir: str | None = None, *, snap_id: str | None = None) -> None:
        """Restore live blocks from a snapshot in a single transaction.

        Addressed exactly as :meth:`snapshot` — by directory, by
        ``snap_id``, or by both — so a snapshot taken without a
        filesystem can be put back without one. During an apply only the
        rows that apply wrote are put back; a scoped snapshot otherwise
        clears only the rows of its files, and a whole-store snapshot all
        rows (:func:`~mind_mem.rollback_rows.restore_rows_in_tx`). The
        operation is fully atomic: if it fails the live table is unchanged.

        Nothing read out of the database is used as a path. The ids that
        come back out are ``snapshot_blocks.block_id`` (bound as SQL
        parameters, written into ``blocks.id``) and ``file_path`` (a
        stored column, copied to ``blocks.file_path`` verbatim) — neither
        is joined to a directory here, and the manifest never decides
        what to reinstate. The set restored is the set of
        ROWS carrying this ``snap_id``, so a manifest cannot name a block
        the snapshot does not contain, nor hide one it does.

        Raises:
            UngatedRestoreError: No RESTORE admission is open. Checked
                first — before the schema, the pool, or the snap_id — so
                an ungated caller cannot learn from the failure whether a
                snapshot exists, and cannot open a connection by asking.
        """
        receipt = require_restore_admission(snap_dir if snap_dir is not None else str(snap_id))
        self._ensure_schema()
        pool = self._get_pool()
        snap_dir, snap_id = resolve_snapshot_target(snap_dir, snap_id)

        sql_check = _sql(
            self._schema,
            "SELECT snap_id FROM {s}.snapshots WHERE snap_id = %s",
        )
        try:
            with pool.connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(sql_check, (snap_id,))
                        if cur.fetchone() is None:
                            raise BlockStoreError(f"Snapshot {snap_id!r} not found in database")
                    restore_rows_in_tx(conn, self._schema, snap_id)
        except BlockStoreError:
            raise
        except Exception as exc:
            raise BlockStoreError(f"restore failed for snap_id={snap_id!r}: {exc}") from exc

        _log.info("postgres_block_store_restore", extra={"snap_id": snap_id, "admission": receipt.entry_id})

    def diff(self, snap_dir: str | None = None, *, snap_id: str | None = None) -> list[str]:
        """Return paths of blocks that differ between current state and snapshot.

        Addressed exactly as :meth:`snapshot`.

        Uses a FULL OUTER JOIN between ``blocks`` and ``snapshot_blocks`` to
        detect: added (in live but not in snapshot), removed (in snapshot but
        not in live), modified (same id but different content).

        Returns a sorted list of ``file_path`` strings for changed blocks.
        """
        self._ensure_schema()
        pool = self._get_pool()
        snap_dir, snap_id = resolve_snapshot_target(snap_dir, snap_id)

        sql = _sql(
            self._schema,
            "SELECT COALESCE(live.file_path, snap.metadata->>'_source_file', snap.block_id) AS path,"
            "       CASE"
            "         WHEN live.id IS NULL       THEN 'removed'"
            "         WHEN snap.block_id IS NULL  THEN 'added'"
            "         ELSE                            'modified'"
            "       END AS change_type"
            " FROM {s}.blocks AS live"
            " FULL OUTER JOIN {s}.snapshot_blocks AS snap"
            "     ON live.id = snap.block_id AND snap.snap_id = %s"
            " WHERE (snap.snap_id = %s OR snap.snap_id IS NULL)"
            "   AND ("
            "        live.id IS NULL"
            "        OR snap.block_id IS NULL"
            "        OR live.content <> snap.content"
            "        OR live.metadata::text <> snap.metadata::text"
            "   )"
            " ORDER BY path",
        )
        try:
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, (snap_id, snap_id))
                    rows = cur.fetchall()
            return sorted({str(r[0]) for r in rows if r[0]})
        except Exception as exc:
            raise BlockStoreError(f"diff failed for snap_id={snap_id!r}: {exc}") from exc

    # ─── Workspace lock surface ───────────────────────────────────────────────

    def lock(self, *, blocking: bool = True, timeout: float = 30.0) -> Any:
        """Acquire an exclusive workspace-wide lock via the Postgres ``workspace_lock`` table.

        Uses ``INSERT … ON CONFLICT DO NOTHING`` within a transaction to
        simulate advisory locking. The returned object is a context manager;
        the lock row is deleted on ``__exit__``.

        Args:
            blocking: When ``True`` (default), poll until the lock is free or
                      *timeout* elapses.  When ``False``, raise
                      :class:`~mind_mem.mind_filelock.LockTimeout` immediately if
                      the lock is held.
            timeout:  Maximum seconds to wait when ``blocking=True``.

        Raises:
            BlockStoreError: On unexpected database errors.
        """
        import time

        from .mind_filelock import LockTimeout

        self._ensure_schema()
        pool = self._get_pool()
        lock_id = "workspace"
        holder = str(os.getpid())
        sql_acquire = _sql(
            self._schema,
            "INSERT INTO {s}.workspace_lock (lock_id, holder) VALUES (%s, %s) ON CONFLICT (lock_id) DO NOTHING",
        )
        sql_release = _sql(
            self._schema,
            "DELETE FROM {s}.workspace_lock WHERE lock_id = %s AND holder = %s",
        )

        deadline = time.monotonic() + timeout

        class _PgLock:
            def __init__(self_inner) -> None:
                pass

            def __enter__(self_inner) -> "_PgLock":
                while True:
                    try:
                        with pool.connection() as conn:
                            with conn.transaction():
                                with conn.cursor() as cur:
                                    cur.execute(sql_acquire, (lock_id, holder))
                                    acquired = cur.rowcount > 0
                        if acquired:
                            return self_inner
                    except Exception as exc:
                        raise BlockStoreError(f"lock acquire error: {exc}") from exc
                    if not blocking:
                        raise LockTimeout("Postgres workspace lock held by another process")
                    if time.monotonic() >= deadline:
                        raise LockTimeout(f"Timed out waiting for Postgres workspace lock after {timeout}s")
                    time.sleep(0.1)

            def __exit__(self_inner, *_: Any) -> None:
                try:
                    with pool.connection() as conn:
                        with conn.transaction():
                            conn.execute(sql_release, (lock_id, holder))
                except Exception as exc:
                    _log.debug("pg_advisory_lock_release_failed lock_id=%s: %s", lock_id, exc)  # best-effort release; non-fatal

        return _PgLock()

    # ─── Compatibility shim ───────────────────────────────────────────────────

    def list_files(self) -> list[str]:
        """Deprecated alias for :meth:`list_blocks` — removed in v4.0."""
        import warnings

        warnings.warn(
            "BlockStore.list_files() is deprecated; use list_blocks() instead. The alias will be removed in v4.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.list_blocks()

    # ─── Context manager / cleanup ────────────────────────────────────────────

    def close(self) -> None:
        """Close the underlying connection pool.

        Pools are shared process-wide via ``_pool_registry`` (keyed by
        ``(dsn, schema)``), so this also evicts the registry entry —
        otherwise a *different* PostgresBlockStore instance still holding
        the same (now-closed) pool object cached on ``self._pool`` would
        try to reuse it. The next ``_get_pool()`` call for this
        ``(dsn, schema)`` opens a fresh pool.
        """
        if self._pool is not None:
            key = (self._dsn, self._schema)
            try:
                self._pool.close()
            except Exception as exc:
                _log.debug("pg_pool_close_failed: %s", exc)
            with _pool_registry_lock:
                if _pool_registry.get(key) is self._pool:
                    del _pool_registry[key]
            self._pool = None

    def __enter__(self) -> "PostgresBlockStore":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
