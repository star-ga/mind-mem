"""v4 block metadata + schema-validation hooks.

Closes two round-4 audit asks at once:

  - DeepSeek's prior-art borrow: ChromaDB-style ``BlockMetadata``
    (key→value tags + TTL + tenant tags) for production-grade data
    management without touching the core recall path.
  - Grok's prior-art borrow: Weaviate-style ``schema validation
    hooks`` so callers can enforce per-kind invariants pre-write.

Two independent surfaces in one module because they share the same
``block_metadata`` table:

    block_metadata(block_id, tags JSON, ttl_seconds, created_at,
                   PRIMARY KEY(block_id))

API:
    set_block_metadata(workspace, block_id, tags, ttl_seconds=None)
    get_block_metadata(workspace, block_id) -> BlockMetadata | None
    delete_block_metadata(workspace, block_id)
    list_blocks_by_tag(workspace, key, value, limit) -> [block_id]

    register_schema_validator(kind, fn)
    validate_block(kind, payload) -> SchemaValidationResult

Schema validators are pure functions — caller provides them; v4 only
wires registration + dispatch. Returning ``ok=True`` allows the
write; ``ok=False`` rejects with the supplied reason. This keeps the
v3 propose/approve flow authoritative for *what* gets written; this
module only adds a programmatic gate before the propose call.

Vocabulary-bound fields (Group E, ``v4.vocabulary``): when that flag is
also on, :func:`validate_block` (given a ``workspace``) and
:func:`set_block_metadata` additionally check field values against the
workspace's controlled vocabularies (see :mod:`mind_mem.v4.vocabulary`).
Reject-mode violations fail the validation / raise
:class:`~mind_mem.v4.vocabulary.OutOfVocabularyError`; flag-mode
violations are reported but do not block. No vocabulary declared —
or the flag off — means no restriction (backward compatible).

Feature-flag gated under ``v4.block_metadata``.

Copyright STARGA, Inc.
"""

from __future__ import annotations

import datetime as _dt
import json
import sqlite3
import threading
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..observability import get_logger
from ..path_redact import public_cause
from ..private_files import connect_private, make_dirs
from . import vocabulary as _vocabulary
from .feature_flags import is_enabled_for_workspace, require_enabled, require_enabled_for_workspace

__all__ = [
    "FLAG",
    "BlockMetadata",
    "SchemaValidationResult",
    "SchemaValidator",
    "ensure_metadata_schema",
    "set_block_metadata",
    "get_block_metadata",
    "delete_block_metadata",
    "list_blocks_by_tag",
    "register_schema_validator",
    "validate_block",
    "available_validators",
]


_log = get_logger("v4.block_metadata")

FLAG: str = "block_metadata"


def _vocabulary_violations(
    workspace: str | Path,
    fields: dict[str, Any],
) -> list[_vocabulary.VocabularyViolation]:
    """Run the workspace vocabulary check when ``v4.vocabulary`` is on.

    Returns ``[]`` when the flag is off or nothing is declared — the
    vocabulary layer is strictly additive.
    """
    if not is_enabled_for_workspace(str(workspace), _vocabulary.FLAG):
        return []
    return _vocabulary.validate_workspace_fields(workspace, fields)


@dataclass(frozen=True)
class BlockMetadata:
    """Key-value metadata + optional TTL on a block.

    ``created_at`` is stable across upserts; ``updated_at`` advances on
    every :func:`set_block_metadata` call. Audit/governance callers
    that want "first-touch" timestamps read ``created_at``; tools
    sorting by recency read ``updated_at``.
    """

    block_id: str
    tags: dict[str, str]
    ttl_seconds: int | None
    created_at: str
    updated_at: str = ""


@dataclass(frozen=True)
class SchemaValidationResult:
    ok: bool
    reason: str = ""


SchemaValidator = Callable[[dict[str, Any]], SchemaValidationResult]

_validators: dict[str, SchemaValidator] = {}
_validator_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_SCHEMA_SQL: str = """
CREATE TABLE IF NOT EXISTS block_metadata (
    block_id     TEXT PRIMARY KEY,
    tags         TEXT NOT NULL,
    ttl_seconds  INTEGER,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);
"""

# After the migration: an index on a column that an older table does not have yet can not be made.
_INDEX_SQL: str = """
CREATE INDEX IF NOT EXISTS idx_block_metadata_created
    ON block_metadata (created_at);
CREATE INDEX IF NOT EXISTS idx_block_metadata_updated
    ON block_metadata (updated_at);
"""


# Older databases (pre-round-4) may have the table without ``updated_at``.
# Idempotent migration runs at every ``ensure_metadata_schema`` call; the
# ALTER is wrapped in a try/except since SQLite raises ``OperationalError``
# when the column already exists.
_MIGRATION_SQL: str = "ALTER TABLE block_metadata ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''"


# Every connection below is opened as ``closing(sqlite3.connect(...))``
# wrapping an inner ``with conn:``, and the nesting order is load-bearing.
#
# A connection used directly as a context manager commits (or, on an
# exception, rolls back) and then leaves the handle OPEN — its ``__exit__``
# does exactly that and nothing more. Refcounting does not clean up
# afterwards either: a ``sqlite3.Connection`` holds a prepared-statement
# cache which holds the connection back, so every connection sits in a
# reference cycle and is reclaimed only if and when the cyclic collector
# happens to run. Until then the process keeps descriptors on ``index.db``
# and on its ``-wal`` / ``-shm`` sidecars — a descriptor leak on every
# platform, and on Windows an open handle also makes ``os.unlink`` /
# ``rmdir`` on the workspace fail.
#
# ``closing`` on the outside and the transaction context on the inside means
# the inner block commits-or-rolls-back FIRST and the close happens after.
# The reverse order would be a correctness bug: ``close()`` never commits,
# so closing first would silently discard the transaction.


def ensure_metadata_schema(workspace: str | Path) -> None:
    """Idempotent. Creates the ``block_metadata`` table and runs in-place
    migrations for pre-round-4 schemas missing ``updated_at``."""
    require_enabled(FLAG)
    db = Path(workspace) / "index.db"
    if not db.parent.is_dir():
        make_dirs(db.parent)
    with closing(connect_private(db, timeout=30)) as conn:
        with conn:
            conn.executescript(_SCHEMA_SQL)
            try:
                conn.execute(_MIGRATION_SQL)
            except sqlite3.OperationalError:
                # Column already exists — newer schema; nothing to do.
                pass
            conn.executescript(_INDEX_SQL)
            conn.commit()


# ---------------------------------------------------------------------------
# Metadata read/write
# ---------------------------------------------------------------------------


def set_block_metadata(
    workspace: str | Path,
    block_id: str,
    tags: dict[str, str] | None = None,
    *,
    ttl_seconds: int | None = None,
) -> BlockMetadata:
    """Upsert metadata for a block. Empty tags + no TTL is a valid
    "block exists, no extras" record (matches Chroma semantics).

    Uses ``INSERT ... ON CONFLICT DO UPDATE`` so ``created_at`` is
    preserved across updates — the original creation time is
    audit-relevant. ``updated_at`` advances on every call.

    When ``v4.vocabulary`` is enabled, tag values are checked against
    the workspace's controlled vocabularies: reject-mode violations
    raise :class:`~mind_mem.v4.vocabulary.OutOfVocabularyError` before
    anything is written; flag-mode violations log a warning and the
    write proceeds.
    """
    require_enabled(FLAG)
    ensure_metadata_schema(workspace)
    safe_tags = {str(k): str(v) for k, v in (tags or {}).items()}
    violations = _vocabulary_violations(workspace, safe_tags)
    rejects = _vocabulary.rejections(violations)
    if rejects:
        raise _vocabulary.OutOfVocabularyError(rejects)
    for v in _vocabulary.flagged(violations):
        _log.warning("vocabulary_flagged", block_id=block_id, field=v.field, value=v.value)
    now = _dt.datetime.now(_dt.timezone.utc).isoformat()
    db = Path(workspace) / "index.db"
    with closing(connect_private(db, timeout=30)) as conn:
        with conn:
            conn.execute(
                "INSERT INTO block_metadata "
                "(block_id, tags, ttl_seconds, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(block_id) DO UPDATE SET "
                "tags = excluded.tags, "
                "ttl_seconds = excluded.ttl_seconds, "
                "updated_at = excluded.updated_at",
                (block_id, json.dumps(safe_tags), ttl_seconds, now, now),
            )
            # Pull the canonical created_at back out so the returned
            # dataclass reflects the persisted (potentially older) timestamp.
            row = conn.execute(
                "SELECT created_at, updated_at FROM block_metadata WHERE block_id = ?",
                (block_id,),
            ).fetchone()
            conn.commit()
    created_at = row[0] if row else now
    updated_at = row[1] if row else now
    return BlockMetadata(
        block_id=block_id,
        tags=safe_tags,
        ttl_seconds=ttl_seconds,
        created_at=created_at,
        updated_at=updated_at,
    )


def get_block_metadata(workspace: str | Path, block_id: str) -> BlockMetadata | None:
    require_enabled(FLAG)
    db = Path(workspace) / "index.db"
    if not db.is_file():
        return None
    with closing(connect_private(db, timeout=30)) as conn:
        with conn:
            if not _table_exists(conn, "block_metadata"):
                return None
            # ``updated_at`` may be missing on pre-round-4 schemas that
            # haven't run the migration yet — fall back to ``created_at``.
            cols = {row[1] for row in conn.execute("PRAGMA table_info(block_metadata)")}
            has_updated = "updated_at" in cols
            select = (
                "SELECT block_id, tags, ttl_seconds, created_at, updated_at FROM block_metadata WHERE block_id = ?"
                if has_updated
                else "SELECT block_id, tags, ttl_seconds, created_at FROM block_metadata WHERE block_id = ?"
            )
            row = conn.execute(select, (block_id,)).fetchone()
    if row is None:
        return None
    try:
        tags = json.loads(row[1]) if row[1] else {}
    except json.JSONDecodeError:
        tags = {}
    updated_at = row[4] if (has_updated and len(row) > 4 and row[4]) else row[3]
    return BlockMetadata(
        block_id=row[0],
        tags=tags if isinstance(tags, dict) else {},
        ttl_seconds=int(row[2]) if row[2] is not None else None,
        created_at=row[3],
        updated_at=updated_at,
    )


def delete_block_metadata(workspace: str | Path, block_id: str) -> bool:
    require_enabled(FLAG)
    db = Path(workspace) / "index.db"
    if not db.is_file():
        return False
    with closing(connect_private(db, timeout=30)) as conn:
        with conn:
            if not _table_exists(conn, "block_metadata"):
                return False
            cursor = conn.execute("DELETE FROM block_metadata WHERE block_id = ?", (block_id,))
            # Read rowcount while the connection is still open. It is fixed
            # the moment the DELETE executes, so the value is unchanged —
            # this just keeps the result off a cursor whose connection has
            # since been closed.
            deleted = cursor.rowcount > 0
            conn.commit()
    return deleted


def list_blocks_by_tag(
    workspace: str | Path,
    key: str,
    value: str,
    *,
    limit: int = 100,
) -> list[str]:
    """Return block IDs whose metadata tags contain key=value.

    *key* is the whole name of the tag, never a path into it. Empty
    list when the schema is missing, when ``limit`` is non-positive,
    or when no rows match.
    """
    require_enabled(FLAG)
    if int(limit) <= 0:
        return []
    db = Path(workspace) / "index.db"
    if not db.is_file():
        return []
    with closing(connect_private(db, timeout=30)) as conn:
        with conn:
            if not _table_exists(conn, "block_metadata"):
                return []
            rows = conn.execute(
                # By the name itself, not by a JSON path: a dot or a quote in a tag name is part of the name.
                "SELECT block_id FROM block_metadata WHERE EXISTS "
                "(SELECT 1 FROM json_each(block_metadata.tags) AS tag WHERE tag.key = ? AND tag.value = ?) LIMIT ?",
                (key, value, int(limit)),
            ).fetchall()
    return [r[0] for r in rows]


# ---------------------------------------------------------------------------
# Schema validators
# ---------------------------------------------------------------------------


def register_schema_validator(kind: str, fn: SchemaValidator) -> None:
    """Register a validator for ``kind``. Replaces any existing one."""
    require_enabled(FLAG)
    with _validator_lock:
        _validators[kind] = fn


def validate_block(
    kind: str,
    payload: dict[str, Any],
    *,
    workspace: str | Path | None = None,
) -> SchemaValidationResult:
    """Run the validator for ``kind`` against ``payload``.

    Returns ``ok=True`` when no validator is registered (open by
    default — callers register validators only for kinds they want to
    constrain). Validator exceptions are caught and reported as
    ``ok=False`` so the recall path can continue cleanly.

    When ``workspace`` is given and ``v4.vocabulary`` is enabled, the
    payload (plus the implicit ``block_kind`` field, set to ``kind``
    unless the payload carries its own) is additionally checked against
    the workspace's controlled vocabularies. Reject-mode violations
    return ``ok=False``; flag-mode violations keep ``ok=True`` with a
    ``vocabulary_flagged: ...`` reason so callers can surface them.
    """
    # With an explicit workspace, the metadata flag belongs to that workspace.  Direct callers must not be able to
    # select A while this process happens to have B in its ambient environment.
    if workspace is None:
        require_enabled(FLAG)
    else:
        require_enabled_for_workspace(str(workspace), FLAG)
    with _validator_lock:
        fn = _validators.get(kind)
    if fn is None:
        result = SchemaValidationResult(ok=True, reason="no_validator")
    else:
        try:
            result = fn(payload)
        except Exception as exc:
            return SchemaValidationResult(ok=False, reason=f"validator_raised: {public_cause(exc)}")
        if not isinstance(result, SchemaValidationResult):
            return SchemaValidationResult(ok=False, reason="validator_returned_wrong_type")
    if not result.ok or workspace is None:
        return result

    fields = dict(payload)
    fields.setdefault("block_kind", kind)
    violations = _vocabulary_violations(workspace, fields)
    rejects = _vocabulary.rejections(violations)
    if rejects:
        return SchemaValidationResult(ok=False, reason="vocabulary: " + "; ".join(v.message() for v in rejects))
    flags = _vocabulary.flagged(violations)
    if flags:
        return SchemaValidationResult(ok=True, reason="vocabulary_flagged: " + "; ".join(v.message() for v in flags))
    return result


def available_validators() -> list[str]:
    """Return every registered kind."""
    require_enabled(FLAG)
    with _validator_lock:
        return list(_validators.keys())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
        (name,),
    ).fetchone()
    return row is not None
