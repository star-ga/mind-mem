"""v3.2.0 — read-replica routing for PostgresBlockStore.

Wraps a primary ``PostgresBlockStore`` with a pool of read replicas
so read-heavy MCP tools (``recall``, ``find_similar``,
``hybrid_search``, ``prefetch``) spread load across replicas while
writes always hit the primary.

Usage — ``mind-mem.json``::

    {
        "block_store": {
            "backend": "postgres",
            "dsn": "postgresql://mindmem@primary:5432/mindmem",
            "replicas": [
                "postgresql://mindmem@replica-1:5432/mindmem",
                "postgresql://mindmem@replica-2:5432/mindmem"
            ]
        }
    }

The replicated store is a transparent :class:`BlockStore` wrapper:

* ``get_all`` / ``get_by_id`` / ``search`` / ``list_blocks`` / ``diff``
  → route to a replica via round-robin.
* ``write_block`` / ``delete_block`` / ``snapshot`` / ``restore`` /
  ``lock`` → always go to the primary.

When a replica raises on a read, the wrapper falls back to the
primary (fail-open). A repeated-failure circuit breaker marks a
replica unhealthy after 3 consecutive failures so subsequent reads
skip it for a 30-second cool-down.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, cast

from .admission import require_admission, require_delete_admission, require_restore_admission
from .block_provenance import extract_provenance
from .block_store import BlockStore, PrimaryCreateMixin, undo_landing_on_error
from .block_store_postgres import PostgresBlockStore
from .observability import get_logger, metrics
from .recall_conditions import RecallConditions
from .schema_step import schema_step_is_off

_log = get_logger("postgres_replica")

_CIRCUIT_BREAKER_FAILURES = 3
_CIRCUIT_BREAKER_COOLDOWN_SECONDS = 30.0


@dataclass
class _ReplicaState:
    """Per-replica health state used by the circuit breaker."""

    store: PostgresBlockStore
    failure_count: int = 0
    cooling_until: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def healthy(self) -> bool:
        return time.time() >= self.cooling_until

    def record_failure(self) -> None:
        with self.lock:
            self.failure_count += 1
            if self.failure_count >= _CIRCUIT_BREAKER_FAILURES:
                self.cooling_until = time.time() + _CIRCUIT_BREAKER_COOLDOWN_SECONDS
                _log.warning(
                    "replica_unhealthy",
                    failure_count=self.failure_count,
                    cooldown_until=self.cooling_until,
                )

    def record_success(self) -> None:
        with self.lock:
            self.failure_count = 0
            self.cooling_until = 0.0


class ReplicatedPostgresBlockStore(PrimaryCreateMixin):
    """Read-replica-aware BlockStore wrapper.

    Constructed via :class:`mind_mem.storage.get_block_store` when the
    config declares ``block_store.replicas``. Reads route through the
    replicas; writes always hit the primary.
    """

    def __init__(
        self,
        primary_dsn: str,
        replica_dsns: list[str],
        *,
        schema: str = "mind_mem",
        workspace: str | None = None,
    ) -> None:
        if not replica_dsns:
            raise ValueError("ReplicatedPostgresBlockStore requires ≥1 replica DSN")
        self._primary = PostgresBlockStore(primary_dsn, schema=schema, workspace=workspace)
        self._replicas: list[_ReplicaState] = [
            _ReplicaState(PostgresBlockStore(dsn, schema=schema, workspace=workspace)) for dsn in replica_dsns
        ]
        self._rr_counter = 0
        self._rr_lock = threading.Lock()

    # ─── replica selection ───────────────────────────────────────────

    def _pick_replica(self) -> _ReplicaState | None:
        """Round-robin over healthy replicas. None when all are cooling."""
        n = len(self._replicas)
        with self._rr_lock:
            start = self._rr_counter
            self._rr_counter = (self._rr_counter + 1) % n
        for offset in range(n):
            idx = (start + offset) % n
            rep = self._replicas[idx]
            if rep.healthy:
                return rep
        return None

    def _adopt_primary_schema(self, rep: _ReplicaState) -> None:
        """Mark a replica's schema ready from the primary, which owns every DDL statement.

        A hot standby refuses DDL, so a replica store that ran its own
        ``_ensure_schema`` failed on its first read and every read fell back to
        the primary: the replica was never read. The standby already holds the
        schema the primary created (it streams), so only the flags the DDL step
        would have set are taken over.
        """
        if rep.store._schema_ready or schema_step_is_off():
            return
        self._primary._ensure_readable()  # a replica only reads
        rep.store._has_vector = self._primary._has_vector
        rep.store._vector_schema = getattr(self._primary, "_vector_schema", "public")  # the store default
        rep.store._schema_ready = True

    def _run_on_replica(self, method_name: str, *args, **kwargs) -> Any:
        """Route a read through a replica; fall back to primary on failure."""
        rep = self._pick_replica()
        if rep is None:
            metrics.inc("replica_all_cooling_fallback_primary")
            return getattr(self._primary, method_name)(*args, **kwargs)
        self._adopt_primary_schema(rep)  # outside the try: a primary failure is the primary's, not this replica's
        try:
            result = getattr(rep.store, method_name)(*args, **kwargs)
            rep.record_success()
            metrics.inc("replica_read_success")
            return result
        except Exception as exc:
            rep.record_failure()
            metrics.inc("replica_read_failure")
            _log.warning("replica_read_failed", method=method_name, error=str(exc))
            return getattr(self._primary, method_name)(*args, **kwargs)

    # ─── Read surface → replica ──────────────────────────────────────

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        return cast(list[dict[str, Any]], self._run_on_replica("get_all", active_only=active_only))

    def get_by_id(self, block_id: str) -> dict[str, Any] | None:
        return cast(dict[str, Any] | None, self._run_on_replica("get_by_id", block_id))

    def get_by_id_primary(self, block_id: str) -> dict[str, Any] | None:
        """Read one block from the primary: the read a door makes after its own write.

        A replica applies the log after the primary commits, so :meth:`get_by_id`
        can miss a write that returned a moment ago. A check that reads back what
        it wrote, or the digest a read-change-write expects, calls this one
        (:func:`mind_mem.read_own_write.get_by_id_current`).
        """
        return cast(dict[str, Any] | None, self._primary.get_by_id(block_id))

    def get_all_primary(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        """The list a check makes before a write, read from the primary (:func:`mind_mem.read_own_write.get_all_current`)."""
        return cast(list[dict[str, Any]], self._primary.get_all(active_only=active_only))

    def search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        return cast(list[dict[str, Any]], self._run_on_replica("search", query, limit=limit))

    def list_blocks(self) -> list[str]:
        return cast(list[str], self._run_on_replica("list_blocks"))

    def diff(self, snap_dir: str | None = None, *, snap_id: str | None = None) -> list[str]:
        return cast(list[str], self._run_on_replica("diff", snap_dir, snap_id=snap_id))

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
        # Read path: route to a replica (falls back to primary). Without
        # this delegation, recall(backend="hybrid") against a replicated
        # store raised AttributeError — vector recall was entirely broken
        # on the HA configuration.
        return cast(
            list[dict[str, Any]],
            self._run_on_replica(
                "hybrid_search",
                query,
                query_embedding=query_embedding,
                limit=limit,
                rrf_k=rrf_k,
                candidate_pool=candidate_pool,
                conditions=conditions,
            ),
        )

    # ─── Write surface → primary ─────────────────────────────────────

    @undo_landing_on_error
    def write_block(self, block: dict[str, Any], *, embedding: list[float] | None = None) -> str:
        # Enforced here as well as on the primary: this adapter is a
        # BlockStore in its own right, so a caller holding only the replica
        # must not get a laxer write surface than one holding the primary.
        require_admission(str(block.get("_id") or ""), status=block.get("Status"), provenance=extract_provenance(block))
        # Must forward `embedding`: the primary's signature accepts it, and
        # dropping it both raised TypeError for embedding-aware callers and
        # silently prevented embeddings from ever being stored (vector
        # recall permanently empty on replicated deployments).
        metrics.inc("replica_write_primary")
        return self._primary.write_block(block, embedding=embedding)

    def backfill_embedding(self, block_id: str, embedding: list[float]) -> None:
        # Write path (mutates the vector column) → primary. Without this,
        # `mm migrate-store --with-embeddings` raised AttributeError against
        # a replicated store.
        metrics.inc("replica_write_primary")
        self._primary.backfill_embedding(block_id, embedding)

    def ping(self, *, timeout: float = 5.0) -> dict[str, Any]:
        # Backend health = the authoritative (primary) connection.
        return cast(dict[str, Any], self._primary.ping(timeout=timeout))

    def delete_block(self, block_id: str) -> bool:
        """Route a delete to the primary, refusing an ungated one here.

        Enforced here as well as on the primary, for the same reason
        :meth:`write_block` enforces it: this adapter is a ``BlockStore``
        in its own right, so a caller holding only the replica must not
        get a laxer mutation surface than one holding the primary. It
        opens no scope and records no removal — the primary does both,
        so a delete leaves one chain record however it was reached.
        """
        require_delete_admission(str(block_id))
        metrics.inc("replica_write_primary")
        return self._primary.delete_block(block_id)

    def snapshot(
        self,
        snap_dir: str | None = None,
        *,
        snap_id: str | None = None,
        files_touched: list[str] | None = None,
    ) -> dict[str, Any]:
        return self._primary.snapshot(snap_dir, snap_id=snap_id, files_touched=files_touched)

    def restore(self, snap_dir: str | None = None, *, snap_id: str | None = None) -> None:
        """Route a restore to the primary, refusing an ungated one here.

        Enforced here as well as on the primary, for the same reason
        :meth:`write_block` and :meth:`delete_block` enforce it: this
        adapter is a ``BlockStore`` in its own right, so a caller holding
        only the replica must not get a laxer mutation surface than one
        holding the primary. Before this check the refusal was
        *inherited* — correct only for as long as ``self._primary`` is a
        store that enforces, which is a property of another class rather
        than of this one.

        It opens no scope and records nothing: the sanctioned caller
        (``apply_engine.restore_snapshot``) opens the RESTORE scope and
        the primary checks the same receipt, so a restore leaves exactly
        one chain record however it was reached — one door, checked
        twice.

        Raises:
            UngatedRestoreError: No RESTORE admission is open. Checked
                before the call is forwarded, so an ungated caller cannot
                reach the primary at all.
        """
        require_restore_admission(snap_dir if snap_dir is not None else str(snap_id))
        self._primary.restore(snap_dir, snap_id=snap_id)

    def lock(self, *, blocking: bool = True, timeout: float = 30.0) -> Any:
        return self._primary.lock(blocking=blocking, timeout=timeout)

    # ─── Protocol deprecation shim ──────────────────────────────────

    def list_files(self) -> list[str]:
        """Deprecated alias for :meth:`list_blocks` — removed in v4.0."""
        import warnings

        warnings.warn(
            "BlockStore.list_files() is deprecated; use list_blocks() instead. The alias will be removed in v4.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.list_blocks()


def build_from_config(config: dict, workspace: str | None = None) -> BlockStore:
    """Construct the right store shape based on ``block_store.replicas``.

    Returns ``PostgresBlockStore`` when no replicas are configured, or
    ``ReplicatedPostgresBlockStore`` when ``block_store.replicas`` is
    a non-empty list. Caller is the storage factory
    (:mod:`mind_mem.storage`).
    """
    bs_cfg = config.get("block_store", {}) if isinstance(config, dict) else {}
    if not isinstance(bs_cfg, dict):
        bs_cfg = {}
    primary_dsn = bs_cfg.get("dsn")
    if not primary_dsn:
        raise ValueError("block_store.dsn is required for the postgres backend")
    schema = bs_cfg.get("schema", "mind_mem")
    replicas = bs_cfg.get("replicas") or []
    if not isinstance(replicas, list):
        raise ValueError("block_store.replicas must be a list of DSN strings")
    replicas = [r for r in replicas if isinstance(r, str) and r.strip()]

    if replicas:
        return ReplicatedPostgresBlockStore(
            primary_dsn=primary_dsn,
            replica_dsns=replicas,
            schema=schema,
            workspace=workspace,
        )
    return PostgresBlockStore(primary_dsn, schema=schema, workspace=workspace)
