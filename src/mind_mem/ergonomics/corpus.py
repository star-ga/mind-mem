# Copyright 2026 STARGA, Inc.
"""The admitted corpus and its governed block edges, as every ergonomics reader sees them.

Every reader here goes through :func:`mind_mem.admission.admit_read`, the
same egress decision ``recall`` and ``export_memory`` use, so a quarantined
or pending block never reaches an export, a view or a context bundle, and an
edge with a withheld endpoint is dropped rather than drawn.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from ..block_cas import record_digest


def admitted_blocks(workspace: str, *, surface: str) -> list[dict[str, Any]]:
    """The active blocks of *workspace* that admission lets *surface* serve, id order."""
    from ..admission import admit_read
    from ..storage import iter_blocks

    decision = admit_read(iter_blocks(workspace, active_only=True), workspace=workspace, surface=surface)
    return sorted((dict(b) for b in decision.admitted), key=lambda b: str(b.get("_id", "")))


def block_edges(workspace: str, ids: set[str]) -> list[tuple[str, str, str]]:
    """``(source, edge_type, target)`` for every causal-graph edge whose two ends are in *ids*, sorted.

    Opens the graph read-only: a missing graph has no edges, and reading never
    creates the index file, its schema or its WAL side files. A graph with no
    WAL file is fully checkpointed, so it is read as immutable; a graph whose
    writer has a WAL open is read with ``mode=ro``, which shares that WAL.
    """
    import sqlite3
    from pathlib import Path

    from ..causal_graph import _db_path

    path = Path(_db_path(workspace))
    if not path.is_file():
        return []
    try:
        settled = not Path(f"{path}-wal").exists()
        conn = sqlite3.connect(f"{path.as_uri()}?mode=ro{'&immutable=1' if settled else ''}", uri=True, timeout=5)
        try:
            rows = conn.execute("SELECT source_id, edge_type, target_id FROM causal_edges").fetchall()
        finally:
            conn.close()
    except sqlite3.Error:  # an unreadable graph has no edges to draw
        return []
    return sorted({(str(s), str(t), str(o)) for s, t, o in rows if s in ids and o in ids})


def block_text(block: dict[str, Any]) -> str:
    """The body of *block* as text: each content field's value, a list field as ``- item`` lines."""
    lines: list[str] = []
    for key, value in block.items():
        if str(key).startswith("_"):
            continue
        if isinstance(value, str):
            lines.append(value)
        elif isinstance(value, list):
            lines.extend(f"- {item}" for item in value if isinstance(item, str))
    return "\n".join(lines)


def evidence_hash(block: dict[str, Any]) -> str:
    """The record digest of *block*'s content fields (the same digest a governed write reads back)."""
    return record_digest(block)


def canonical_bytes(record: Any) -> bytes:
    """Canonical JSON bytes: sorted keys, no spaces, UTF-8."""
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
