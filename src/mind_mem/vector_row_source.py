# Copyright 2026 STARGA, Inc.
"""The rows of the local vector index, and the source each one names.

One builder writes the row of a block for both vector producers
(``VectorBackend.index`` and ``rebuild_index``), so each local row holds the
block id, the file it came from and the digest of its current content
(:func:`mind_mem.recall_vector.source_content_digest`).

A build gives one row to one block id: a block whose id an earlier block of
the same build holds gets no row. The count is stored in the index, logged
with file and id (never the text), and reported by ``index_status``.

A row is served only bound to the file it names (:func:`bind_rows`): the
current block of that id in that file must give the digest the row holds, and
every served field is built from that block. A row with no digest, no file, a
file outside the workspace or another digest is withheld, counted per process
and workspace, and logged with file, id and leg (never the text). A search
whose provider gave rows and none bound answers with an empty carrier that says
so (``rows_withheld``): the engine then serves nothing, as it did when the
funnel withheld those rows, and does not scan in their place.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from . import left_out
from .bound_rows import bound as mark_bound
from .observability import get_logger, metrics
from .storage.corpus_files import pass_refusal

_log = get_logger("vector_row_source")

#: Key, in the local index and in the sqlite-vec metadata, of the count of blocks left out as duplicate ids.
DUPLICATE_KEY = "duplicate_ids"

#: The diagnostic of a vector index in which no row holds a digest (built before rows held one).
NO_DIGEST = "no_source_digest"
#: The reason, and the one sentence of each door, when rows were withheld because their block changed after the build.
CHANGED = "blocks_changed_after_vector_build"
CHANGED_SENTENCE = "Some blocks changed after the last vector build and stay out of the vector results until the next one."


def changed_message(workspace: str) -> str:
    """:data:`CHANGED_SENTENCE` and the command line that builds the vector index of *workspace* again."""
    from .module_spawn import module_command
    from .operator_text import command_hint

    command = module_command("mind_mem.recall_vector", "--index", "--workspace", workspace)
    return f"{CHANGED_SENTENCE} Build it with: {command_hint(*command.argv)}"


#: The largest ``k`` that a sqlite-vec ``vec0`` nearest-neighbour query takes.
VEC0_MAX_K = 4096

_withheld_lock = threading.Lock()
_withheld: dict[str, int] = {}
_call_withheld: ContextVar[list[int] | None] = ContextVar("mind_mem_vector_call_withheld", default=None)
_call_named: ContextVar[list[str] | None] = ContextVar("mind_mem_vector_call_named", default=None)
#: How many withheld rows the one warning names by file and id; it counts them all.
NAMED_ROWS = 10


@contextmanager
def withheld_in_call() -> Iterator[list[int]]:
    """Count, for one search call in this context, the rows that :func:`bind_rows` withholds, and of them those whose block changed."""
    seen: list[int] = [0, 0]
    named: list[str] = []
    token, names = _call_withheld.set(seen), _call_named.set(named)
    try:
        yield seen
    finally:
        _call_withheld.reset(token)
        _call_named.reset(names)
        if seen[0]:
            _log.warning("vector_rows_withheld", rows=seen[0], named=",".join(named))


def all_withheld(results: list[dict[str, Any]], withheld: int, changed: int = 0, workspace: str = "") -> list[dict[str, Any]]:
    """*results*, or an empty carrier that says so when every row was withheld; marked when a block changed after the build.

    A row withheld because its block changed is never silent: the reply carries
    :data:`CHANGED_SENTENCE` in its ``degraded`` marker, with no number, an empty
    reply too, so that it is a partial answer and never "nothing found".
    """
    from .hybrid_recall import RecallResults

    if not changed and (results or not withheld):
        return results
    marked = results if isinstance(results, RecallResults) else RecallResults(results)
    if withheld and not results:
        setattr(marked, "rows_withheld", withheld)  # noqa: B010 - a runtime field of this carrier only
    if changed:  # beside the marker of a leg that failed, never in its place
        from .hybrid_recall import _merge_leg_markers

        said = changed_message(workspace) if workspace else CHANGED_SENTENCE
        marked.degraded = _merge_leg_markers(marked.degraded, {"leg": "vector", "reason": CHANGED, "message": said})
    return marked


def changed_note(results: object) -> str | None:
    """:data:`CHANGED_SENTENCE` when *results* left out rows whose block changed after the vector build, else None."""
    marker = getattr(results, "degraded", None)
    reasons = str(marker.get("reason", "")).split(",") if isinstance(marker, dict) else []
    return CHANGED_SENTENCE if CHANGED in reasons else None


def vector_row(block: dict[str, Any], text: str | None = None) -> dict[str, Any]:
    """The row of *block* in a local vector index; *text* is the embedded text where the producer keeps it."""
    from .recall import get_block_type, get_excerpt
    from .recall_vector import source_content_digest

    bid = str(block.get("_id", "?"))
    row: dict[str, Any] = {
        "_id": bid,
        "type": get_block_type(bid),
        "excerpt": get_excerpt(block),
        "file": block.get("_source_file", "?"),
        "line": block.get("_line", 0),
        "status": block.get("Status", ""),
        "date": block.get("Date", ""),
        "source_digest": source_content_digest(block),
    }
    if text is not None:
        row["text"] = text
    return row


def unique_blocks(blocks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """*blocks* with each id's first block only, and the count left out; each left-out block is logged by file and id."""
    seen: dict[str, str] = {}
    kept: list[dict[str, Any]] = []
    for block in blocks:
        bid = str(block.get("_id", ""))
        if bid in seen:
            _log.warning("vector_duplicate_id", block_id=bid, file=str(block.get("_source_file", "?")), kept_file=seen[bid])
            metrics.inc("vector_duplicate_ids")
            continue
        seen[bid] = str(block.get("_source_file", "?"))
        kept.append(block)
    return kept, len(blocks) - len(kept)


def stored_duplicates(workspace: str) -> int:
    """The count of blocks the last vector build left out as duplicate ids, from the index each local form keeps."""
    from .file_share import read_text
    from .recall_vector import local_index_file

    try:
        recall_cfg = json.loads(read_text(os.path.join(workspace, "mind-mem.json"))).get("recall") or {}
    except (OSError, ValueError, AttributeError):
        recall_cfg = {}
    count = 0
    try:
        with open(local_index_file(workspace, recall_cfg.get("index_path", ".mind-mem-vectors")), encoding="utf-8") as fh:
            index = json.load(fh)
        if isinstance(index, dict):
            count = max(count, int(index.get(DUPLICATE_KEY) or 0))
    except (OSError, ValueError, TypeError):
        pass
    db = os.path.join(workspace, recall_cfg.get("sqlite_vec_db") or os.path.join(".mind-mem-index", "recall.db"))
    if os.path.isfile(db):
        try:
            with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
                row = conn.execute("SELECT value FROM vec_meta_info WHERE key = ?", (DUPLICATE_KEY,)).fetchone()
            count = max(count, int(row[0])) if row else count
        except (sqlite3.Error, ValueError, TypeError):
            pass
    return count


def _named_file(workspace: str, row: dict[str, Any]) -> str | None:
    """The workspace-relative file *row* names, or None when it names none or one outside the workspace."""
    source = row.get("_source_file") or row.get("file")
    if not isinstance(source, str) or not source or source == "?" or os.path.isabs(source):
        return None
    root = os.path.realpath(workspace)
    full = os.path.realpath(os.path.join(root, source))
    return source if full.startswith(root + os.sep) else None


def _withhold(workspace: str, row: dict[str, Any], changed: bool = False) -> None:
    key = os.path.realpath(workspace)
    with _withheld_lock:
        _withheld[key] = _withheld.get(key, 0) + 1
    metrics.inc("vector_rows_withheld_source_mismatch")
    if (seen := _call_withheld.get()) is not None:
        seen[0] += 1
        seen[1] += changed
    if (named := _call_named.get()) is not None and len(named) < NAMED_ROWS:
        named.append(_row_name(row))


def _row_name(row: dict[str, Any]) -> str:
    return f"{row.get('_source_file') or row.get('file') or ''}#{row.get('_id')}"


def withheld_count(workspace: str) -> int:
    """How many vector rows this process withheld for *workspace* (``index_status``)."""
    with _withheld_lock:
        return _withheld.get(os.path.realpath(workspace), 0)


def bind_rows(
    workspace: str, rows: list[dict[str, Any]], leg: str, sources: dict[Any, Any] | None = None, *, active_only: bool = False
) -> list[dict[str, Any]]:
    """Each row of *rows* bound to the current block of the file it names, in order; the rest withheld.

    A row holds its id, its file and its digest (``_source_digest``). A remote
    row (``_remote_vector``) keeps its source keys for the admission that the
    caller runs; a local row leaves with the keys it had and no digest. Every
    served field is built from the current block. With *active_only*, a row
    whose current block is not active is left out. *sources* shares the file
    reads of one query among several calls.
    """
    from .content_lifecycle import content_identity, live_content_blocks
    from .recall import get_block_type, get_excerpt
    from .recall_vector import source_content_digest

    known: dict[Any, Any] = sources if sources is not None else {}
    checked: list[tuple[dict[str, Any], str | None]] = []
    for row in rows:
        source, bid, digest = _named_file(workspace, row), row.get("_id"), row.get("_source_digest")
        ok = source is not None and isinstance(bid, str) and bool(bid) and isinstance(digest, str) and len(digest) == 64
        checked.append((row, source if ok else None))
    unread = sorted({s for _row, s in checked if s is not None and ("file", s) not in known})
    for source in unread:
        known[("file", source)] = True
        try:
            for identity, block in live_content_blocks(workspace, blocks=[{"_id": "", "file": source}]).items():
                known.setdefault(identity, block)
        except Exception as exc:  # a refusal is the answer; an unreadable file serves no row, and the answer says so
            pass_refusal(exc)
            left_out.note(source)
            _log.warning("vector_row_source_unreadable", file=source, error=type(exc).__name__)
    bound: list[dict[str, Any]] = []
    withheld: list[str] = []
    for row, source in checked:
        key = content_identity({**row, "file": source}) if source is not None else None
        current = known.get(key) if key is not None else None
        if current is None or source_content_digest(current) != row.get("_source_digest"):
            _withhold(workspace, row, changed=current is not None)
            withheld.append(_row_name(row))
            continue
        out = dict(row)
        out.update({"_id": current.get("_id"), "type": get_block_type(str(current.get("_id", ""))), "excerpt": get_excerpt(current)})
        out.update({"file": source, "line": current.get("_line", 0), "status": current.get("Status", current.get("status", ""))})
        if row.get("_remote_vector") is True:
            out.update({"date": current.get("Date", current.get("date", "")), "_source_file": source})
        else:
            out.pop("_source_digest", None)
            if "Date" in out:
                out["Date"] = current.get("Date", current.get("date", ""))
            for field, names in (("speaker", ("Speaker", "speaker")), ("DiaID", ("DiaID",))):
                value = next((current[n] for n in names if current.get(n)), None) if field in out else None
                if value is not None:
                    out[field] = value
                else:
                    out.pop(field, None)
        if active_only and out["status"] != "active":
            continue  # the current block is not active: an edited row status never lets it through
        bound.append(mark_bound(out, current))  # the exit takes it with no second read
    if withheld and _call_withheld.get() is None:
        named = ",".join(withheld[:NAMED_ROWS])
        _log.warning("vector_rows_withheld", rows=len(withheld), leg=leg, named=named)  # no search call around this bind
    return bound


def bind_first(workspace: str, rows: list[dict[str, Any]], limit: int, leg: str, *, active_only: bool = False) -> list[dict[str, Any]]:
    """The first *limit* rows of the ranked *rows* that bind; a withheld row leaves its slot to the next one."""
    kept: list[dict[str, Any]] = []
    sources: dict[Any, Any] = {}
    start = 0
    while len(kept) < limit and start < len(rows):
        take = rows[start : start + limit - len(kept)]
        start += len(take)
        kept += bind_rows(workspace, take, leg, sources, active_only=active_only)
    return kept


def bind_boosted(
    workspace: str, rows: list[dict[str, Any]], limit: int, leg: str, boost: Callable[[str], float], top: float, *, active_only: bool
) -> list[dict[str, Any]]:
    """The first *limit* rows of *rows* (ranked by score with no status boost) once bound and boosted by their current block.

    Rows are bound in rank order until *limit* are bound and the next row,
    boosted by the largest factor *top*, could not reach the *limit*-th boosted
    score. Each bound row's score is then multiplied by ``boost(status)`` of its
    current block, never the row's own status, and the rows are sorted again.
    """
    kept: list[dict[str, Any]] = []
    sources: dict[Any, Any] = {}
    start = 0
    while start < len(rows):
        if len(kept) >= limit:
            edge = sorted((row["score"] * boost(row["status"]) for row in kept), reverse=True)[limit - 1]
            if rows[start]["score"] * top < edge:  # no unbound row can still enter the first *limit*
                break
        take = rows[start : start + max(limit - len(kept), 1)]
        start += len(take)
        kept += bind_rows(workspace, take, leg, sources, active_only=active_only)
    for row in kept:
        row["score"] = round(row["score"] * boost(row["status"]), 4)
    kept.sort(key=lambda row: row["score"], reverse=True)
    return kept[:limit]


def _vec_rows(found: list[tuple[str, float]], meta: dict[str, Any], seen: set[str]) -> list[dict[str, Any]]:
    """The rows of the sqlite-vec hits *found* not seen yet, from their metadata; the row status decides nothing."""
    fresh = []
    for block_id, distance in found:
        block = meta.get(block_id, {})
        if block_id in seen:
            continue
        seen.add(block_id)
        row = {"_id": block_id, "type": block.get("type", "unknown"), "score": round(1.0 - distance / 2.0, 4)}
        row.update(excerpt=block.get("excerpt", ""), file=block.get("file", "?"), line=block.get("line", 0))
        fresh.append({**row, "status": block.get("status", ""), "_source_digest": block.get("source_digest")})
    return fresh


def nearest_bound(
    workspace: str, conn: Any, query: bytes, meta: dict[str, Any], limit: int, k: int, active_only: bool
) -> list[dict[str, Any]]:
    """The first *limit* sqlite-vec hits that bind, nearest first.

    ``k`` widens until *limit* rows bind or the table has no more, up to
    :data:`VEC0_MAX_K`. Past that, every row not seen yet is ranked by the
    same distance with no ``k``; *active_only* is decided by each current
    block when its row is bound, never by the row's own status.
    """
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    sources: dict[Any, Any] = {}
    k = min(k, VEC0_MAX_K)
    while True:
        sql = "SELECT block_id, distance FROM vec_blocks WHERE embedding MATCH ? AND k = ? ORDER BY distance"
        found = conn.execute(sql, (query, k)).fetchall()
        results += bind_rows(workspace, _vec_rows(found, meta, seen), "sqlite_vec", sources, active_only=active_only)
        if len(results) >= limit or len(found) < k:
            return results[:limit]
        if k == VEC0_MAX_K:
            break
        k = min(k * 2, VEC0_MAX_K)
    rest = [bid for bid in meta if bid not in seen]  # with active_only, the bind keeps the active current blocks
    ranked: list[tuple[str, float]] = []
    for at in range(0, len(rest), 500):
        part = rest[at : at + 500]
        sql = f"SELECT block_id, vec_distance_l2(embedding, ?) FROM vec_blocks WHERE block_id IN ({','.join('?' * len(part))})"  # nosec B608
        ranked += conn.execute(sql, (query, *part)).fetchall()
    ranked.sort(key=lambda hit: hit[1])
    for at in range(0, len(ranked), limit):
        if len(results) >= limit:
            break
        results += bind_rows(workspace, _vec_rows(ranked[at : at + limit], meta, seen), "sqlite_vec", sources, active_only=active_only)
    return results[:limit]


def no_digest_reply(backend: Any, workspace: str, leg: str) -> list[dict[str, Any]]:
    """The reply of a vector index in which no row holds a digest: nothing served, named and marked, never silent.

    The decision reads the index state only, never the query or a hit.
    """
    from .hybrid_recall import RecallResults

    backend.last_index_diagnostic = NO_DIGEST
    _log.warning("vector_index_has_no_source_digest", workspace=workspace, leg=leg, remedy="rebuild the vector index")
    marked = RecallResults([])
    marked.degraded = {"leg": "vector", "reason": NO_DIGEST, "index_shape": leg}
    return marked


__all__ = [
    "CHANGED",
    "CHANGED_SENTENCE",
    "DUPLICATE_KEY",
    "NO_DIGEST",
    "VEC0_MAX_K",
    "all_withheld",
    "bind_first",
    "bind_rows",
    "changed_note",
    "nearest_bound",
    "no_digest_reply",
    "stored_duplicates",
    "unique_blocks",
    "vector_row",
    "withheld_count",
    "withheld_in_call",
]
