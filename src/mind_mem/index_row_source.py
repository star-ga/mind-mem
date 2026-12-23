# Copyright 2026 STARGA, Inc.
"""Serve an indexed row only while the file it names still holds that row.

The index is a cache of the corpus. A full-text row can stop being the row the
indexer would write now in ways that file state (size and ``mtime_ns``) does
not show: a hand edit of ``recall.db``, or a corpus edit that keeps the size
and the time. So each indexed leg checks the rows it matched before they are
ranked: the matched full-text row and its ``blocks`` row must equal the rows
the indexer derives now, with the same functions, from the block of that id in
the file that the hit names, read through the read path of the store. A row
that differs, or whose file this path cannot read, is withheld. The reply
carries no count or warning for it (each would tell the caller that text
outside its reach matched); the count goes to ``index_status`` and one log
line names the file and the id, never the text. A fact card row is compared
with the card of the same number that :func:`~mind_mem.extractor.extract_facts`
derives now from its parent.

The check runs on the fetched candidates, before any cut: when it withholds a
row from a full fetch, the fetch is widened until it holds as many current
rows as it was asked for or the table has no more, so a withheld row leaves
its slot to the next one. Nothing is cached across queries.

This module also holds the two row builders the indexer and the check share
(:func:`_extract_fts_fields` and :func:`fact_cards`), so the check is never a
second copy of the build rule, and the two candidate helpers of the indexed
query that run their own full-text fetch.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from . import store_unavailable
from .extractor import extract_facts
from .observability import get_logger, metrics
from .recall import SEARCH_FIELDS, _parse_speaker_from_tags, normalise_tags

_log = get_logger("index_row_source")

#: The searchable columns of every full-text table, in ``_extract_fts_fields`` order.
FTS_FIELDS = ("statement", "title", "name", "description", "tags", "context", "all_text")

_withheld_lock = threading.Lock()
_withheld: dict[str, int] = {}

#: The sources read during ONE indexed query, by workspace, shared by its legs and dropped when it ends.
_query_sources: ContextVar[dict[str, dict[Any, dict[str, Any] | None]] | None] = ContextVar("mind_mem_index_query_sources", default=None)
#: The rows withheld during ONE indexed query, by table, and the first few by file and id: logged once when it ends.
_query_withheld: ContextVar[dict[str, Any] | None] = ContextVar("mind_mem_index_query_withheld", default=None)
#: How many withheld rows the one warning names by file and id; it counts them all.
NAMED_ROWS = 10


@contextmanager
def query_scope() -> Iterator[None]:
    """Share the file reads of the row check among the legs of one query; one warning names what it withheld."""
    token, tally = _query_sources.set({}), _query_withheld.set({"tables": {}, "named": [], "kept": set()})
    try:
        yield
    finally:
        withheld = _query_withheld.get() or {"tables": {}, "named": []}
        _query_sources.reset(token)
        _query_withheld.reset(tally)
        _warn_withheld(withheld)


def _warn_withheld(withheld: dict[str, Any]) -> None:
    tables: dict[str, int] = withheld["tables"]
    if tables:
        named = ",".join(withheld["named"])
        _log.warning("index_rows_withheld", rows=sum(tables.values()), tables=",".join(sorted(tables)), named=named)


def _identity(want: dict[str, Any]) -> Any:
    """The key of a wanted row: its source-bound identity, or ``("store", "", id)`` for a row of a store with no file."""
    from .content_lifecycle import content_identity

    return ("store", "", want["_id"]) if not want["file"] else content_identity(want)


def _sources(workspace: str, wanted: list[dict[str, Any]]) -> dict[Any, dict[str, Any] | None]:
    """The current block of each wanted ``(namespace, file, id)``, None when the file holds none.

    A row of a configured store that is not Markdown has no file: its current
    block is the store's block of that id, read once for the query.
    """
    from .content_lifecycle import content_identity, live_content_blocks

    shared = _query_sources.get()
    known = shared.setdefault(os.path.realpath(workspace), {}) if shared is not None else {}
    if any(not w["file"] and _identity(w) not in known for w in wanted):
        for block in _store_blocks(workspace):
            known.setdefault(("store", "", str(block.get("_id", ""))), block)
        for w in wanted:
            if not w["file"]:
                known.setdefault(_identity(w), None)
    files = {w["file"] for w in wanted if w["file"] and content_identity(w) not in known}
    if files:
        try:
            read = live_content_blocks(workspace, blocks=[{"_id": "", "file": f} for f in sorted(files)])
        except Exception as exc:  # a source that cannot be read now: its rows are withheld, never served unchecked
            store_unavailable.pass_refusal(exc, _query_withheld.get())
            read = {}
        for identity, block in read.items():
            if identity[1] in files:
                known.setdefault(identity, block)
        for w in wanted:
            if w["file"]:
                known.setdefault(content_identity(w), None)
    return known


def _store_blocks(workspace: str) -> list[dict[str, Any]]:
    """Every block of the configured store, as the indexer reads it; none when it cannot be read."""
    from .request_context import context_config_for
    from .storage import iter_blocks

    bound = context_config_for(workspace)
    try:
        return [b for b in iter_blocks(workspace, config=dict(bound) if bound is not None else None) if not b.get("file")]
    except Exception as exc:  # a store that cannot be read now: its rows are withheld, never served unchecked
        store_unavailable.pass_refusal(exc, _query_withheld.get())
        return []


def _as_text(value: object) -> str:
    """A field value as index text: list items one per line, anything else via str()."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "\n".join(_as_text(v) for v in value)
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, default=str)
    return str(value)


def _extract_fts_fields(block: dict) -> dict:
    """Extract FTS5 column values from a block.

    Every column is bound as text: a list-valued field (``Statement:\\n- a\\n- b``)
    is indexed one item per line instead of failing the whole build.
    """

    def field(*names: str) -> str:
        for name in names:
            text = _as_text(block.get(name))
            if text:
                return text
        return ""

    return {
        "statement": field("Statement"),
        "title": field("Title", "Name"),
        "name": field("Name"),
        "description": field("Description", "Summary"),
        "tags": normalise_tags(block.get("Tags", "") or block.get("Keywords", "")),
        "context": field("Context", "Rationale"),
        "all_text": " ".join(_as_text(block.get(f)) for f in SEARCH_FIELDS if block.get(f)),
    }


def fact_cards(block: dict, bid: str) -> list[tuple[str, dict, dict]]:
    """``(fact_id, card, fact_block)`` for each atomic fact card the indexer writes for *block*."""
    statement = _as_text(block.get("Statement"))
    if not statement or len(statement) <= 15:
        return []
    speaker = _parse_speaker_from_tags(normalise_tags(block.get("Tags", "")))
    block_date = block.get("Date", "")
    try:
        facts = extract_facts(statement, speaker=speaker, date=block_date, source_id=bid)
    except (ValueError, TypeError):
        return []
    out = []
    for i, card in enumerate(facts):
        fact_id = f"{bid}::F{i + 1}"
        fact_tags = card.get("type", "FACT")
        if card.get("speaker"):
            fact_tags += f", {card['speaker']}"
        fact_block = {
            "Statement": card["content"],
            # NOT the parent's text.
            #
            # d487549 copied the whole parent statement into this card's
            # Context so a card would stay reachable by the language it was
            # extracted from -- a real problem: a turn reading "my internet
            # speed has been really good ... I upgraded to 500 Mbps" yields
            # the card "upgraded to 500 Mbps about three weeks ago", which
            # carries none of "speed", "internet" or "plan".
            #
            # Measured, that cure was far worse. On one LongMemEval haystack
            # the fact surface went from 14,426 indexed characters to
            # 448,559 (31x) and the database from 4 KB to 5.2 MB, because a
            # card's searchable text grew from 37 characters to 1,221 -- the
            # card became a COPY of its parent. Which is also why it stopped
            # working: a card that contains its parent's words can only
            # match when the parent already matched, so the small-to-big
            # injection branch below has nothing left to contribute. On a
            # 488-parent corpus injections went 338 to 0. No recall gain was
            # measured in exchange.
            #
            # The parent's language is already searchable on the parent
            # surface, which is queried separately. A card earns its place by
            # being SMALL and specific; making it big is the one thing that
            # cannot help.
            "Tags": fact_tags,
            "Date": card.get("date", block_date),
            "Status": block.get("Status", "active"),
            "_id": fact_id,
            "_parent_id": bid,
        }
        out.append((fact_id, card, fact_block))
    return out


def _canonical(block: dict) -> Any:
    return json.loads(json.dumps({k: v for k, v in block.items() if k != "_source_file"}, default=str))


def _expected(current: dict | None, block_id: str) -> tuple[tuple[str, ...], Any] | None:
    """The full-text fields and the ``blocks`` row the indexer writes now for *block_id*."""
    if current is None:
        return None
    if "::F" not in block_id:
        fields = _extract_fts_fields(current)
        return tuple(fields[f] for f in FTS_FIELDS), _canonical(current)
    for fact_id, _card, fact_block in fact_cards(current, block_id.split("::F", 1)[0]):
        if fact_id == block_id:
            fields = _extract_fts_fields(fact_block)
            return tuple(fields[f] for f in FTS_FIELDS), _canonical(fact_block)
    return None


def _matched_fields(conn: sqlite3.Connection, table: str, rowids: list[int]) -> dict[int, tuple[str, ...]]:
    out: dict[int, tuple[str, ...]] = {}
    cols = ", ".join(FTS_FIELDS)
    for start in range(0, len(rowids), 500):
        chunk = rowids[start : start + 500]
        marks = ",".join("?" for _ in chunk)
        for row in conn.execute(f"SELECT rowid, {cols} FROM {table} WHERE rowid IN ({marks})", chunk):  # nosec B608 -- table is a module literal or a validated generated name; values are bound
            out[int(row[0])] = tuple("" if v is None else str(v) for v in row[1:])
    return out


def _keep_current(
    workspace: str, table: str, rows: Sequence[sqlite3.Row], fields_ok: Callable[[sqlite3.Row, tuple[str, ...]], bool]
) -> list[sqlite3.Row]:
    """The rows whose ``json_blob`` (and, by *fields_ok*, matched fields) are what the indexer writes now; the rest counted and logged."""

    wanted = [{"_id": str(r["id"]).split("::F", 1)[0], "file": r["file"]} for r in rows]
    sources = _sources(workspace, wanted)
    kept: list[sqlite3.Row] = []
    tally = _query_withheld.get()
    withheld: dict[str, Any] = tally if tally is not None else {"tables": {}, "named": []}
    for row, want in zip(rows, wanted):
        identity = _identity(want)
        expected = _expected(sources.get(identity) if identity is not None else None, str(row["id"]))
        blob = json.loads(row["json_blob"]) if row["json_blob"] else {}
        if expected is not None and fields_ok(row, expected[0]) and _canonical(blob) == expected[1]:
            kept.append(row)
            withheld.setdefault("kept", set()).add((want["_id"], want["file"]))  # bound: :func:`mark_bound` marks its hit
            continue
        _record_withheld(workspace)
        withheld["tables"][table] = withheld["tables"].get(table, 0) + 1
        if len(withheld["named"]) < NAMED_ROWS:
            withheld["named"].append(f"{row['file']}#{row['id']}")
    if tally is None:
        _warn_withheld(withheld)  # no query around this call: one warning for the call
    return kept


def current_rows(conn: sqlite3.Connection, workspace: str, table: str, rows: Sequence[sqlite3.Row]) -> list[sqlite3.Row]:
    """The rows of *rows* (matched in *table*) that are the rows the indexer would write now."""
    if not rows:
        return list(rows)
    matched = _matched_fields(conn, table, [int(r["fts_rowid"]) for r in rows])
    return _keep_current(workspace, table, rows, lambda row, fields: matched.get(int(row["fts_rowid"])) == fields)


def current_block_rows(workspace: str | None, rows: Sequence[sqlite3.Row]) -> list[sqlite3.Row]:
    """The ``blocks`` rows of *rows*, reached by id and not by a match, whose ``json_blob`` is the current block.

    A caller with no workspace names no file to compare with; the query path always passes one.
    """
    return _keep_current(workspace, "blocks", rows, lambda row, fields: True) if rows and workspace is not None else list(rows)


def fetch_current(conn: sqlite3.Connection, workspace: str, table: str, sql: str, params: Sequence[Any], fetch_k: int) -> list[sqlite3.Row]:
    """Run *sql* (which ends in ``LIMIT ?``) for up to *fetch_k* current rows of *table*.

    *sql* must select ``f.rowid AS fts_rowid``. Each row is checked once; when
    the check withholds a row from a full fetch, the fetch is widened.
    """
    verdict: dict[int, bool] = {}
    limit = fetch_k
    while True:
        rows = conn.execute(sql, (*params, limit)).fetchall()
        new = [r for r in rows if int(r["fts_rowid"]) not in verdict]
        kept_ids = {int(r["fts_rowid"]) for r in current_rows(conn, workspace, table, new)}
        verdict.update({int(r["fts_rowid"]): int(r["fts_rowid"]) in kept_ids for r in new})
        kept = [r for r in rows if verdict[int(r["fts_rowid"])]]
        if len(rows) < limit or len(kept) >= fetch_k:
            return kept[:fetch_k]
        limit *= 2


def _record_withheld(workspace: str) -> None:
    key = os.path.realpath(workspace)
    with _withheld_lock:
        _withheld[key] = _withheld.get(key, 0) + 1
    metrics.inc("index_rows_withheld_source_mismatch")


def mark_bound(workspace: str, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """*results* of this query, each hit whose row the check kept marked as bound to its current block (no second read).

    Call it inside :func:`query_scope`. A hit of a store with no file is left as it is: the exit asks the database.
    """
    from ._recall_core import _project_recall_carrier
    from .bound_rows import bound

    tally, shared = _query_withheld.get(), _query_sources.get()
    results = store_unavailable.judge(workspace, results, tally)  # a source that could not be read: marked, or a refusal
    if not results or tally is None or shared is None:
        return results
    kept, known = tally.get("kept", set()), shared.get(os.path.realpath(workspace), {})
    out: list[dict[str, Any]] = []
    for hit in results:
        want = {"_id": str(hit.get("_id", "")).split("::F", 1)[0], "file": hit.get("file")}
        block = known.get(_identity(want)) if want["file"] and (want["_id"], want["file"]) in kept else None
        out.append(bound(hit, {**block, "_source_file": want["file"]}) if block is not None else hit)
    return _project_recall_carrier(results, out)


def withheld_count(workspace: str) -> int:
    """How many matched rows this process withheld for *workspace* (``index_status``)."""
    with _withheld_lock:
        return _withheld.get(os.path.realpath(workspace), 0)


def _with_live_supplement(
    conn: sqlite3.Connection,
    workspace: str,
    fts_table: str,
    rows: list[sqlite3.Row],
    fts_query: str,
    weights: str,
    fetch_k: int,
    date_sql: str,
    date_params: tuple[str, ...],
    file_sql: str = "",
    file_params: tuple[str, ...] = (),
) -> list[sqlite3.Row]:
    """*rows* plus the live rows a saturated fetch left out because dead rows filled it.

    The FTS fetch is cut at ``fetch_k`` before any demotion can run, so once
    ``fetch_k`` superseded/revoked rows out-score a live replacement the
    replacement is never fetched and no later demotion can bring it back.
    When the fetch came back full AND holds a dead row, a second fetch over
    live rows only adds every live row a live-only fetch of ``fetch_k`` would
    have held; rows already present are not repeated. An unsaturated fetch, or
    one with no dead row, is returned untouched (no extra query runs).
    """
    from ._recall_core import _REPLACED_STATUSES

    def _dead(row: sqlite3.Row) -> bool:
        return str(row["status"] or "").strip().lower() in _REPLACED_STATUSES

    if len(rows) < fetch_k or not any(_dead(r) for r in rows):
        return rows
    dead = sorted(_REPLACED_STATUSES)
    placeholders = ",".join("?" for _ in dead)
    live_rows = fetch_current(
        conn,
        workspace,
        fts_table,
        f"""SELECT b.*, f.rank as fts_rank, f.rowid as fts_rowid,
                   -bm25({fts_table}, {weights}) as bm25_score
            FROM {fts_table} f
            JOIN blocks b ON b.id = f.block_id
            WHERE {fts_table} MATCH ?{date_sql}{file_sql}
              AND LOWER(TRIM(COALESCE(b.status, ''))) NOT IN ({placeholders})
            ORDER BY bm25_score DESC
            LIMIT ?""",  # nosec B608 -- fts_table is one of two module constants; weights/date_sql/file_sql as in query_index; values are bound
        (fts_query, *date_params, *file_params, *dead),
        fetch_k,
    )
    seen = {r["id"] for r in rows}
    return list(rows) + [r for r in live_rows if r["id"] not in seen]


__all__ = ["FTS_FIELDS", "current_rows", "fact_cards", "fetch_current", "mark_bound", "query_scope", "withheld_count"]
