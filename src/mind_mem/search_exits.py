# Copyright 2026 STARGA, Inc.
"""The one check between the rows of an index and whoever reads a search result.

An index row is a copy of a block, taken when the index was built. The block may be
erased, tombstoned, quarantined or edited since then, and a current text index says
nothing about a vector index. So an exit never shows the copy: :func:`current_rows`
keeps a row only while its source file holds the block and the shared read admission
serves it, and takes every shown field from the block as it is now. The index gives
the score and the order, nothing else.

``recall()`` drops withheld rows in its own filter; it calls this function in its index
branches because that filter keeps the stored text of an edited block.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from . import left_out
from .observability import get_logger, metrics
from .storage.corpus_files import starts_once

__all__ = ["current_rows"]

_log = get_logger("search_exits")

#: Marks the place of a row in the ranking while the admission works on copies. Never served.
_PLACE = "_search_exit_place"

#: The fields in which a leg names the source file of a row, in the order of ``content_identity``.
_SOURCE_FIELDS = ("_source_file", "_source", "file")


@starts_once()
def current_rows(
    rows: list[dict[str, Any]],
    workspace: str,
    *,
    allow: frozenset[str] = frozenset(),
    checked: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """The *rows* of an index leg whose block may be served now, with its current fields, in the same order.

    A row that names no source file, or whose file no longer holds the block, is
    dropped. In a database store the database alone decides: a row is bound by its block
    id, the key of the table, and no local file is asked. An edited block is served with
    its current text and its old score.

    Args:
        rows: Ranked rows of an index leg. They are not changed.
        workspace: The workspace that holds the source files.
        allow: Statuses that this one call admits too, as in :func:`mind_mem.admission.admit_read`.
        checked: Rows that already passed: a row of the same block is kept as it is and costs no read.

    Returns:
        The kept rows. A degradation marker on *rows* is carried over.

    Raises:
        BlockStoreError: the store of the workspace refuses to start. Any other error
            withholds the rows of the source file it happened on, and is logged.
    """
    from .bound_rows import block_of
    from .content_lifecycle import content_identity
    from .storage.corpus_files import pass_refusal

    if not rows:
        return rows
    passed = {(row.get("_id"), _source_of(row)) for row in checked}
    served: dict[int, dict[str, Any]] = {}
    sources: dict[str, list[dict[str, Any]]] = {}
    bound: dict[Any, Any] = {}  # identity -> the block a leg bound the row to: no second read, no second bind
    database = _is_database(workspace)
    for place, row in enumerate(rows):
        identity = content_identity(row)
        if (row.get("_id"), _source_of(row)) in passed:
            served[place] = row
        elif database:
            sources.setdefault("", []).append({**row, _PLACE: place})
        elif identity is not None:
            if (block := block_of(row)) is not None:
                bound[(identity, place)] = block
            sources.setdefault(identity[1], []).append({**row, _PLACE: place})
    if not sources and len(served) == len(rows):
        return rows
    live = None if database else _live_of(sources, bound, workspace)
    for source, group in sources.items():
        try:
            served.update(
                _served_of_source(group, workspace, source, allow, live, rows)
                if not database
                else _served_of_database(group, workspace, allow)
            )
        except Exception as exc:  # fail closed: what cannot be checked is not shown, and the answer says so
            pass_refusal(exc)
            if source:
                left_out.note(source)
            _log.warning("search_exit_source_withheld", source=source, rows=len(group), error_type=type(exc).__name__)
    metrics.inc("search_exit_rows_withheld", len(rows) - len(served))

    from ._recall_core import _project_recall_carrier

    return _project_recall_carrier(rows, [served[place] for place in sorted(served)])


def _source_of(row: Mapping[str, Any]) -> Any:
    """The source file that *row* names, in the field order of ``content_identity``."""
    return row.get("_source_file") or row.get("_source") or row.get("file")


def _live_of(sources: Mapping[str, list[dict[str, Any]]], bound: Mapping[Any, Any], workspace: str) -> dict[Any, Any] | None:
    """The current blocks of the rows: a bound row's from its leg, the others from one read; None when that read fails."""
    from .content_lifecycle import content_identity

    places = {place for _identity, place in bound}
    unbound = {s: [r for r in g if r[_PLACE] not in places] for s, g in sources.items()}
    read = _read_together({s: g for s, g in unbound.items() if g}, workspace) if any(unbound.values()) else {}
    if read is None:
        return None
    live: dict[Any, Any] = dict(read)
    for group in sources.values():
        for row in group:
            identity = content_identity(row)
            if (identity, row[_PLACE]) in bound:
                live[(identity, row[_PLACE], "bound")] = bound[(identity, row[_PLACE])]
                live.setdefault(identity, bound[(identity, row[_PLACE])])
    return live


def _read_together(sources: Mapping[str, list[dict[str, Any]]], workspace: str) -> Mapping[Any, dict[str, Any]] | None:
    """The blocks of all *sources* from one start of the store; None when that read fails, and each source is read alone."""
    from .content_lifecycle import live_content_blocks
    from .storage.corpus_files import pass_refusal

    try:
        return live_content_blocks(workspace, blocks=[row for group in sources.values() for row in group])
    except Exception as exc:
        pass_refusal(exc)
        return None


def _served_of_source(
    group: list[dict[str, Any]],
    workspace: str,
    source: str,
    allow: frozenset[str],
    live: Mapping[Any, dict[str, Any]] | None,
    rows: Sequence[dict[str, Any]] = (),
) -> dict[int, dict[str, Any]]:
    """``place -> row`` for the rows of one source file, its text and its status from one read of the file.

    A row that its leg bound keeps its fields: it is taken as it is, with no second bind; its admission is still here.
    """
    from .admission import admit_read
    from .content_lifecycle import content_identity, live_content_blocks

    if live is None:
        live = live_content_blocks(workspace, blocks=group)
    current: dict[int, dict[str, Any]] = {}
    for row in group:
        identity = content_identity(row)
        if (identity, row[_PLACE], "bound") in live:
            current[row[_PLACE]] = rows[row[_PLACE]]  # the leg bound it to the block it read
            continue
        block = live.get(identity) if identity is not None else None
        if block is not None:
            current[row[_PLACE]] = _with_current_fields(row, block)
    held = [row for row in group if row[_PLACE] in current]
    # ``admit_read`` also applies ``filter_revoked_credentials``, so no exit calls it a second time.
    admission = admit_read(
        held, workspace=workspace, status_key="status", allow=allow, surface="search_exit", source_file=source, live=live
    )
    return {row[_PLACE]: current[row[_PLACE]] for row in admission.admitted}


def _is_database(workspace: str) -> bool:
    """Whether the blocks of *workspace* live in a database and not in its Markdown files."""
    from .storage import _MARKDOWN_BACKENDS, _backend_name, _config_of

    return _backend_name(workspace, _config_of(workspace)) not in _MARKDOWN_BACKENDS


def _served_of_database(group: list[dict[str, Any]], workspace: str, allow: frozenset[str]) -> dict[int, dict[str, Any]]:
    """``place -> row`` for the rows of a database store: status, releases and text come from the database, by block id."""
    from .admissibility import admit_corpus
    from .storage import _config_of, iter_blocks

    blocks = iter_blocks(workspace, config=_config_of(workspace), active_only=False)
    live = {block["_id"]: block for block in admit_corpus(blocks, allow=allow, workspace=workspace)}
    current: dict[int, dict[str, Any]] = {}
    for row in group:
        block = live.get(row.get("_id"))
        if block is not None and _same_namespace(_source_of(row), block.get("_source_file")):
            source = block.get("_source_file") or _source_of(row)
            current[row[_PLACE]] = {**_with_current_fields(row, block), **{k: source for k in _SOURCE_FIELDS if row.get(k)}}
    return current


def _same_namespace(row_source: Any, block_source: Any) -> bool:
    """Whether the block still lies in the namespace of the file that its index row names.

    An access check passed the row by that file. The id can lie in another namespace since then, and the text of
    that block is not for everyone who may read the old one. A block with no file belongs to the workspace itself.
    """
    from .namespace_retrieval import namespace_for_path

    old, new = (namespace_for_path("decisions" if s in (None, "", "?") else s) for s in (row_source, block_source))
    return old is not None and old == new


def _with_current_fields(row: Mapping[str, Any], block: Mapping[str, Any]) -> dict[str, Any]:
    """*row* with each field that a leg copies out of a block taken from *block*; a leg's own fields stay."""
    from ._recall_detection import _parse_speaker_from_tags, get_block_type, get_excerpt, normalise_tags
    from .status_cell import status_cell

    tags = normalise_tags(block.get("Tags", ""))
    now: dict[str, Any] = {
        "type": get_block_type(str(block["_id"])),
        "excerpt": get_excerpt(dict(block)),
        "file": _source_of(row),
        "line": block.get("_line", 0),
        "status": status_cell(block.get("Status", "")),
        "speaker": _parse_speaker_from_tags(tags),
        "tags": tags,
    }
    fresh: dict[str, Any] = {}
    for key, old in row.items():
        if key == _PLACE:
            continue
        if key in now:
            fresh[key] = now[key]
        elif key == "date" or key[:1].isupper():  # a corpus field, copied under its own name
            value = _corpus_field(key, old, block)
            if value or not old:
                fresh[key] = value
        else:
            fresh[key] = old
    return fresh


def _corpus_field(key: str, old: object, block: Mapping[str, Any]) -> object:
    """The current value of the corpus field *key*, in the form the leg stored when the value did not change."""
    from .block_parser import canonical_day

    if key in ("Date", "date"):
        value = block.get("Date", block.get("date", ""))
        return old if canonical_day(old) == canonical_day(value) else value
    value = block.get(key, "")
    return old if str(value) == str(old) else value
