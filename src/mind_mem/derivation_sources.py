# Copyright 2026 STARGA, Inc.
"""Where a derivation producer finds its sources, and how it names them.

A producer that mines raw Markdown text (dream-cycle entity discovery,
entity ingest) reads only the lines of admitted blocks, so the text of a
withheld or tombstoned block is never derived again under a new id. It
then names the blocks its excerpt came from, so the derived block carries
them in its ``DerivedFrom`` field and an erase of any of them reaches it
(:mod:`mind_mem.derivation_closure`).
"""

from __future__ import annotations

from collections.abc import Iterable

from .derivation_closure import DERIVED_FROM_FIELD


def admitted_text_lines(workspace: str, rel_path: str, text: str) -> list[str]:
    """*text*'s lines with every WITHHELD block's lines blanked.

    The Markdown passes mine raw file text, and a daily log or corpus file
    can hold a quarantined / pending block beside admitted prose. Mining the
    raw text surfaced that block's content (an entity excerpt, a promoted
    fact) through a USER-scope tool. Admission is the shared filter's call
    (:func:`mind_mem.admissibility.admit_workspace_blocks`), never a status
    check here.

    A block's lines run from its header to the line before the next header
    (or end of file) — the block parser's own extent, so text the parser
    would attribute to a withheld block is withheld with it. Prose before
    the first header belongs to no block and is kept. Lines are blanked,
    not removed, so reported line numbers stay true to the file.
    """
    from .admissibility import admit_workspace_blocks
    from .block_parser import parse_blocks

    lines = text.split("\n")
    blocks = parse_blocks(text)
    if not blocks:
        return lines
    for block in blocks:
        block["_source_file"] = rel_path
    admitted_starts = {int(b["_line"]) for b in admit_workspace_blocks(blocks, workspace=workspace)}
    starts = [int(b["_line"]) for b in blocks]
    masked = list(lines)
    for index, start in enumerate(starts):
        if start in admitted_starts:
            continue
        end = starts[index + 1] - 1 if index + 1 < len(starts) else len(lines)
        for lineno in range(start, end + 1):
            masked[lineno - 1] = ""
    return masked


def excerpt_sources(text: str, excerpt: str) -> tuple[str, ...]:
    """The ids of every block in *text* whose lines overlap an occurrence of *excerpt*.

    Every occurrence counts, so an excerpt two blocks share names both: an
    over-wide list withholds too much on an erase, never too little. Prose
    before the first header belongs to no block.
    """
    from .block_parser import parse_blocks

    blocks = [block for block in parse_blocks(text) if block.get("_id")] if excerpt else []
    starts = [int(block["_line"]) for block in blocks]
    extents = [(start, starts[i + 1] - 1 if i + 1 < len(starts) else text.count("\n") + 1) for i, start in enumerate(starts)]
    found: dict[str, None] = {}
    at = text.find(excerpt) if blocks else -1
    while at >= 0:
        first, last = text.count("\n", 0, at) + 1, text.count("\n", 0, at + len(excerpt) - 1) + 1
        found.update((str(blocks[i]["_id"]), None) for i, (lo, hi) in enumerate(extents) if lo <= last and first <= hi)
        at = text.find(excerpt, at + 1)
    return tuple(found)


def derived_from_field(source_ids: Iterable[str]) -> dict[str, str]:
    """The ``DerivedFrom`` field naming *source_ids* (first-seen order, no repeats), or ``{}`` when there is none."""
    names = ", ".join(dict.fromkeys(text for item in source_ids if (text := str(item).strip())))
    return {DERIVED_FROM_FIELD: names} if names else {}


__all__ = ["admitted_text_lines", "derived_from_field", "excerpt_sources"]
