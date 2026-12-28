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

import os
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from itertools import accumulate
from typing import Any

from .derivation_closure import DERIVED_FROM_FIELD, TOMBSTONE_STATUS, as_sources, is_tombstoned


def workspace_path(workspace: str, path: str) -> str | None:
    """*path* as the corpus readers name it (from the workspace root, with ``/``), or ``None`` when it lies outside."""
    root, full = os.path.realpath(workspace), os.path.realpath(path)
    inside = full.startswith(root.rstrip(os.sep) + os.sep)
    return os.path.relpath(full, root).replace(os.sep, "/") if inside else None


@dataclass(frozen=True)
class BlockText:
    """A text parsed one time: the lines a producer may mine, and the lines of each block that it keeps.

    *starts* and *ends* are the first and last line numbers of the kept blocks in file order, *ids* their ids, and
    *breaks* the offset of each line break.
    """

    text: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]
    ids: tuple[str, ...]
    breaks: tuple[int, ...]

    def sources_of(self, excerpt: str) -> tuple[str, ...]:
        """The ids of every kept block whose lines overlap an occurrence of *excerpt*.

        Every occurrence counts, so an excerpt two blocks share names both: an over-wide list withholds too much on
        an erase, never too little. Prose before the first header belongs to no block.
        """
        found: dict[str, None] = {}
        at = self.text.find(excerpt) if self.starts and excerpt else -1
        while at >= 0:
            first, last = self._line(at), self._line(at + len(excerpt) - 1)
            found.update(dict.fromkeys(self.ids[bisect_left(self.ends, first) : bisect_right(self.starts, last)]))
            at = self.text.find(excerpt, at + 1)
        return tuple(found)

    def _line(self, at: int) -> int:
        """The line number (from 1) of the character at *at*; a line break belongs to the line it ends."""
        return bisect_left(self.breaks, at) + 1


def block_text(text: str, keep: Callable[[list[dict[str, Any]]], Iterable[Mapping[str, Any]]]) -> BlockText:
    """*text* parsed one time, with the lines of every block that *keep* does not return blanked.

    A block's lines run from its header to the line before the next header (or end of file) — the block parser's own
    extent, so text the parser would attribute to a dropped block is dropped with it. Prose before the first header
    belongs to no block and is kept. Lines are blanked, not removed, so reported line numbers stay true to the file.
    """
    from .block_parser import parse_blocks

    lines = text.split("\n")
    blocks = parse_blocks(text)
    kept = {int(block["_line"]) for block in keep(blocks)} if blocks else set()
    starts = [int(block["_line"]) for block in blocks]
    spans = list(zip(starts, [*(start - 1 for start in starts[1:]), len(lines)], blocks))
    for start, end, _block in spans:
        if start not in kept:
            lines[start - 1 : end] = [""] * (end + 1 - start)
    named = [(start, end, str(block["_id"])) for start, end, block in spans if start in kept]
    breaks = tuple(total - 1 for total in accumulate(len(line) + 1 for line in lines[:-1]))
    return BlockText("\n".join(lines), tuple(n[0] for n in named), tuple(n[1] for n in named), tuple(n[2] for n in named), breaks)


def admitted_text(workspace: str, rel_path: str, text: str) -> BlockText:
    """*text* with every WITHHELD block's lines blanked. *rel_path* is the file's path from the workspace root.

    The Markdown passes mine raw file text, and a daily log or corpus file
    can hold a quarantined / pending block beside admitted prose. Mining the
    raw text surfaced that block's content (an entity excerpt, a promoted
    fact) through a USER-scope tool. Admission is the shared filter's call
    (:func:`mind_mem.admissibility.admit_workspace_blocks`), never a status
    check here.
    """
    from .admissibility import admit_workspace_blocks

    def admitted(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return admit_workspace_blocks([{**block, "_source_file": rel_path} for block in blocks], workspace=workspace)

    return block_text(text, admitted)


def admitted_text_lines(workspace: str, rel_path: str, text: str) -> list[str]:
    """The lines of :func:`admitted_text`."""
    return admitted_text(workspace, rel_path, text).text.split("\n")


def excerpt_sources(text: str, excerpt: str) -> tuple[str, ...]:
    """The ids of every block in *text* whose lines overlap an occurrence of *excerpt* (one parse per call)."""
    return block_text(text, lambda blocks: blocks).sources_of(excerpt)


def lines_without_tombstones(text: str) -> list[str]:
    """*text*'s lines with the lines of every tombstoned block blanked: what an erase left named there is no reference."""
    if TOMBSTONE_STATUS not in text.lower():
        return text.split("\n")
    return block_text(text, lambda blocks: [block for block in blocks if not is_tombstoned(block.get("Status"))]).text.split("\n")


def derived_from_field(source_ids: Iterable[str]) -> dict[str, str]:
    """The ``DerivedFrom`` field naming *source_ids* (first-seen order, no repeats), or ``{}`` when there is none."""
    names = ", ".join(dict.fromkeys(text for item in as_sources(source_ids) if (text := item.strip())))
    return {DERIVED_FROM_FIELD: names} if names else {}


__all__ = [
    "BlockText",
    "admitted_text",
    "admitted_text_lines",
    "block_text",
    "derived_from_field",
    "excerpt_sources",
    "lines_without_tombstones",
    "workspace_path",
]
