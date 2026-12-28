# Copyright 2026 STARGA, Inc.
"""The stored form of a later line of a field value: two spaces, a backslash, a bar, then the exact text.

One rule for the writer (:mod:`mind_mem.block_store`) and the reader
(:mod:`mind_mem.block_parser`). A line without the mark keeps its old
reading, so a hand-written continuation, table, nested bullet or code block
does not change. Version 5.0.5 and older read a marked line of a scalar as a
continuation (they show the mark), and one of a list item as raw text.
"""

from __future__ import annotations

from collections.abc import Sequence

VALUE_LINE = "  \\|"


def end_of_value_lines(lines: Sequence[str], start: int) -> int:
    """The index after the run of marked lines that begins at *start*."""
    end = start
    while end < len(lines) and lines[end].startswith(VALUE_LINE):
        end += 1
    return end


def with_value_lines(held: object, run: Sequence[str], first: bool) -> object:
    """*held* (a scalar, or a list whose last item is open) with the text of the marked lines of *run* added.

    *first*: the field or item line held no text, so the run begins with the first line of the value. The run is
    joined once: a value of many lines costs its length, not its square.
    """
    text = "\n".join(line[len(VALUE_LINE) :] for line in run)
    if isinstance(held, list) and held:
        return [*held[:-1], text if first else f"{held[-1]}\n{text}"]
    return text if first else f"{held}\n{text}"
