"""Does the block parser read a line of a field value as structure? Asked of the parser itself.

:func:`mind_mem.block_store._neutralise_value` escapes each later line of a
field value that :func:`mind_mem.block_parser.parse_blocks` would read as a
field, a list item, a block header or a block separator. Such a line let a
value add a field (``Status: active`` after the real ``Status``), forge a
whole block under a chosen id, or end its own block early, and an unstated
status is servable.

The test of a line is the parser's own rule, with no second copy of its
patterns: the line is parsed inside a small probe block, and the result is
compared with the block that a line of plain text gives. A rule added to the
parser later is seen here at once.

Line breaks. Each break form that a read path splits on becomes ``\\n``
first (:data:`LINE_BREAK_RE`): ``parse_file`` reads with universal newlines
(``\\r\\n`` and ``\\r`` become ``\\n``), ``parse_blocks`` and
``block_lookup`` split on ``\\n``, and ``block_create._kept_as_raw_lines``
splits with ``str.splitlines``. A bare CR in a value was a real line on the
way back in.
"""

from __future__ import annotations

import re
from functools import lru_cache

from .block_parser import parse_blocks

#: Every line break form of ``str.splitlines`` (a superset of universal newlines), ``\\r\\n`` first.
LINE_BREAK_RE = re.compile("\r\n|[\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]")

# Two probe key sets. A line can name at most one key, so a field line that
# repeats a probe key of one set is a new key in the other set.
_PROBE_KEYS = (("Probe", "Tail"), ("Qprobe", "Qtail"))


@lru_cache(maxsize=4096)
def reads_as_structure(line: str, list_item: bool = False, open_list: bool = False) -> bool:
    """True when *line*, inside a scalar value (or a list item), is not plain text to the parser.

    Plain text is kept as a raw line of the block, or (scalar only) joined to
    the value as a continuation. Anything else (a new or repeated key, a list
    item, a block header, a separator, an ``Ops:`` or signature section) is
    structure. *open_list*: the value's first line is empty, so its field line
    is ``Key:`` and the parser opens an empty list, to which an indented item
    line would add an item.
    """
    for head_key, tail_key in _PROBE_KEYS:
        head = f"{head_key}:\n- x" if list_item else f"{head_key}:" if open_list else f"{head_key}: x"
        blocks = parse_blocks(f"[PROBE-0]\n{head}\n{line}\n{tail_key}: y\n")
        if len(blocks) != 1:
            return True
        block = blocks[0]
        if {key for key in block if not key.startswith("_")} != {head_key, tail_key}:
            return True
        value, expected = block[head_key], ["x"] if list_item else [] if open_list else None
        if value != expected if expected is not None else not isinstance(value, str):
            return True
    return False


def escape_line(line: str, list_item: bool = False, open_list: bool = False) -> str:
    """*line* as is when it is plain text, else escaped so that the parser reads it as plain text.

    The escape is one leading space (the precedent of the separator escape),
    or a leading backslash where a space is not enough (an item line inside a
    list, which the parser reads as an indented item).
    """
    if not reads_as_structure(line, list_item, open_list):
        return line
    if not reads_as_structure(" " + line, list_item, open_list):
        return " " + line
    return "\\" + line


#: The last field of a block, in each form after which a raw line can stand.
_RAW_CONTEXTS: tuple[tuple[str, object], ...] = (("Probe: x", "x"), ("Probe:", []), ("Probe:\n- x", ["x"]))


def _stays_raw(line: str) -> bool:
    """True when the parser keeps *line* as raw text of the block after a last field of any form."""
    for head, held in _RAW_CONTEXTS:
        blocks = parse_blocks(f"[PROBE-0]\n{head}\n{line}\n\n---\n")
        if len(blocks) != 1 or blocks[0].get("_unparsed") != [line.rstrip()] or blocks[0]["Probe"] != held:
            return False
        if {key for key in blocks[0] if not key.startswith("_")} != {"Probe"}:
            return False
    return True


def raw_lines(kept: object) -> list[str]:
    """The lines of ``_unparsed`` in a form that is raw text again on the next read, never a field, an item or a block."""
    parts = [part.rstrip() for line in kept for part in LINE_BREAK_RE.sub("\n", str(line)).split("\n")] if isinstance(kept, list) else []
    return [next(form for form in (part, " " + part, "\\" + part) if _stays_raw(form)) for part in parts if part]
