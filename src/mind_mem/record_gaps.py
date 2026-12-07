# Copyright 2026 STARGA, Inc.
"""The text of a Markdown corpus file between its records, so an undo also takes back what an apply wrote there.

Up to 5.0.3 the undo journal held record segments only. An
apply file op (``insert_after_block``, ``replace_range``) can write text
that is in no record, for example a patch with no record header after a
``---`` separator. Nothing journaled that text, so the undo and the
rollback left it in place and named nothing.

A gap is a run of lines that is in no record segment (the boundary rules of
``apply_writes.record_segments``). Its key is ``~gap:`` and the id of the
record before it (``~gap:`` alone for the file head). A gap with no lines
reads as absent. The journal keeps a changed gap like a record (before,
what the apply wrote, foreign), and the undo puts a gap back only while its
live text is exactly what the apply wrote.
"""

from __future__ import annotations

import hashlib
import re

GAP = "~gap:"
_HEADER = re.compile(r"^\[([A-Z]+-[^\]]*)\]$")
_NEXT = re.compile(r"^\[[A-Z]+-")


_CANDIDATE = re.compile(r"^(?:\[|---)", re.MULTILINE)


def boundary_lines(text: str) -> tuple[list[str], list[int]]:
    """The lines of *text* and the indices of those starting with ``[`` or ``---``: the only lines a boundary rule reads.

    The scans below visit these lines alone, so a write of one record costs C-speed
    work over the file and Python work per record, not per line (seeding was quadratic).
    """
    lines = text.split("\n")
    indices: list[int] = []
    line_no, pos = 0, 0
    for match in _CANDIDATE.finditer(text):
        line_no += text.count("\n", pos, match.start())
        pos = match.start()
        indices.append(line_no)
    return lines, indices


def is_gap(key: str) -> bool:
    return key.startswith(GAP)


def spans(text: str) -> dict[str, tuple[int, int]]:
    """Each gap of *text* by key: ``(first line, end line exclusive)``; an empty span marks where a gap would go."""
    lines, indices = boundary_lines(text)
    out: dict[str, tuple[int, int]] = {}
    bid: str | None = None
    prev, gap_from = "", 0
    for i in [*indices, len(lines)]:
        line = lines[i] if i < len(lines) else "[END-OF-TEXT]"
        ends = line.startswith("[") and bool(_NEXT.match(line.strip())) and line.strip().endswith("]")
        separator = bid is not None and line.startswith("---") and (i == 0 or lines[i - 1].strip() == "")
        if bid is not None and (ends or separator):
            prev, gap_from, bid = bid, (i + 1 if separator else i), None
        match = _HEADER.match(line.strip()) if line.startswith("[") and i < len(lines) else None
        if match:
            if bid is None:
                out.setdefault(GAP + prev, (gap_from, i))
            bid = match.group(1)
    if bid is None:
        out.setdefault(GAP + prev, (gap_from, len(lines)))
    return out


def _value(lines: list[str]) -> str:
    return "".join(line + "\n" for line in lines)


def gaps(text: str) -> dict[str, str]:
    """Each gap of *text* that holds at least one line, by key."""
    lines = text.split("\n")
    return {key: _value(lines[a:b]) for key, (a, b) in spans(text).items() if b > a}


def digest(value: str | None) -> str:
    """The digest of a gap's exact text (``""`` for an absent or empty gap)."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:32] if value else ""


def splice(text: str, key: str, value: str | None) -> str | None:
    """*text* with the gap *key* set to *value* (``None`` or ``""``: no lines); ``None`` when the gap has no place in *text*."""
    lines = text.split("\n")
    span = spans(text).get(key)
    if span is None:
        return text if not value else None
    a, b = span
    lines[a:b] = value.split("\n")[:-1] if value else []
    return "\n".join(lines)


def name(where: str, key: str) -> str:
    """How a reply names a gap: its file and the record before it."""
    anchor = key[len(GAP) :]
    return f"{where} (text after {anchor or 'the file head'})"
