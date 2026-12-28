# Copyright 2026 STARGA, Inc.
"""The ids of the staged proposals: the next free one, and which proposal holds one, over all proposal files.

A proposal lies in the file of its type, and an approval looks for its id in
every one of these files. So every door that stages a proposal takes the next
id here, from the text of all of them (:func:`staged_text`), under the lock of
``EDITS_PROPOSED.md`` that all of these doors take. Up to 5.0.7 three doors
read that one file only, and two proposals could get one id. An approval then
found the first of the two. Where that has happened, :func:`held_twice` names
both files, and nobody decides about either until one has another id.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Sequence
from typing import Any

from .sealed_text import text_of

PROPOSED_FILES = [
    "intelligence/proposed/DECISIONS_PROPOSED.md",
    "intelligence/proposed/TASKS_PROPOSED.md",
    "intelligence/proposed/EDITS_PROPOSED.md",
]
#: The highest number of a day: an id has three digits.
LAST_OF_DAY = 999
_HELD_IN = "_held_in"


def staged_text(ws: str) -> str:
    """The text of every proposal file of *ws*, one after the other. A sealed file is opened with its key."""
    paths = [os.path.join(ws, name) for name in PROPOSED_FILES]
    return "\n".join(text_of(path) for path in paths if os.path.isfile(path))


def last_number(text: str, date_compact: str) -> int:
    """The highest number of a proposal of the day in *text*, ``0`` with none. An id that a text only mentions does not count."""
    held = re.findall(rf"^\ufeff?(?:\[|ProposalId:[ \t]*)P-{re.escape(date_compact)}-(\d{{3}})(?:\]|[ \t]*$)", text, re.MULTILINE)
    return max(map(int, held), default=0)


def next_proposal_id(text: str, date_compact: str, refused: type[Exception] = ValueError) -> str:
    """``P-<date>-NNN``, one past the last id of the day in *text* (:func:`staged_text`). Raises *refused* when the day has no more."""
    number = last_number(text, date_compact) + 1
    if number > LAST_OF_DAY:
        raise refused(f"proposal id space exhausted for {date_compact} ({LAST_OF_DAY} per day)")
    return f"P-{date_compact}-{number:03d}"


def first_holder(ws: str, proposal_id: str, read: Callable[[str], Any]) -> tuple[dict[str, Any] | None, str | None]:
    """The first proposal with *proposal_id* and its file, or ``(None, None)``. It knows of each other one (:func:`held_twice`)."""
    found: list[tuple[dict[str, Any], str, str]] = []
    for name in PROPOSED_FILES:
        path = os.path.join(ws, name)
        if not os.path.isfile(path):
            continue
        try:
            blocks = read(path)
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        found += [(b, path, name) for b in blocks if proposal_id in (b.get("ProposalId"), b.get("_id"))]
    if not found:
        return None, None
    block, path, _name = found[0]
    return ({**block, _HELD_IN: tuple(name for _b, _p, name in found)} if len(found) > 1 else block), path


def held_twice(proposal: dict[str, Any], proposal_id: str) -> str | None:
    """Why nobody can decide about *proposal* by its id (another one has the same id), or ``None``. Names the files."""
    names: Sequence[str] = proposal.get(_HELD_IN, ())
    if not names:
        return None
    where = " and ".join(dict.fromkeys(names))
    return f"{len(names)} proposals have the id {proposal_id} ({where}); nothing was changed, give one of them another id in its file"
