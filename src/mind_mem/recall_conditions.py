# Copyright 2026 STARGA, Inc.
"""The conditions of one recall, as a leg needs them before it cuts its candidates.

A leg that takes its best N rows and applies a condition to them loses each block that meets
the condition behind place N. So a store gets the conditions with the query, and a leg whose
index can not apply them reads on in steps (:func:`read_on`) until its answer is full or the
store is through. The steps have an upper bound, and an answer that met it says so.

No accept or reject decision is made here: each one is the decision of the shared filters of
``_recall_core``, and what may be served at all stays the decision of the shared admission.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .enums import TaskStatus
from .observability import get_logger, metrics

__all__ = [
    "ACTIVE_ONLY_STATUSES",
    "FILTER_NAMES",
    "LIFECYCLES",
    "READ_ON_CAP",
    "VECTOR_CANDIDATE_CAP",
    "RecallConditions",
    "check_filters",
    "is_active_status",
    "next_width",
    "read_bound_marker",
    "read_on",
]

_log = get_logger("recall_conditions")

#: The filter arguments of ``recall()``.
FILTER_NAMES = ("since", "until", "lifecycle", "event_id", "min_maturity")

#: The statuses, stripped and case-folded, that an ``active_only`` search of an index or a database serves.
ACTIVE_ONLY_STATUSES: tuple[str, ...] = ("active", TaskStatus.TODO.value, TaskStatus.DOING.value, "open")


#: A year or a month, as the dates of blocks are written.
_PART = re.compile(r"\d{4}(?:-(?:0[1-9]|1[0-2]))?")
#: The values of the field ``Lifecycle``; a block without the field is durable.
LIFECYCLES = ("durable", "ephemeral", "generated")


def _is_date(text: str) -> bool:
    if _PART.fullmatch(text):
        return True
    try:
        datetime.fromisoformat(text)  # it reads a day that is in no calendar as an error
    except ValueError:
        return False
    return text[4:5] == "-" and text[7:8] == "-"


def check_filters(since: object, until: object, lifecycle: object = None) -> None:
    """Refuse a filter value that no block can meet or that is compared as something else: it would cut or pass everything
    without a word.

    Raises:
        ValueError: it names the argument.
    """
    for name, bound in (("since", since), ("until", until)):
        if bound not in (None, "") and not (isinstance(bound, str) and _is_date(bound)):
            raise ValueError(f"{name} must be a date as YYYY-MM-DD")
    if lifecycle not in (None, "") and str(lifecycle).strip().lower() not in LIFECYCLES:
        raise ValueError(f"lifecycle must be one of {', '.join(LIFECYCLES)}")


def is_active_status(status: object) -> bool:
    """Whether *status*, in any case, is one that an ``active_only`` search of an index serves."""
    return str(status).strip().lower() in ACTIVE_ONLY_STATUSES


#: The most rows that one leg reads for one answer.
READ_ON_CAP = 10_000

#: The most candidates that a vector search reads for one caller, whatever limit it asks for.
VECTOR_CANDIDATE_CAP = READ_ON_CAP

_FIRST_STEP = 200
_GROWTH = 4


@dataclass(frozen=True)
class RecallConditions:
    """What a block must meet to be an answer of one recall. An object with no field set only asks a leg to read on."""

    since: str | None = None
    until: str | None = None
    lifecycle: str | None = None
    event_id: str | None = None
    min_maturity: float | None = None
    #: Whether this caller's search may enter a source file; None = no such limit.
    readable: Callable[[str], bool] | None = None
    #: Statuses that this one call admits too, as in ``admission.admit_read``.
    allow: frozenset[str] = frozenset()
    #: Only blocks of :data:`ACTIVE_ONLY_STATUSES`. A database applies it in its query.
    active_only: bool = False

    @property
    def filters(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in FILTER_NAMES}

    @property
    def filtered(self) -> bool:
        return any(value is not None for value in self.filters.values())

    @classmethod
    def of(cls, arguments: Mapping[str, Any], **more: Any) -> RecallConditions | None:
        """The conditions among the *arguments* of a recall, or None when it has none."""
        given: dict[str, Any] = {name: arguments.get(name) for name in FILTER_NAMES}
        found = cls(**given, **more)
        return found if found.filtered or found.readable is not None else None

    def keep_blocks(self, blocks: list[dict]) -> list[dict]:
        """The corpus *blocks* that meet the filters."""
        from ._recall_core import _prefilter_corpus

        return _prefilter_corpus(blocks, **self.filters) if self.filtered else blocks

    def keep_hits(self, hits: list[dict]) -> list[dict]:
        """The *hits* that meet the filters, by the same steps as the final filter of ``recall()``."""
        from ._recall_core import _apply_recall_filters

        return _apply_recall_filters(hits, **self.filters)

    def may_enter(self, hits: list[dict]) -> list[dict]:
        """The *hits* whose source file this caller's search may enter."""
        if self.readable is None:
            return hits
        return [hit for hit in hits if self.readable(str(hit.get("_source_file") or hit.get("file") or ""))]


def next_width(width: int) -> int:
    """How many rows the next step of a leg reads."""
    return min(max(width * _GROWTH, _FIRST_STEP), READ_ON_CAP)


def read_bound_marker(leg: str, read: int, kept: int) -> dict[str, object]:
    """The report of a leg that met :data:`READ_ON_CAP` before its answer was full."""
    metrics.inc("recall_read_bound")
    _log.warning("recall_read_bound", leg=leg, rows_read=read, rows_kept=kept)
    return {"leg": leg, "reason": "read_bound", "rows_read": str(read), "rows_kept": str(kept)}


def read_on(step: Callable[[int, bool], tuple[list[dict], int, bool]], first: int, limit: int, leg: str) -> list[dict]:
    """The answer of *step*, asked again for more rows while rows that did not count took the place of others.

    ``step(width, again)`` reads *width* rows and gives its answer, how many rows of the answer count, and
    whether the leg holds more rows. An answer that is full, or a leg that is through, costs no second step.
    """
    from ._recall_core import _project_recall_carrier
    from .hybrid_recall import _merge_leg_markers

    width = first
    while True:
        answer, kept, more = step(width, width != first)
        if kept >= limit or not more:
            return answer
        if width >= READ_ON_CAP:
            marker = _merge_leg_markers(getattr(answer, "degraded", None), read_bound_marker(leg, width, kept))
            return _project_recall_carrier(answer, answer, degraded=marker)
        width = next_width(width)
