#!/usr/bin/env python3
"""Date helpers for the recall date filter (moved out of ``_recall_core``).

Copyright STARGA, Inc.
"""

from __future__ import annotations

from .block_parser import canonical_day


def _block_date(hit: dict) -> str | None:
    """Return the block's date as an ISO-8601 day, or None when absent.

    Each hit carries the original ``Date:`` block field as either ``Date``
    (verbatim case from markdown) or ``date`` (lowercased by some backends).

    The value is NORMALISED, not merely stripped, because ``_in_date_range``
    compares it lexicographically. Returning the raw field inverted bounds on
    any non-ISO stamp: for a block really dated 2026-05-20 and written
    ``2026/05/20 (Wed) 02:21``, ``until=2026-12-31`` dropped it and
    ``since=2026-08-01`` served it. A previous fix for this edited the
    same-named ``_block_date`` in ``memory_index``, which only feeds markdown
    index generation and is not on this path -- so the defect it described
    stayed live. Normalisation now lives in one shared function that both this
    leg and the SQL push-down use.
    """
    for key in ("Date", "date"):
        v = hit.get(key)
        if isinstance(v, str) and v.strip():
            return canonical_day(v) or None
    return None


def _in_date_range(
    date_str: str | None,
    since: str | None,
    until: str | None,
) -> bool:
    """True iff ``date_str`` falls within ``[since, until]`` (inclusive).

    Comparison is done at the ISO-8601 string level — works for
    YYYY-MM-DD, YYYY-MM-DD HH:MM:SS, and full timestamps because all
    three sort lexicographically the same as chronologically.

    A None bound means "open on that side"; a None ``date_str`` is
    rejected (block has no date → cannot satisfy a date-bound query).
    """
    if since is None and until is None:
        return True
    if not date_str:
        return False
    if since and date_str < since:
        return False
    if until and date_str > until:
        return False
    return True
