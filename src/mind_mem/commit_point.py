# Copyright 2026 STARGA, Inc.
"""The commit point of an apply, read by the replay of a journal its dead apply left: the proposal's ``Status: applied`` line."""

from __future__ import annotations

import os
from typing import Any

APPLIED, NOT_APPLIED, UNKNOWN = "applied", "not_applied", "unknown"


def commit_point(header: dict[str, Any]) -> tuple[str, str]:
    """The commit point, the proposal's ``Status: applied`` line: ``(applied | not_applied | unknown, why)`` (never guessed)."""
    from .block_parser import get_by_id, parse_file

    source, pid = str(header.get("source_file") or ""), str(header.get("proposal_id") or "")
    if not source or not pid:
        return UNKNOWN, "the journal names no proposal, so its commit point cannot be read"
    if not os.path.isfile(source):
        return UNKNOWN, f"the proposal source {source} is missing, so the commit point cannot be read"
    try:
        block = get_by_id(parse_file(source), pid)
    except (OSError, ValueError) as exc:
        return UNKNOWN, f"the proposal source {source} cannot be read ({exc})"
    if block is None:
        return UNKNOWN, f"proposal {pid} is not in {source}, so the commit point cannot be read"
    return (APPLIED, "") if str(block.get("Status", "")).strip() == "applied" else (NOT_APPLIED, "")
