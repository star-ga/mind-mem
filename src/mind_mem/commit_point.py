# Copyright 2026 STARGA, Inc.
"""The commit point of an apply, read by the replay of a journal its dead apply left: the proposal's ``Status: applied`` line."""

from __future__ import annotations

import os
from typing import Any

APPLIED, NOT_APPLIED, UNKNOWN = "applied", "not_applied", "unknown"


def proposal_status(header: dict[str, Any]) -> tuple[str | None, str]:
    """The ``Status`` line of the proposal a journal names: ``(status, "")``, or ``(None, why)`` when it cannot be read."""
    from .block_parser import get_by_id, parse_file

    source, pid = str(header.get("source_file") or ""), str(header.get("proposal_id") or "")
    if not source or not pid:
        return None, "the journal names no proposal, so its commit point cannot be read"
    if not os.path.isfile(source):
        return None, f"the proposal source {source} is missing, so the commit point cannot be read"
    try:
        block = get_by_id(parse_file(source), pid)
    except (OSError, ValueError) as exc:
        return None, f"the proposal source {source} cannot be read ({exc})"
    if block is None:
        return None, f"proposal {pid} is not in {source}, so the commit point cannot be read"
    return str(block.get("Status", "")).strip(), ""


def commit_point(header: dict[str, Any]) -> tuple[str, str]:
    """The commit point, the proposal's ``Status: applied`` line: ``(applied | not_applied | unknown, why)`` (never guessed)."""
    status, why = proposal_status(header)
    if status is None:
        return UNKNOWN, why
    return (APPLIED, "") if status == "applied" else (NOT_APPLIED, "")
