# Copyright 2026 STARGA, Inc.
"""Review-after dates: blocks whose date has passed join ``mm review`` as "re-verify".

While ``v4.agent_ergonomics`` is on, an active, admitted block whose
``ReviewAfter:`` date (``YYYY-MM-DD``) is today or earlier is listed under the
review queue as "re-verify". Status-type blocks (tasks) without the field get
a default of :data:`TASK_DEFAULT_DAYS` after their ``Date:``; decisions and
every other kind get none. A date that cannot be read is listed with that
reason, never dropped.

Nothing here touches recall: the rank of a block is the same with or
without a passed date. Decay lowers rank silently; this asks a person.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

FIELD = "ReviewAfter"
TASK_DEFAULT_DAYS = 30


def _day(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None


def _is_task(block: dict[str, Any]) -> bool:
    return str(block.get("_id", "")).startswith("T-") or str(block.get("Type", "")).strip().lower() == "task"


def review_date(block: dict[str, Any]) -> tuple[date | None, str]:
    """``(date, source)``: source is ``field``, ``default``, ``unreadable`` or ``none``."""
    raw = block.get(FIELD)
    if raw is not None:
        day = _day(raw)
        return (day, "field") if day else (None, "unreadable")
    if _is_task(block):
        start = _day(block.get("Date"))
        if start is not None:
            return start + timedelta(days=TASK_DEFAULT_DAYS), "default"
    return None, "none"


def due(workspace: str, today: date) -> list[dict[str, Any]]:
    """Every admitted active block whose review date is *today* or earlier, plus unreadable dates, id order."""
    from .corpus import admitted_blocks

    rows: list[dict[str, Any]] = []
    for block in admitted_blocks(workspace, surface="review_after"):
        day, source = review_date(block)
        if source == "unreadable" or (day is not None and day <= today):
            statement = block.get("Statement")
            rows.append(
                {
                    "block_id": str(block["_id"]),
                    "review_after": day.isoformat() if day else str(block.get(FIELD, "")),
                    "source": source,
                    "statement": statement if isinstance(statement, str) else "",
                    "action": "re-verify",
                }
            )
    return rows


def queue_section(workspace: str, now_iso: str) -> list[dict[str, Any]] | None:
    """The re-verify rows for ``mm review``, or ``None`` when the switch is off (the listing is unchanged)."""
    from .flag import enabled

    if not workspace or not enabled(workspace):
        return None
    return due(workspace, date.fromisoformat(now_iso[:10]))


def render(rows: list[dict[str, Any]]) -> str:
    """The plain-text "Re-verify" panel printed under the review queue."""
    if not rows:
        return "Re-verify: nothing due."
    lines = [f"Re-verify ({len(rows)}):"]
    for row in rows:
        note = {"default": " (task default)", "unreadable": " (unreadable date)"}.get(row["source"], "")
        lines.append(f"  {row['block_id']}  since {row['review_after']}{note}  {row['statement']}")
    return "\n".join(lines)
