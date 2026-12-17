# Copyright 2026 STARGA, Inc.
"""Read-only terminal browser (``mm tui``): blocks, proposals, contradictions, evidence chain.

Phase 1 is strictly read-only. This module imports no writer and calls no
door: blocks come through the admission gate (:mod:`.corpus`), proposals from
:func:`mind_mem.review_queue.load_queue`, contradictions from
:func:`mind_mem.conflict_resolver.resolve_contradictions` and the evidence
chain from :meth:`mind_mem.audit_chain.AuditChain.entries`. Approve and
reject are a later phase and will go through ``approve_apply``.

``mm tui --once`` prints the same four panels as plain text and exits, so the
browser can be checked without a terminal.
"""

from __future__ import annotations

from typing import Any

from .corpus import admitted_blocks

PANELS = ("blocks", "proposals", "contradictions", "evidence")
SURFACE = "tui"
_WIDTH = 100


def _clip(text: Any, width: int = _WIDTH) -> str:
    one = " ".join(str(text).split())
    return one if len(one) <= width else one[: width - 3] + "..."


def snapshot(workspace: str, *, limit: int = 200) -> dict[str, list[str]]:
    """One row per item for each panel, newest-relevant first where the source has an order."""
    rows: dict[str, list[str]] = {p: [] for p in PANELS}
    for block in admitted_blocks(workspace, surface=SURFACE)[:limit]:
        text = block.get("Statement") or block.get("Title") or block.get("Excerpt") or ""
        rows["blocks"].append(_clip(f"{block.get('_id', '')}  [{block.get('Status', '')}]  {text}"))
    try:
        from ..review_queue import load_queue

        for item in load_queue(workspace, limit=limit):
            rows["proposals"].append(_clip(f"{item.proposal_id}  [{item.status}]  {item.proposal_type} -> {item.target_block}"))
    except Exception as exc:  # a broken queue is shown, not hidden
        rows["proposals"].append(_clip(f"(proposal queue unreadable: {exc})"))
    try:
        from ..conflict_resolver import resolve_contradictions

        for res in resolve_contradictions(workspace)[:limit]:
            strategy = getattr(res.get("strategy"), "value", res.get("strategy", ""))
            rows["contradictions"].append(
                _clip(f"{res.get('contradiction_id', '')}  {strategy}  {res.get('block_a', '')} vs {res.get('block_b', '')}")
            )
    except Exception as exc:
        rows["contradictions"].append(_clip(f"(contradictions unreadable: {exc})"))
    try:
        from ..audit_chain import AuditChain

        for entry in reversed(AuditChain(workspace).entries(last_n=limit)):
            rows["evidence"].append(_clip(f"#{entry.seq}  {entry.timestamp}  {entry.operation}  {entry.target}  {entry.entry_hash[:12]}"))
    except Exception as exc:
        rows["evidence"].append(_clip(f"(evidence chain unreadable: {exc})"))
    return rows


def render_text(rows: dict[str, list[str]]) -> str:
    """The four panels as plain text, one heading each."""
    out: list[str] = []
    for panel in PANELS:
        out.append(f"== {panel} ({len(rows[panel])}) ==")
        out.extend(rows[panel] or ["(none)"])
        out.append("")
    return "\n".join(out)


def run(workspace: str) -> int:  # pragma: no cover - needs a terminal
    """The interactive browser: Tab or 1-4 switch panels, arrows scroll, q quits."""
    import curses

    rows = snapshot(workspace)

    def _loop(screen: Any) -> None:
        panel, top = 0, 0
        curses.curs_set(0)
        while True:
            screen.erase()
            height, width = screen.getmaxyx()
            names = "  ".join(f"[{i + 1}] {p}" + ("*" if i == panel else "") for i, p in enumerate(PANELS))
            screen.addnstr(0, 0, f"mind-mem (read-only)  {names}  q quits", width - 1)
            items = rows[PANELS[panel]] or ["(none)"]
            for y, line in enumerate(items[top : top + height - 2], start=2):
                screen.addnstr(y, 0, line, width - 1)
            key = screen.getch()
            if key in (ord("q"), 27):
                return
            if key == 9 or key in (ord("1"), ord("2"), ord("3"), ord("4")):
                panel, top = ((panel + 1) % len(PANELS) if key == 9 else key - ord("1")), 0
            elif key == curses.KEY_DOWN:
                top = min(top + 1, max(0, len(items) - 1))
            elif key == curses.KEY_UP:
                top = max(0, top - 1)

    curses.wrapper(_loop)
    return 0
