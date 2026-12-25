# Copyright 2026 STARGA, Inc.
"""The repair of a served ledger whose last row a power failure cut.

:mod:`mind_mem.served_ledger` refuses to append after a row that it cannot read, so a cut row stops the
record until a person acts. ``mm doctor`` names that state and ``mm doctor --repair-served-ledger`` moves
the cut row and its seal into a folder beside the ledger. No whole row changes and nothing is removed.
"""

from __future__ import annotations

import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import served_ledger as ledger

__all__ = ["TailNotRepairable", "repair_cut_row", "tail_state"]


class TailNotRepairable(ValueError):
    """The ledger is not in the one state that this repair knows; nothing was written."""


def _cut(data: bytes) -> tuple[bytes, bytes]:
    """``(whole rows, cut row)``; the cut row is empty when the last line ends or can be read."""
    end = data.rfind(b"\n") + 1
    tail = data[end:]
    try:
        json.loads(tail)
    except ValueError:
        return data[:end], tail
    return data, b""


def tail_state(workspace: str | Path) -> dict[str, Any]:
    """``{"recording": ...}`` for the doctor report, with the reason and the command when no row can be added."""
    if not ledger.ledger_enabled(workspace):
        return {"recording": False, "reason": "off in the config"}
    try:
        ledger._next_link(workspace)
    except (OSError, ValueError) as exc:
        state: dict[str, Any] = {"recording": False, "reason": str(exc)}
        try:
            cut = _cut(Path(ledger.ledger_path(workspace)).read_bytes())[1]
        except OSError:
            cut = b""
        if cut.strip():
            state["advice"] = "the last row was cut, as by a power failure: `mm doctor --repair-served-ledger`"
        return state
    return {"recording": True}


def repair_cut_row(workspace: str | Path) -> dict[str, Any]:
    """Move a cut last row and its seal aside, and seal the last whole row.

    Only one state is repaired: the seal is that of the last whole row, or the cut row names that row as the
    one before it. A ledger from which rows were removed fits neither and stays as it is, for
    :func:`~mind_mem.served_ledger.verify_served_chain` to name.

    Raises:
        TailNotRepairable: another state; nothing was written.
    """
    path = Path(ledger.ledger_path(workspace))
    with ledger._append_lock(workspace):
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            raise TailNotRepairable("there is no served ledger") from None
        whole, cut = _cut(data)
        if not cut.strip():
            raise TailNotRepairable("the last row is whole: nothing to repair")
        rows = whole.splitlines()
        if not rows:
            raise TailNotRepairable("no whole row is left before the cut one")
        try:
            last = ledger.row_hash(ledger.decode_row(json.loads(rows[-1])))
        except (ValueError, TypeError) as exc:
            raise TailNotRepairable(f"the row before the cut one cannot be read either ({exc})") from exc
        seal = ledger._read_head(workspace)
        if seal != last and f'"prev_row_hash":"{last}"'.encode() not in cut:
            raise TailNotRepairable("neither the seal nor the cut row follows the last whole row: rows may be missing")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        aside = path.parent / f"cut-row-{stamp}-{secrets.token_hex(3)}"
        aside.mkdir()
        for name, content in (("served.jsonl", data), ("served.head", (seal or "").encode()), ("cut-row", cut)):
            with open(aside / name, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
        with open(path, "r+b") as handle:
            handle.truncate(len(whole))
            handle.flush()
            os.fsync(handle.fileno())
        ledger._write_head(workspace, last)
    verdict = ledger.verify_served_chain(workspace)
    return {"moved_bytes": len(cut), "moved_to": str(aside), "rows": verdict.rows_checked, "chain_ok": verdict.ok, "reason": verdict.reason}
