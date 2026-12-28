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
from .private_files import OWNER_FOLDER, owner_only

__all__ = ["TailNotRepairable", "repair_cut_row", "tail_state", "unproven_repairs"]


_ASIDE = "cut-row-"
#: A file in the folder of a repair whose seal was not that of the last whole row: it seals the cut row, or a later one.
_UNPROVEN = "later-rows-unproven"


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


def unproven_repairs(workspace: str | Path) -> list[str]:
    """The folders of the repairs after which nothing on disk proves that the cut row was the last one."""
    return [f.parent.name for f in sorted(Path(ledger.ledger_path(workspace)).parent.glob(f"{_ASIDE}*/{_UNPROVEN}"))]


def tail_state(workspace: str | Path) -> dict[str, Any]:
    """``{"recording": ...}`` for the doctor report, with the reason and the command when no row can be added."""
    if not ledger.ledger_enabled(workspace):
        return {"recording": False, "reason": "off in the config"}
    unproven = unproven_repairs(workspace)
    known: dict[str, Any] = {"later_rows_unproven": unproven} if unproven else {}
    try:
        ledger._next_link(workspace)
    except (OSError, ValueError) as exc:
        state: dict[str, Any] = {"recording": False, "reason": str(exc), **known}
        try:
            cut = _cut(Path(ledger.ledger_path(workspace)).read_bytes())[1]
        except OSError:
            cut = b""
        if cut.strip():
            state["advice"] = "the last row was cut, as by a power failure: `mm doctor --repair-served-ledger`"
        return state
    return {"recording": True, **known}


def repair_cut_row(workspace: str | Path) -> dict[str, Any]:
    """Move a cut last row and its seal aside, and seal the last whole row.

    The cut row must follow the last whole row: the seal is that of the last whole row, or the cut row names that
    row as the one before it. In the second case the seal belongs to the cut row or to a row after it, and nothing
    on disk can tell which. The answer says so (``later_rows_unproven``), a file in the folder keeps it, and
    ``mm doctor`` shows it from then on. The seal is written before the cut row goes: a stop between the two
    leaves a ledger that this function repairs.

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
        aside = path.parent / f"{_ASIDE}{stamp}-{secrets.token_hex(3)}"
        aside.mkdir(mode=OWNER_FOLDER)
        files = [("served.jsonl", data), ("served.head", (seal or "").encode()), ("cut-row", cut)]
        if seal != last:
            files.append((_UNPROVEN, f"the seal {seal} is not that of the last whole row {last}\n".encode()))
        for name, content in files:
            with open(aside / name, "wb", opener=owner_only) as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
        ledger._write_head(workspace, last)
        with open(path, "r+b", opener=owner_only) as handle:
            handle.truncate(len(whole))
            handle.flush()
            os.fsync(handle.fileno())
    verdict = ledger.verify_served_chain(workspace)
    return {
        "moved_bytes": len(cut),
        "moved_to": str(aside),
        "rows": verdict.rows_checked,
        "chain_ok": verdict.ok,
        "reason": verdict.reason,
        "later_rows_unproven": bool(unproven_repairs(workspace)),
    }
