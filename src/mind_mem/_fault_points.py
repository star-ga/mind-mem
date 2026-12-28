# Copyright 2026 STARGA, Inc.
"""Named crash points of the apply and its undo, for the crash-point tests only.

Each :func:`fire` reads one module global and returns at once while no test
armed it, so the production path pays one global read and one compare. A
test arms it with :func:`arm`; the armed callback may end the process with
``os._exit`` to leave the workspace exactly as a crash at that point would.

The points: ``after_journal`` (the undo journal line is fsynced),
``after_stamp`` (the write ids are stamped), ``after_replace`` (the file is
replaced), ``after_row_write`` (a Postgres row write inside its transaction),
``between_ops``, ``post_checks``, ``after_status`` (the proposal says
``applied``, the journal is not sealed yet), ``scope_closed`` (the scope of
the apply wrote its record, the journal is still in the WAL folder), ``apply_receipt`` (the apply stands,
its receipt does not say so yet), ``undo_receipt`` (a failed apply is undone, its receipt does not say so yet),
``undo_plan`` (the undo decided, before its first write), ``undo_file`` (the undo put back one more file or
one Postgres transaction), ``rollback_undone`` (an operator rollback's undo
ran, its receipt is not written) and ``rollback_receipt`` (its receipt is
written, its proposal status is not).
"""

from __future__ import annotations

from collections.abc import Callable

POINTS = frozenset(
    {
        "after_journal",
        "after_stamp",
        "after_replace",
        "after_row_write",
        "between_ops",
        "post_checks",
        "after_status",
        "scope_closed",
        "apply_receipt",
        "undo_receipt",
        "undo_plan",
        "undo_file",
        "rollback_undone",
        "rollback_receipt",
    }
)
_ARMED: Callable[[str], None] | None = None


def fire(name: str) -> None:
    """Call the armed callback with *name*; a no-op while no test armed one."""
    if _ARMED is not None:
        _ARMED(name)


def arm(callback: Callable[[str], None] | None) -> None:
    """Arm (or with ``None`` disarm) the callback every :func:`fire` calls."""
    global _ARMED
    _ARMED = callback
