# Copyright 2026 STARGA, Inc.
"""Child process of the crash-point tests: apply one proposal and end with ``os._exit(17)`` at the named fault point.

``python crash_child.py <workspace> <point> <proposal id> <apply|undo|rollback>``.
In ``undo`` mode the post-check fails, so the crash lands inside the undo. In
``rollback`` mode the apply commits and the operator rollback crashes. The
op-level points count only inside an op span, so a receipt or snapshot write
does not trigger them. Exit 17: crashed at the point; exit 0: never reached.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys

OP_LEVEL = {"after_journal", "after_stamp", "after_replace", "after_row_write"}


def main() -> None:
    ws, point, proposal_id, mode = sys.argv[1:5]
    os.environ["MIND_MEM_SCOPE"] = "admin"
    from mind_mem import _fault_points, apply_engine
    from mind_mem.undo_journal import in_op_span

    def crash(name: str) -> None:
        if name == point and (name not in OP_LEVEL or in_op_span()):
            os._exit(17)

    calls: list[str] = []

    def checks(_ws: str) -> tuple[bool, list[str]]:
        calls.append(_ws)
        return (mode != "undo" or len(calls) == 1), ["crash child checks"]

    apply_engine.check_preconditions = checks
    _fault_points.arm(crash if mode != "rollback" else None)
    with contextlib.redirect_stdout(io.StringIO()):
        result = apply_engine.apply_proposal(ws, proposal_id)
        if mode == "rollback" and result[0]:
            _fault_points.arm(crash)
            ts = os.path.basename(os.path.dirname(result[1].split("Receipt: ", 1)[1].split(";")[0].strip()))
            result = (apply_engine.rollback(ws, ts, reason="crash points"), result[1])
    print(f"point not reached; apply returned {result}", file=sys.stderr, flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
