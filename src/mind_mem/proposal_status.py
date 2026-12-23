# Copyright 2026 STARGA, Inc.
"""The status write of a proposal (apply, reject, rollback), moved out of ``apply_engine``.

``_mark_proposal_status`` takes ``FileLock(source_file)``, the lock that
staging (``stage_supersede_decision``) and every other writer of a proposal
file take. Up to 5.0.3 it took ``FileLock(source_file + ".lock")``,
whose lock file is ``<file>.lock.lock``: the two never excluded each other,
and a proposal staged during a status write was lost while its caller was
told it was staged. The names stay importable from ``apply_engine``.
"""

from __future__ import annotations

import json
import re
import sys

from .mind_filelock import LockTimeout
from .sealed_text import write_lock


def _sanitize_reason_for_markdown(reason: str) -> str:
    """Escape Markdown control chars so a rationale can't break block framing.

    The reason is written into a ``Reason: <text>`` line inside the
    proposal's Markdown block and must not let a malicious operator
    terminate the block early (``[TYPE-id]``) or inject new headers
    / block-quotes that could mimic a status change.
    """
    from .block_parser import continues_field

    normalized = reason.replace("\r\n", "\n")
    out_lines = []
    for index, ln in enumerate(normalized.split("\n")):
        if index and not continues_field("  " + ln):
            # A later line is written indented under its key; one the reader would not continue
            # (a PEM armour line, a list item) would become a stray line the status rewrite refuses.
            out_lines.append("\\" + ln.lstrip())
        elif re.match(r"^\[[A-Z]+-[^\]]+\]", ln):
            # New proposal-block delimiter — escape so parsing stops only
            # where we placed the boundary.
            out_lines.append("\\" + ln)
        elif re.match(r"^\s*#", ln):
            # Markdown header that could render as a section break.
            out_lines.append("\\" + ln.lstrip())
        elif re.match(r"^\s*(Status|Applied|Rejected|RolledBack|Reason|Proposal):", ln):
            # Key-like line that looks like a governance field — escape
            # the leading keyword so readers don't mistake it for a real
            # state transition.
            out_lines.append("\\" + ln.lstrip())
        else:
            out_lines.append(ln)
    return "\n".join(out_lines)


def _proposal_status_line(lines, proposal_id):
    """Index of the ``Status:`` line of *proposal_id*'s block in *lines*, or ``-1`` (the sink's search)."""
    from .proposal_sink import _status_line

    return _status_line(lines, proposal_id)


def _mark_proposal_status(source_file, proposal_id, new_status, *, reason=""):
    """Update the Status field in the proposal's source file.

    v3.6.1: when ``reason`` is provided, append a ``Reason: <text>``
    line inside the proposal block (directly after the Status line) so
    the rationale is preserved next to the status change in the same
    Markdown block the proposal lives in.

    Safety:
    - File lock via :class:`FileLock` to serialize concurrent
      rejection/rollback calls on the same proposal file.
    - Bounds-checked insertion — if Status is the last line, reason
      rows are appended without an IndexError.
    - Every status change appends a fresh (timestamped) audit block,
      even if a prior ``Reason:`` line exists from an earlier state
      transition. This preserves the complete rejection-then-rollback
      history instead of silently dropping the new rationale.
    - Reason text is escaped so ``[FOO-bar]`` at line start cannot
      terminate the proposal block early (Markdown injection).

    Returns:
        bool: ``True`` when the status change + rationale were persisted.
        ``False`` on LockTimeout or I/O failure — callers must surface
        the failure up through the MCP return shape so operators don't
        get a false-success confirmation.
    """
    from .apply_engine import _utc_stamp
    from .proposal_sink import write_proposal_status

    annotations: list[tuple[str, str]] = []
    continuation: list[str] = []
    if reason:
        first, *continuation = _sanitize_reason_for_markdown(reason.strip()).split("\n")
        annotations = [("".join(part.capitalize() for part in new_status.split("_")), _utc_stamp()), ("Reason", first)]
    lock = write_lock(source_file, timeout=5.0)  # the rotation lock, then the lock staging takes (FileLock(path))
    try:
        with lock:
            # The one rewrite of a proposal file: it refuses a CR or LF in a value and any change
            # to ProposedBy, reads its output back, and writes nothing when it refuses.
            write_proposal_status(source_file, proposal_id, new_status, annotations, continuation)
        return True
    except LookupError as e:
        # No block carries this exact ProposalId, or its block has no Status line. Reporting
        # success here is what let an apply write an `applied` receipt while the proposal stayed
        # `staged`.
        print(f"WARNING: {e}; status not recorded", file=sys.stderr)
        return False
    except ValueError as e:
        print(f"WARNING: proposal status write for {proposal_id} refused in {source_file}: {e}", file=sys.stderr)
        return False
    except LockTimeout as e:
        print(
            f"WARNING: Could not acquire lock for proposal status update in {source_file}: {e}",
            file=sys.stderr,
        )
        return False
    except (OSError, IOError, json.JSONDecodeError) as e:
        print(f"WARNING: Could not update proposal status in {source_file}: {e}", file=sys.stderr)
        return False
