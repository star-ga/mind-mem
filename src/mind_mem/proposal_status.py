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

from .mind_filelock import FileLock, LockTimeout

_LINE_END = re.compile("\r\n|[\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]")  # the ends of line of ``str.splitlines`` and of a text-mode read
#: The same without a lone CR: a status writer refuses a CR in a reason (the proposal sink), so only the other separators are
#: one line end here. A door whose free text must not be refused (the rollback) turns every line end into LF first.
_REASON_END = re.compile("\r\n|[\v\f\x1c\x1d\x1e\x85\u2028\u2029]")


def _sanitize_reason_for_markdown(reason: str) -> str:
    """Escape Markdown control chars so a rationale can't break block framing.

    The reason is written into a ``Reason: <text>`` line inside the
    proposal's Markdown block and must not let a malicious operator
    terminate the block early (``[TYPE-id]``) or inject new headers
    / block-quotes that could mimic a status change.
    """
    normalized = _REASON_END.sub("\n", reason)  # every separator a reader honours but a lone CR (the writer refuses it)
    out_lines = []
    for ln in normalized.split("\n"):
        if re.match(r"^\[[A-Z]+-[^\]]+\]", ln):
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


def line_ends_as_lf(text: object) -> str:
    """*text* with every line end a reader honours (:data:`_LINE_END`) as one LF."""
    return _LINE_END.sub("\n", str(text))


def continued(text: object) -> str:
    """*text* as one field of a receipt: every line after the first is indented, so free text never starts a field at column 0.

    A line end of any kind (:data:`_LINE_END`) counts, because a reader of the receipt honours every one of them.
    """
    return "\n  ".join(line_ends_as_lf(text).split("\n"))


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
    lock = FileLock(source_file, timeout=5.0)  # the lock staging takes (FileLock(path)), never "<file>.lock.lock"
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
