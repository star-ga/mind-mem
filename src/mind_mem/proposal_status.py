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
import os
import re
import sys

from .mind_filelock import FileLock, LockTimeout

_LINE_END = re.compile("\r\n|[\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]")  # the ends of line of ``str.splitlines`` and of a text-mode read


def _sanitize_reason_for_markdown(reason: str) -> str:
    """Escape Markdown control chars so a rationale can't break block framing.

    The reason is written into a ``Reason: <text>`` line inside the
    proposal's Markdown block and must not let a malicious operator
    terminate the block early (``[TYPE-id]``) or inject new headers
    / block-quotes that could mimic a status change.
    """
    normalized = _LINE_END.sub("\n", reason)  # every separator a reader honours, so none can start a line it does not see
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


def continued(text: object) -> str:
    """*text* as one field of a receipt: every line after the first is indented, so free text never starts a field at column 0.

    A line end of any kind (:data:`_LINE_END`) counts, because a reader of the receipt honours every one of them.
    """
    return "\n  ".join(_LINE_END.sub("\n", str(text)).split("\n"))


_PROPOSAL_BLOCK_HEADER_RE = re.compile(r"^\[[A-Z]+-[^\]]+\]")


def _proposal_status_line(lines, proposal_id):
    """Index of the ``Status:`` line of *proposal_id*'s block in *lines*, or ``-1``.

    The block is the span from its ``[ID]`` header to the next header, and
    it is the one whose ``ProposalId:`` line is exactly *proposal_id* (not a
    prefix of a longer id). Field order inside a block is free — the parser
    that ``find_proposal`` uses accepts ``Status:`` before ``ProposalId:`` —
    so the Status line is searched for in the whole block, not only after
    the ProposalId line.
    """
    target = f"ProposalId: {proposal_id}"
    for idx, line in enumerate(lines):
        if line.strip() != target:
            continue
        start = idx
        while start > 0 and not _PROPOSAL_BLOCK_HEADER_RE.match(lines[start]):
            start -= 1
        end = idx + 1
        while end < len(lines) and not _PROPOSAL_BLOCK_HEADER_RE.match(lines[end]):
            end += 1
        for j in range(start, end):
            if lines[j].startswith("Status:"):
                return j
        return -1
    return -1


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

    lock = FileLock(source_file, timeout=5.0)  # the lock staging takes (FileLock(path)), never "<file>.lock.lock"
    try:
        with lock:
            with open(source_file, "r", encoding="utf-8") as f:
                content = f.read()
            lines = content.split("\n")
            status_idx = _proposal_status_line(lines, proposal_id)
            if status_idx < 0:
                # Nothing to write: no block carries this exact ProposalId,
                # or its block has no Status line. Reporting success here is
                # what let an apply write an `applied` receipt while the
                # proposal stayed `staged` (the Status line came before the
                # ProposalId line, which the old forward-only scan missed).
                print(
                    f"WARNING: no Status line for proposal {proposal_id} in {source_file}; status not recorded",
                    file=sys.stderr,
                )
                return False
            lines[status_idx] = f"Status: {new_status}"
            if reason and status_idx >= 0:
                sanitized = _sanitize_reason_for_markdown(reason.strip())
                first, *rest = sanitized.split("\n")
                timestamp = _utc_stamp()
                reason_lines = [f"{new_status.capitalize()}: {timestamp}", f"Reason: {first}"]
                for line in rest:
                    reason_lines.append(f"  {line}")
                # Always append the new status + reason block after the
                # Status line, even when an older Reason: already exists —
                # that way a proposal that cycles rejected → reopened →
                # rejected-again keeps both rationales, not just the first.
                # Bounds-safe: slice assignment works at len(lines), so
                # inserting after the final line just appends.
                insert_at = min(status_idx + 1, len(lines))
                lines[insert_at:insert_at] = reason_lines
            tmp_path = source_file + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            os.replace(tmp_path, source_file)
            # Read it back: the status is only recorded if the file now says so.
            with open(source_file, "r", encoding="utf-8") as f:
                landed = f.read().split("\n")
            landed_idx = _proposal_status_line(landed, proposal_id)
            if landed_idx < 0 or landed[landed_idx].strip() != f"Status: {new_status}":
                print(f"WARNING: proposal status write for {proposal_id} did not land in {source_file}", file=sys.stderr)
                return False
        return True
    except LockTimeout as e:
        print(
            f"WARNING: Could not acquire lock for proposal status update in {source_file}: {e}",
            file=sys.stderr,
        )
        return False
    except (OSError, IOError, json.JSONDecodeError) as e:
        print(f"WARNING: Could not update proposal status in {source_file}: {e}", file=sys.stderr)
        return False
