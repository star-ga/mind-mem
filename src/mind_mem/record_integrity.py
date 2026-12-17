# Copyright 2026 STARGA, Inc.
"""Read-only survey of past record loss: ``mm record-integrity``.

Before a write door claimed its ids with a create-only write, a record could
be replaced under its own id while the writer reported success. This survey
shows an operator where that may have happened in a store. It reads two
independent sources and changes nothing:

* the store: a block whose stored ``updated`` time is later than its
  ``created`` time was rewritten after it was created (backends that keep
  those times, i.e. Postgres), and
* the audit trail ``memory/evidence_chain.jsonl``: a block id that closed a
  write scope more than once was landed more than once, so every landing but
  the last was replaced.

Neither is proof of loss on its own (an approved status change also rewrites
a block), so each finding names its evidence and the survey says "candidate".
Exit status: 0 nothing found, 1 candidates found or a write still pending (a
refused or unreadable WAL entry, an undo journal), 2 the store could not be read.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from typing import Any

_ID_DAY_RE = re.compile(r"^([A-Za-z]+)-(\d{8})-\d+$")

#: Verbs of the scopes whose doors mint a new id for each record. Scopes of other verbs (an apply, a restore,
#: a migration, a re-stamp) rewrite a record that exists, so landing one id again under them is not a loss.
_MINTING_VERBS = frozenset({"WRITE", "CONTRADICT", "DRIFT"})

#: A row is created with both times set to one instant, so any later update time means a rewrite.
_SAME_INSTANT = 0.0


def _parse_time(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _day_of(block_id: str) -> str:
    found = _ID_DAY_RE.match(block_id)
    return found.group(2) if found else ""


def _store_findings(workspace: str) -> tuple[int, bool, list[dict[str, Any]]]:
    """``(blocks read, store keeps times, candidates)`` from the store's own timestamps."""
    from .storage import get_block_store

    store = get_block_store(workspace)
    blocks = store.get_all(active_only=False)
    keeps_times = any(b.get("_created_at") and b.get("_updated_at") for b in blocks)
    found: list[dict[str, Any]] = []
    for block in blocks:
        created, updated = _parse_time(block.get("_created_at")), _parse_time(block.get("_updated_at"))
        if created is None or updated is None or (updated - created).total_seconds() <= _SAME_INSTANT:
            continue
        block_id = str(block.get("_id") or "")
        found.append(
            {
                "id": block_id,
                "day": _day_of(block_id),
                "kind": "rewritten_after_create",
                "created": str(block["_created_at"]),
                "updated": str(block["_updated_at"]),
            }
        )
    return len(blocks), keeps_times, found


def _trail_findings(workspace: str) -> tuple[int, list[dict[str, Any]]]:
    """``(rows read, candidates)`` from write scopes in the evidence trail that landed one id repeatedly."""
    path = os.path.join(workspace, "memory", "evidence_chain.jsonl")
    landings: dict[str, list[str]] = defaultdict(list)
    rows = 0
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                meta = row.get("metadata") if isinstance(row, dict) else None
                if not isinstance(meta, dict) or meta.get("write_phase") != "closed" or meta.get("scope_outcome") != "ok":
                    continue
                rows += 1
                if str(meta.get("scope_verb", "WRITE")) not in _MINTING_VERBS:
                    continue
                for block_id in meta.get("landed") or []:
                    landings[str(block_id)].append(str(row.get("timestamp", "")))
    found = [
        {
            "id": block_id,
            "day": _day_of(block_id),
            "kind": "landed_more_than_once",
            "landings": len(times),
            "first": times[0],
            "last": times[-1],
        }
        for block_id, times in sorted(landings.items())
        if len(times) > 1
    ]
    return rows, found


def survey(workspace: str) -> dict[str, Any]:
    """The survey of *workspace* as a plain dict. Changes nothing."""
    blocks, keeps_times, from_store = _store_findings(workspace)
    rows, from_trail = _trail_findings(workspace)
    findings = sorted(from_store + from_trail, key=lambda f: (f["day"], f["id"], f["kind"]))
    days: dict[str, int] = defaultdict(int)
    for item in findings:
        days[item["day"] or "-"] += 1
    return {
        "workspace": os.path.realpath(workspace),
        "blocks_read": blocks,
        "store_keeps_times": keeps_times,
        "audit_scopes_read": rows,
        "candidates": len(findings),
        "days": dict(sorted(days.items())),
        "findings": findings,
        "pending_writes": _pending_writes(workspace),
    }


def _pending_writes(workspace: str) -> list[dict[str, Any]]:
    """Refused or unreadable 5.0.3 WAL entries and pending undo journals (``mm wal-status``): loud until the operator settles them."""
    from .wal_resolve import wal_status

    rows = wal_status(workspace, receipts=False)
    return [row for row in rows if row.get("kind") == "undo_journal" or row.get("refused") or row.get("status") == "unreadable"]


def _print(report: dict[str, Any]) -> None:
    print(f"workspace: {report['workspace']}")
    print(f"  blocks read: {report['blocks_read']}; audit write scopes read: {report['audit_scopes_read']}")
    if not report["store_keeps_times"]:
        print("  note: this store keeps no created/updated times; only the audit trail was compared")
    from .apply_writes import _settle_with

    for row in report.get("pending_writes", []):  # each with the step that settles it, as every apply reply names it
        print(f"  pending: {_settle_with(report['workspace'], row)}")
    if not report["candidates"]:
        print("  no record shows signs of replacement")
        return
    print(f"  {report['candidates']} candidate(s) of replaced records, by day: {report['days']}")
    for item in report["findings"]:
        detail = {k: v for k, v in item.items() if k not in ("id", "day", "kind")}
        print(f"    {item['id']}  {item['kind']}  {detail}")


def cmd_record_integrity(args: argparse.Namespace) -> int:
    workspace = os.path.abspath(os.path.expanduser(getattr(args, "workspace", ".") or "."))
    if not os.path.isdir(workspace):
        print(f"error: no workspace at {workspace}", file=sys.stderr)
        return 2
    try:
        report = survey(workspace)
    except Exception as exc:  # the store cannot be opened: say so, never report a clean store
        print(f"error: the store could not be read ({exc.__class__.__name__}: {exc})", file=sys.stderr)
        return 2
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2))
    else:
        _print(report)
    return 1 if report["candidates"] or report["pending_writes"] else 0


def add_integrity_parser(subparsers: Any) -> argparse.ArgumentParser:
    """Register ``mm record-integrity`` on *subparsers* and return its parser."""
    parser: argparse.ArgumentParser = subparsers.add_parser(
        "record-integrity",
        help="Read-only survey of days and ids where a stored record shows signs of having been replaced.",
        description=(
            "Compare each block's stored created and updated times, and the audit trail's write scopes, to find "
            "ids that were rewritten or landed more than once, and name every write-ahead entry or undo still pending. "
            "Read-only. Exits 1 when candidates are found or a write is pending."
        ),
    )
    parser.add_argument("workspace", nargs="?", default=".", help="workspace directory (default: .)")
    parser.add_argument("--json", action="store_true", help="Machine-readable output.")
    parser.set_defaults(func=cmd_record_integrity)
    return parser
