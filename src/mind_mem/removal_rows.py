# Copyright 2026 STARGA, Inc.
"""Deletes that removed a block and have no removal row, and the row written later from the deletion journal.

A delete writes three things: the row that admits it, the entry of the deletion journal with the block, and the row that
says what was removed. A process that ends after the second one leaves a delete that the audit trail does not finish.
:func:`find` joins the three: an admitted delete with no removal row, whose scope runs no more, and the journal entries
that belong to it. An admitted delete that removed nothing has no entry, and is not named.

:func:`write_missing` writes the removal row of each such delete. The row is a new one at the end of the chain. It says
``recorded_late`` and gives the time of the journal entry in ``removed_at``. A delete of an id that is not there any more
calls it, and so does ``mm anchor --apply``. ``mind-mem-verify`` counts what is left (:func:`check`).

A Markdown or encrypted store writes its journal before the block leaves the file. There an entry counts only when it is
the last one of its id and no file holds the id now. When the id came back in between, the files do not show whether the
first delete took it, so nothing is claimed.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Final

from .deletion_journal import Deleted, in_database, parse_time, read_journal
from .observability import get_logger
from .step_owner import has_ended

if TYPE_CHECKING:
    from .verify_cli import VerifyReport

_log = get_logger("removal_rows")

__all__ = ["RemovalReport", "Unrecorded", "check", "find", "listing", "report", "settle", "write_missing"]

#: How far the clock of a database can be from the clock of the evidence chain.
_DATABASE_SKEW: Final = timedelta(minutes=5)


@dataclass
class _Scope:
    """One admitted delete. ``covers`` is ``None`` for a batch of 5.0.7 or older, whose row names no id."""

    row: Any
    covers: frozenset[str] | None
    closed: Any = None
    entries: list[Deleted] = field(default_factory=list)

    def may_hold(self, block_id: str) -> bool:
        return self.covers is None or block_id in self.covers


@dataclass(frozen=True)
class Unrecorded:
    """An admitted delete with no removal row, and the journal entries of what it removed."""

    row: Any
    entries: tuple[Deleted, ...]

    @property
    def block_ids(self) -> tuple[str, ...]:
        return tuple(entry.block_id for entry in self.entries)


@dataclass(frozen=True)
class RemovalReport:
    """What :func:`find` saw: the deletes with no removal row, and how many admitted deletes run now."""

    unrecorded: tuple[Unrecorded, ...] = ()
    running: int = 0


def _covered(row: Any, meta: Mapping[str, Any]) -> frozenset[str] | None:
    named = meta.get("covers")
    if isinstance(named, list):
        return frozenset(map(str, named))
    return frozenset({str(row.target_block_id)}) if meta.get("covers_count") == 1 else None


def _scopes(rows: Iterable[Any]) -> list[_Scope]:
    """Each admitted delete with its removal row."""
    from .governance_gate import OP_DELETE, PHASE_ADMITTED, PHASE_REMOVED

    scopes: list[_Scope] = []
    for row in rows:
        meta = row.metadata or {}
        if meta.get("operation") != OP_DELETE:
            continue
        if meta.get("delete_phase") == PHASE_ADMITTED:
            scopes.append(_Scope(row, _covered(row, meta)))
        elif meta.get("delete_phase") == PHASE_REMOVED:
            link = meta.get("admission_evidence_id")  # a row of 5.0.7 or older has none: the last open scope of its subject
            own = (s for s in reversed(scopes) if s.closed is None)
            fits = (s for s in own if (s.row.evidence_id == link if link else s.row.target_block_id == row.target_block_id))
            if (scope := next(fits, None)) is not None:
                scope.closed = row
    return scopes


def _take_recorded(scopes: Iterable[_Scope], entries: list[Deleted], skew: timedelta) -> list[Deleted]:
    """*entries* without those that a removal row accounts for."""
    left = list(entries)
    closed = [scope for scope in scopes if scope.closed is not None]
    for scope in sorted(closed, key=lambda s: s.covers is None):  # a row that names its ids chooses first
        meta = scope.closed.metadata or {}
        end = parse_time(meta.get("removed_until") or meta.get("removed_at")) or scope.closed.timestamp
        sole = scope.closed.payload_hash if meta.get("removed_count") == 1 else ""
        window = [e for e in left if scope.row.timestamp - skew <= e.at <= end + skew and scope.may_hold(e.block_id)]
        window.sort(key=lambda e: (bool(sole) and _digest(e) != sole, e.at > end, abs(end - e.at)))
        taken: dict[str, Deleted] = {}
        for entry in window:
            if len(taken) < int(meta.get("removed_count") or 0):
                taken.setdefault(entry.block_id, entry)
        done = {id(entry) for entry in taken.values()}
        left = [entry for entry in left if id(entry) not in done]
    return left


def _digest(entry: Deleted) -> str:
    return hashlib.sha256(entry.content.encode("utf-8")).hexdigest()


def _that_left(open_entries: list[Deleted], entries: Iterable[Deleted], store: Any) -> list[Deleted]:
    """Those of *open_entries* whose block left its file and did not come back."""
    if in_database(store) or not open_entries:
        return open_entries
    last = {entry.block_id: entry.at for entry in entries}  # the oldest first
    live = {str(block.get("_id")) for block in store.get_all(active_only=False)}
    return [entry for entry in open_entries if entry.at == last[entry.block_id] and entry.block_id not in live]


def find(workspace: str, store: Any, rows: Iterable[Any]) -> RemovalReport:
    """The admitted deletes in the evidence *rows* that removed a block of *store* and have no removal row. Reads only.

    The journal is read only when an admitted delete has no removal row.
    """
    scopes = _scopes(rows)
    unfinished = [scope for scope in scopes if scope.closed is None]
    if not unfinished:
        return RemovalReport()
    ended = [s for s in unfinished if has_ended((s.row.metadata or {}).get("scope_owner"), s.row.evidence_id, s.row.timestamp)]
    skew = _DATABASE_SKEW if in_database(store) else timedelta(0)
    entries = read_journal(workspace, store, min(scope.row.timestamp for scope in unfinished) - skew)
    for entry in _that_left(_take_recorded(scopes, entries, skew), entries, store):
        at = entry.at
        if own := [s for s in unfinished if s.row.timestamp - skew <= at and s.may_hold(entry.block_id)]:
            nearest = max(own, key=lambda s: (s.covers is not None, s.row.timestamp <= at, -abs(at - s.row.timestamp)))
            nearest.entries.append(entry)
    found = tuple(Unrecorded(scope.row, tuple(scope.entries)) for scope in ended if scope.entries)
    return RemovalReport(found, len(unfinished) - len(ended))


def _evidence_rows(workspace: str) -> list[Any]:
    path = os.path.join(workspace, "memory", "evidence_chain.jsonl")
    if not os.path.isfile(path):
        return []
    from .evidence_objects import EvidenceChain

    chain = EvidenceChain(store_path=path)
    return chain.get_latest(n=len(chain))


def report(workspace: str) -> RemovalReport:
    """:func:`find` for the store and the evidence chain of *workspace*."""
    from .storage import get_block_store

    return find(workspace, get_block_store(workspace), _evidence_rows(workspace))


# --------------------------------------------------------------------------- The writer side


def _texts(workspace: str, item: Unrecorded) -> dict[str, Any]:
    """The Markdown records of *item* that the audit trail still expects, as removed."""
    from .landed_text import report as text_report

    texts: dict[str, dict[str, str]] = {}
    gone = frozenset(item.block_ids)
    for name, bid in text_report(workspace).missing:
        if bid in gone:
            texts.setdefault(name, {})[bid] = ""
    return {"texts": texts} if texts else {}


def _late_metadata(item: Unrecorded, root: str) -> dict[str, Any]:
    from .governance_gate import OP_DELETE, OUTCOME_ERROR, PHASE_REMOVED

    first, last = item.entries[0].at.isoformat(), item.entries[-1].at.isoformat()
    return {
        "delete_phase": PHASE_REMOVED,
        "operation": OP_DELETE,
        "admission_evidence_id": item.row.evidence_id,
        "removed_count": len(item.entries),
        "merkle_root": root,
        "scope_outcome": OUTCOME_ERROR,  # the scope did not end as a scope does
        "recorded_late": True,
        "removed_at": first,
        **({"removed_until": last} if last != first else {}),
    }


def write_missing(workspace: str, *, ids: Collection[str] | None = None, actor: str = "") -> list[Unrecorded]:
    """Write the removal row of each delete of *workspace* that has none, or only of those that removed one of *ids*."""
    from .governance_gate import DELETE_VERB, get_gate
    from .landed_text import write_parts
    from .merkle_tree import MerkleTree
    from .mind_filelock import FileLock

    with FileLock(os.path.join(workspace, "memory", "late_rows")):  # two writers never write one row two times
        found = [item for item in report(workspace).unrecorded if ids is None or not set(ids).isdisjoint(item.block_ids)]
        for item in found:
            tree = MerkleTree()
            tree.build([(entry.block_id, _digest(entry)) for entry in item.entries])
            gate, subject, where = get_gate(workspace), item.row.target_block_id, item.row.target_file
            scope = SimpleNamespace(actor=actor, evidence_id=item.row.evidence_id)
            gate.admit(
                action=DELETE_VERB,
                block_id=subject,
                content=item.entries[0].content if len(item.entries) == 1 else tree.root_hash,
                actor=actor,
                target_file=where,
                metadata={**_late_metadata(item, tree.root_hash), **write_parts(gate, scope, subject, where, _texts(workspace, item))},
            )
    return found


def settle(workspace: str, rows: Iterable[Any], ids: Collection[str], actor: str) -> None:
    """After a delete that found nothing: the rows that an earlier delete of *ids* did not write. *rows* is the evidence.

    The delete itself is done, so an error here goes to the log. ``mind-mem-verify`` names what is still missing.
    """
    from .erase_log import logged_text
    from .storage import get_block_store

    try:
        found = find(workspace, get_block_store(workspace), rows)
        if any(not set(ids).isdisjoint(item.block_ids) for item in found.unrecorded):
            write_missing(workspace, ids=ids, actor=actor)
    except Exception as exc:
        _log.warning("removal_rows_not_written", error=logged_text(exc, workspace))


# --------------------------------------------------------------------------- The operator's view


def listing(found: RemovalReport, limit: int = 20) -> list[str]:
    """The lines that ``mm anchor`` prints for *found*; none when every delete has its row."""
    if not found.unrecorded:
        return []
    lines = [f"\n{len(found.unrecorded)} delete(s) with no removal row (--apply writes them from the deletion journal):"]
    for item in found.unrecorded[:limit]:
        more = f" and {len(item.entries) - 5} more" if len(item.entries) > 5 else ""
        lines.append(f"  {item.entries[0].at.isoformat()}  {', '.join(item.block_ids[:5])}{more}")
    return lines + ([f"  … and {len(found.unrecorded) - limit} more"] if len(found.unrecorded) > limit else [])


def check(workspace: str, verdict: VerifyReport, *, strict: bool = False) -> None:
    """The ``removal_rows`` row of ``mind-mem-verify``: it names a delete by its evidence id, never by a block id."""
    from .storage.corpus_files import pass_refusal
    from .verify_cli import EXIT_OK, EXIT_REMOVAL

    try:
        found = report(workspace)
    except Exception as exc:
        pass_refusal(exc)  # an encrypted store that refuses is the answer of the command
        why = f"the deletion journal can not be read ({type(exc).__name__}), so deletes with no removal row are not known"
        verdict.record_absent("removal_rows", "deletion journal", why, strict=strict, details={"unrecorded": None})
        return
    ids = [item.row.evidence_id for item in found.unrecorded]
    details = {"unrecorded": len(ids), "admission_ids": ids, "running": found.running}
    if not ids:
        verdict.record("removal_rows", True, "every delete that removed a block has its removal row", details=details)
        return
    text = f"{len(ids)} delete(s) removed a block and have no removal row: {ids[:3]} — run `mm anchor` to list them"
    verdict.record("removal_rows", False, f"{text} and `mm anchor --apply` to write the rows", details=details)
    if verdict.exit_code == EXIT_OK:
        verdict.exit_code = EXIT_REMOVAL
