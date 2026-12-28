# Copyright 2026 STARGA, Inc.
"""Deletes that removed a block and have no removal row, and the row written later from the deletion journal.

A delete writes three things: the row that admits it, the entry of the deletion journal with the block, and the row that
says what was removed. A process that ends after the second one leaves a delete that the audit trail does not finish.
:func:`find` joins the first two by the id of the admission, which the entry carries. A row that says something false is
worse than a missing one, so nothing else joins them: not the id of the block, not the time.

:func:`write_missing` writes the removal row of a delete only when its entry proves that the block left the store with it
(:class:`~mind_mem.deletion_journal.Deleted`). The row is a new one at the end of the chain. It says ``recorded_late`` and
gives the time of the entry in ``removed_at``. A repeated delete calls it, and so does ``mm anchor --removals``.

What is not proven is listed as not known, and nothing is written: an entry of a file store whose delete can have ended
before the block left the file, and an entry of 5.0.7 or older, which names no admission. An entry that another node wrote
into the same database is counted only. ``mind-mem-verify`` fails for a proven delete with no row, and notes the rest
(:func:`check`).
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Final

from .deletion_journal import Deleted, read_journal
from .observability import get_logger
from .step_owner import LONGEST_STEP, has_ended

if TYPE_CHECKING:
    from .verify_cli import VerifyReport

_log = get_logger("removal_rows")

__all__ = [
    "RemovalReport",
    "Unrecorded",
    "check",
    "find",
    "listing",
    "remove_command",
    "report",
    "report_or_error",
    "settle",
    "write_missing",
]

#: The command that writes the rows, as each message names it.
COMMAND: Final = "mm anchor --removals"


@dataclass(frozen=True)
class Unrecorded:
    """An admitted delete with no removal row, the journal entries of what it is proven to have removed, and how many
    entries of it prove nothing."""

    row: Any
    entries: tuple[Deleted, ...]
    unclear: int = 0

    @property
    def block_ids(self) -> tuple[str, ...]:
        return tuple(entry.block_id for entry in self.entries)


@dataclass(frozen=True)
class RemovalReport:
    """What :func:`find` saw: the proven deletes with no row, the entries of which the delete is *not_known*, how many
    entries *others* wrote since the first open delete, and how many admitted deletes run now."""

    unrecorded: tuple[Unrecorded, ...] = ()
    not_known: tuple[Deleted, ...] = ()
    others: int = 0
    running: int = 0


def _meta(row: Any) -> Mapping[str, Any]:
    return row.metadata or {}


def _open_deletes(rows: Iterable[Any]) -> tuple[list[Any], list[Any]]:
    """The admitted deletes with no removal row, and every removal row."""
    from .governance_gate import OP_DELETE, PHASE_ADMITTED, PHASE_REMOVED

    unfinished: dict[str, Any] = {}
    removals = []
    for row in rows:
        meta = _meta(row)
        if meta.get("operation") != OP_DELETE:
            continue
        if meta.get("delete_phase") == PHASE_ADMITTED:
            unfinished[row.evidence_id] = row
        elif meta.get("delete_phase") == PHASE_REMOVED:
            removals.append(row)
            link = meta.get("admission_evidence_id")  # a row of 5.0.7 or older has none: the last open delete of its subject
            link = link or next((key for key in reversed(unfinished) if unfinished[key].target_block_id == row.target_block_id), None)
            unfinished.pop(str(link), None)
    return list(unfinished.values()), removals


def _names_admission(row: Any) -> bool:
    """Whether the delete of *row* wrote its evidence id into the journal: 5.0.8 and later."""
    return "scope_owner" in _meta(row)


def _can_hold(row: Any, ids: Collection[str]) -> bool:
    """Whether the delete of *row* can have removed one of *ids*."""
    named = _meta(row).get("covers")
    if isinstance(named, list):
        return not set(ids).isdisjoint(named)
    return row.target_block_id in ids or _meta(row).get("covers_count") != 1


def _is_proven(entry: Deleted, store: Any, live: Callable[[], set[str]]) -> bool:
    """An encrypted store can put the sealed file back as it was, so there the block must be gone too."""
    return entry.left and (not hasattr(store, "_inner") or entry.block_id not in live())


def _of_an_older_delete(entry: Deleted, deletes: Iterable[Any], removals: Iterable[Any]) -> bool:
    """Whether an open delete of 5.0.7 or older can have written *entry*, and no removal row fits it."""
    end = entry.at + LONGEST_STEP
    return any(row.target_block_id == entry.block_id and row.timestamp <= entry.at <= row.timestamp + LONGEST_STEP for row in deletes) and (
        not any(row.target_block_id == entry.block_id and entry.at <= row.timestamp <= end for row in removals)
    )


def find(workspace: str, make_store: Callable[[], Any], rows: Iterable[Any], ids: Collection[str] | None = None) -> RemovalReport:
    """The admitted deletes in the evidence *rows* with no removal row, joined with the journal. Reads only.

    With *ids* only deletes of 5.0.8 and later that can have removed one of them. No store is made and no journal is read
    when no such delete is open.
    """
    unfinished, removals = _open_deletes(rows)
    ended = [row for row in unfinished if has_ended(_meta(row).get("scope_owner"), row.evidence_id, row.timestamp)]
    running = len(unfinished) - len(ended)
    own = {row.evidence_id: row for row in ended if _names_admission(row) and (ids is None or _can_hold(row, ids))}
    if not (own if ids is not None else ended):
        return RemovalReport(running=running)
    store = make_store()
    entries = read_journal(workspace, store, own, None if ids is not None else min(row.timestamp for row in ended))
    seen: list[set[str]] = []

    def live() -> set[str]:
        if not seen:
            seen.append({str(block.get("_id")) for block in store.get_all(active_only=False)})
        return seen[0]

    proven: dict[str, list[Deleted]] = {}
    unclear: dict[str, list[Deleted]] = {}
    for entry in entries:
        if entry.admission in own:
            (proven if _is_proven(entry, store, live) else unclear).setdefault(entry.admission, []).append(entry)
    found = tuple(Unrecorded(own[key], tuple(of_one), len(unclear.get(key, ()))) for key, of_one in proven.items())
    if ids is not None:
        return RemovalReport(found, running=running)
    last = {entry.block_id: entry.at for entry in entries}
    older = [row for row in ended if not _names_admission(row) and _meta(row).get("covers_count") == 1]
    # a block that is there, or that a later delete took, was not removed by this one
    not_known = [e for of_one in unclear.values() for e in of_one if e.at == last[e.block_id] and e.block_id not in live()]
    not_known += [e for e in entries if not e.admission and _of_an_older_delete(e, older, removals)]
    known = {row.evidence_id for row in unfinished} | {str(_meta(row).get("admission_evidence_id")) for row in removals}
    others = sum(entry.admission not in known for entry in entries) - sum(not entry.admission for entry in not_known)
    return RemovalReport(found, tuple(not_known), others, running)


def _evidence_rows(workspace: str) -> list[Any]:
    path = os.path.join(workspace, "memory", "evidence_chain.jsonl")
    if not os.path.isfile(path):
        return []
    from .evidence_objects import EvidenceChain

    chain = EvidenceChain(store_path=path)
    return chain.get_latest(n=len(chain))


def report(workspace: str, ids: Collection[str] | None = None) -> RemovalReport:
    """:func:`find` for the store and the evidence chain of *workspace*."""
    from .storage import get_block_store

    return find(workspace, lambda: get_block_store(workspace), _evidence_rows(workspace), ids)


def report_or_error(workspace: str) -> tuple[RemovalReport, str]:
    """:func:`report`, or an empty one and the class of the error when the journal can not be read."""
    from .storage.corpus_files import pass_refusal

    try:
        return report(workspace), ""
    except Exception as exc:
        pass_refusal(exc)  # an encrypted store that refuses is the answer of the command
        return RemovalReport(), type(exc).__name__


# --------------------------------------------------------------------------- The writer side


def _texts(workspace: str, item: Unrecorded, rows: Iterable[Any]) -> dict[str, Any]:
    """The Markdown records of *item* that the audit trail still expects, as removed: not one that was written again since."""
    from .landed_text import report as text_report

    gone = {entry.block_id: entry.at for entry in item.entries}
    for row in rows:
        texts = _meta(row).get("texts")
        for noted in texts.values() if isinstance(texts, dict) else ():
            for bid in [bid for bid, digest in noted.items() if digest and bid in gone and row.timestamp > gone[bid]]:
                del gone[bid]  # the record that is missing now is the later one, and another hand took it
    out: dict[str, dict[str, str]] = {}
    for name, bid in text_report(workspace).missing if gone else ():
        if bid in gone:
            out.setdefault(name, {})[bid] = ""
    return {"texts": out} if out else {}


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
        **({"removed_not_known": item.unclear} if item.unclear else {}),
    }


def write_missing(workspace: str, *, ids: Collection[str] | None = None, actor: str = "") -> list[Unrecorded]:
    """Write the removal row of each proven delete of *workspace* that has none, or only of those that removed one of *ids*."""
    from .governance_gate import DELETE_VERB, get_gate
    from .landed_text import write_parts
    from .merkle_tree import MerkleTree
    from .mind_filelock import FileLock

    with FileLock(os.path.join(workspace, "memory", "late_rows")):  # two writers never write one row two times
        found = [item for item in report(workspace, ids).unrecorded if ids is None or not set(ids).isdisjoint(item.block_ids)]
        rows = _evidence_rows(workspace) if found else []
        for item in found:
            tree = MerkleTree()
            tree.build([(entry.block_id, hashlib.sha256(entry.content.encode("utf-8")).hexdigest()) for entry in item.entries])
            gate, subject, where = get_gate(workspace), item.row.target_block_id, item.row.target_file
            scope = SimpleNamespace(actor=actor, evidence_id=item.row.evidence_id)
            texts = write_parts(gate, scope, subject, where, _texts(workspace, item, rows))
            gate.admit(
                action=DELETE_VERB,
                block_id=subject,
                content=item.entries[0].content if len(item.entries) == 1 else tree.root_hash,
                actor=actor,
                target_file=where,
                metadata={**_late_metadata(item, tree.root_hash), **texts},
            )
    return found


def settle(workspace: str, rows: Iterable[Any], ids: Collection[str], actor: str) -> None:
    """After a delete that found nothing: the rows that an earlier delete of *ids* did not write. *rows* is the evidence.

    The delete itself is done, so an error here goes to the log. ``mind-mem-verify`` names what is still missing.
    """
    from .erase_log import logged_text
    from .storage import get_block_store

    try:
        found = find(workspace, lambda: get_block_store(workspace), rows, ids)
        if any(not set(ids).isdisjoint(item.block_ids) for item in found.unrecorded):
            write_missing(workspace, ids=ids, actor=actor)
    except Exception as exc:
        _log.warning("removal_rows_not_written", error=logged_text(exc, workspace))


# --------------------------------------------------------------------------- The operator's view


def _notes(found: RemovalReport) -> list[str]:
    """What is said of the entries that prove nothing of this workspace."""
    lines = []
    if found.not_known:
        lines.append(f"{len(found.not_known)} deleted block(s) with no removal row, of which it is not known which delete took them")
    if found.others:
        lines.append(f"{found.others} deleted block(s) that 5.0.7 or older, or another node, wrote into the journal were not compared")
    return lines


def listing(found: RemovalReport, error: str = "", limit: int = 20) -> list[str]:
    """The lines that ``mm anchor`` prints for *found*; none when there is nothing to say."""
    if error:
        return [f"\nthe deletion journal can not be read ({error}), so deletes with no removal row are not known"]
    lines = []
    if found.unrecorded:
        lines.append(f"\n{len(found.unrecorded)} delete(s) with no removal row ({COMMAND} writes them from the deletion journal):")
        for item in found.unrecorded[:limit]:
            more = f" and {len(item.entries) - 5} more" if len(item.entries) > 5 else ""
            lines.append(f"  {item.entries[0].at.isoformat()}  {', '.join(item.block_ids[:5])}{more}")
        lines += [f"  … and {len(found.unrecorded) - limit} more"] if len(found.unrecorded) > limit else []
    lines += [f"\n{note}" for note in _notes(found)]
    lines += [f"  not known  {entry.at.isoformat()}  {entry.block_id}" for entry in found.not_known[:limit]]
    return lines


def remove_command(workspace: str, *, actor: str, as_json: bool) -> int:
    """``mm anchor --removals``: write the proven rows and nothing else. Exit 1 when the journal can not be read."""
    import json

    found, error = report_or_error(workspace)
    written = write_missing(workspace, actor=actor or "anchoring") if found.unrecorded else []
    if as_json:
        out: dict[str, Any] = {"removal_rows_written": len(written), "not_known": [entry.block_id for entry in found.not_known]}
        print(json.dumps({**out, **({"error": error} if error else {})}, indent=2))
    else:
        rest = RemovalReport((), found.not_known, found.others)
        print("\n".join([f"wrote the removal row of {len(written)} delete(s)", *listing(rest, error)]))
    return 1 if error else 0


def check(workspace: str, verdict: VerifyReport, *, strict: bool = False) -> None:
    """The ``removal_rows`` row of ``mind-mem-verify``: it names a delete by its evidence id, never by a block id."""
    from .verify_cli import EXIT_OK, EXIT_REMOVAL

    found, error = report_or_error(workspace)
    if error:
        why = f"the deletion journal can not be read ({error}), so deletes with no removal row are not known"
        verdict.record_absent("removal_rows", "deletion journal", why, strict=strict, details={"unrecorded": None})
        return
    ids = [item.row.evidence_id for item in found.unrecorded]
    notes = "".join(f"; {note}" for note in _notes(found))
    details = {"unrecorded": len(ids), "admission_ids": ids, "running": found.running}
    details |= {"not_known": len(found.not_known), "not_compared": found.others}
    if not ids:
        verdict.record("removal_rows", True, f"no delete is known to have removed a block without its removal row{notes}", details=details)
        return
    text = f"{len(ids)} delete(s) removed a block and have no removal row: {ids[:3]} — run `{COMMAND}` to write the rows{notes}"
    verdict.record("removal_rows", False, text, details=details)
    if verdict.exit_code == EXIT_OK:
        verdict.exit_code = EXIT_REMOVAL
