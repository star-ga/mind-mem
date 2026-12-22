# Copyright 2026 STARGA, Inc.
"""What a delete door does around the gate's delete scope, and how it says what an erase did.

**Expectation first.** :class:`EraseRequest` carries the digest the caller expects (``If-Match``, or the door's
own read) into the gate, which compares it before the authorisation row and before the first tombstone. A
mismatch changes nothing. The compare under the removal's own lock stays (:mod:`mind_mem.block_cas`).

**A partial erase is told, not undone.** Tombstones are written before the source goes, and a written tombstone
is not rolled back: a withheld derived block is the safe side. So a door that stops part of the way raises
:class:`EraseIncomplete`, and its :class:`EraseState` names what a new read of every corpus finds. The same call
again finishes the erase. "Nothing was removed" is said only when no block was written.

**Replies.** :func:`failure_reply` gives every door the same words. A reply holds block ids, namespace names, file
names relative to the workspace and error class names. The text of an error goes to the local log only.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from .admission import GovernanceBypassError
from .derivation_closure import ERASE, ClosureRefused, ErasePlan, derivation_closure, is_tombstoned
from .derivation_sources import workspace_path
from .observability import get_logger

if TYPE_CHECKING:
    from .admission import AdmissionReceipt

_log = get_logger("erase_door")

#: The key that holds the state of a partial erase, on every door.
INCOMPLETE_KEY: Final = "erase_incomplete"
#: The refusal of a record that no longer has the expected digest, on every door.
STALE_ERROR: Final = "block changed after it was read; nothing was removed, read it again"
REFUSED_ERROR: Final = "delete refused by governance"
_DROPPED: Final = "the store reported a delete, and the block is still in the store: nothing was removed"
_AGAIN: Final = "erase incomplete: the same call again finishes the erase (repair the cause that detail names first, if it stays)"
#: A clear finds no removed id again, so a derived block it left live needs a delete of the source it came from.
_AGAIN_BATCH: Final = (
    "erase incomplete: the same call again removes the ids of sources_left, "
    "and a delete of each id of removed withholds the blocks of still_live (repair the cause that detail names first, if it stays)"
)
_UNRECORDED: Final = "the blocks are erased, but a step after the erase failed; the server log names it"


@dataclass(frozen=True)
class EraseState:
    """What an erase that stopped has done: ids only, each list sorted.

    *source_removed* is true when no source is left in the store. *verified* is false when a corpus could not be
    read again: the lists then hold what the writes reported, and a derived block not named here can be live.
    *landed* is false when the new read shows that no tombstone and no removal of this call is in the store.
    """

    source_removed: bool
    tombstoned: tuple[str, ...]
    still_live: tuple[str, ...]
    verified: bool
    sources_left: tuple[str, ...] = ()
    landed: bool = True

    def fields(self) -> dict[str, Any]:
        """The fixed fields of :data:`INCOMPLETE_KEY`."""
        return {
            "source_removed": self.source_removed,
            "tombstoned": list(self.tombstoned),
            "still_live": list(self.still_live),
            "verified": self.verified,
        }


class EraseIncomplete(RuntimeError):
    """The erase stopped after its first write. :attr:`state` says what it did; the cause is chained."""

    def __init__(self, state: EraseState, detail: str) -> None:
        super().__init__(f"the erase stopped after its first write: {detail}")
        self.state = state
        self.detail = detail

    def reply(self) -> dict[str, Any]:
        """The reply body of a partial erase, the same on every door."""
        done = self.state.verified and self.state.source_removed and not self.state.still_live
        return {"error": _UNRECORDED if done else _AGAIN, "detail": self.detail, INCOMPLETE_KEY: self.state.fields()}


def public_reason(exc: BaseException, workspace: str) -> str:
    """Why *exc* stopped an erase, as a reply may say it: a refusal's own words, a file to repair, else the error's class."""
    from .block_store import CorpusEncodingError

    if isinstance(exc, ClosureRefused):
        return exc.reason.partition(": ")[2] or exc.reason
    if isinstance(exc, CorpusEncodingError):  # an operator with one legacy file must learn which file it is
        return f"{_file_name(exc.path, workspace)}: {exc.reason}"
    return error_class(exc)


def error_class(exc: BaseException) -> str:
    """*exc* as a reply may name it: its text can hold a server path, a DSN or a stored value, and stays in the log."""
    return f"{type(exc).__name__}, see the server log"


def _file_name(path: str, workspace: str) -> str:
    """*path* from the workspace root, or its base name when it lies outside: never the server's own folders."""
    return workspace_path(workspace, path) or os.path.basename(path)


@dataclass
class EraseRequest:
    """One delete call of a door: its store, the digest it expects per id, and the plan the gate froze for it."""

    store: Any
    expected: Mapping[str, str | None] = field(default_factory=dict)
    plan: ErasePlan | None = None

    def admit(self, plan: ErasePlan) -> None:
        """Refuse a record that changed since the caller read it, before any row or tombstone; then keep *plan*.

        A record that is not there cannot be lost: the call goes on, so the same ``If-Match`` finishes a partial erase.
        """
        from .block_cas import StaleBlockError, read_for_write

        for block_id, seen in self.expected.items():
            if seen is not None:  # None: a store with no read (a test double)
                block, now = read_for_write(self.store, block_id)
                if block is not None and now != seen:
                    raise StaleBlockError(block_id)
        self.plan = plan

    def tombstoned(self) -> tuple[str, ...]:
        """The derived blocks this call withheld."""
        return () if self.plan is None else tuple(sorted(set(self.plan.written)))

    def state(self, workspace: str, removed: Iterable[str]) -> EraseState | None:
        """What this call left behind when it did not finish; ``None`` when it wrote and removed nothing."""
        plan, gone = self.plan, frozenset(removed)
        if plan is None or plan.delete_class != ERASE or not (plan.attempted or gone):
            return None
        state = _read_state(workspace, plan, gone)
        return state if state.landed else None


def _read_state(workspace: str, plan: ErasePlan, gone: frozenset[str]) -> EraseState:
    """The state of *plan* by a new read of every served corpus, else by the ledgers of the writes."""
    from .derivation_corpora import corpora, corpus_copies

    try:
        blocks, copies = corpus_copies(corpora(workspace))
        reached = {*derivation_closure(workspace, plan.sources, blocks), *plan.reached}
    except Exception as exc:  # the reader that stopped the erase can still be broken
        _log.error("erase_state_unread", error=str(exc))
        return _ledger_state(plan, gone)
    dead = {bid: all(is_tombstoned(copy.status) for copy in copies[bid]) for bid in sorted(reached) if bid in copies}
    left = tuple(bid for bid in sorted(plan.sources) if any(not copy.corpus.namespace for copy in copies.get(bid, ())))
    landed = bool(plan.written or gone) or _dead_copies(plan.attempted, copies) > _dead_copies(plan.attempted, plan.copies)
    return EraseState(not left, tuple(bid for bid in dead if dead[bid]), tuple(bid for bid in dead if not dead[bid]), True, left, landed)


def _ledger_state(plan: ErasePlan, gone: frozenset[str]) -> EraseState:
    """What the writes and the removals of this call reported, and what the plan had read before them."""
    done = {*plan.written, *(bid for bid, held in plan.copies.items() if held and all(is_tombstoned(copy.status) for copy in held))}
    left = tuple(sorted(plan.sources - gone))
    return EraseState(not left, tuple(sorted(done)), tuple(sorted(set(plan.reached) - done)), False, left)


def _dead_copies(ids: Iterable[str], copies: Mapping[str, Iterable[Any]]) -> int:
    """How many copies of *ids* are tombstones: a write that raised after it landed is in no ledger."""
    return sum(is_tombstoned(copy.status) for bid in set(ids) for copy in copies.get(bid, ()))


def removals_of(receipt: AdmissionReceipt | None) -> tuple[str, ...]:
    """The ids the store removed under *receipt*; none when the scope never opened."""
    return () if receipt is None else receipt.removals.block_ids


@dataclass(frozen=True)
class Erased:
    """A delete scope that closed with no error: whether the source went, and the derived blocks it withheld."""

    receipt: AdmissionReceipt
    removed: bool
    tombstoned: tuple[str, ...]

    def finished(self) -> dict[str, Any]:
        """The extra reply fields when the source was gone before this call and only its derived blocks were left."""
        return {} if self.removed else {"source_removed": True, "tombstoned": list(self.tombstoned), "still_live": []}


def erase_block(workspace: str, store: Any, block_id: str, *, expected: str | None = None, **scope: Any) -> Erased:
    """Erase *block_id* in one governed delete scope (*scope* goes to ``admit_delete``), compare-and-set.

    Raises:
        StaleBlockError: the record does not hold the expected digest. Nothing was written.
        EraseIncomplete: the erase stopped after its first write; its cause is chained.
        Exception: any other error of the gate or the store. Nothing was written.
    """
    from .block_cas import StaleBlockError, delete_unchanged, door_read
    from .governance_gate import get_gate

    request = EraseRequest(store, {block_id: expected or door_read(store, block_id)})
    receipt: AdmissionReceipt | None = None
    try:
        with get_gate(workspace).admit_delete(block_id, request=request, **scope) as receipt:
            outcome = delete_unchanged(store, request.expected)
            if outcome.refused:  # changed between the gate's compare and the removal's own
                raise StaleBlockError(block_id)
    except Exception as exc:
        if (state := request.state(workspace, removals_of(receipt))) is not None:
            raise EraseIncomplete(state, public_reason(exc, workspace)) from exc
        raise
    return Erased(receipt, bool(outcome.removed), request.tombstoned())


def failure_reply(exc: BaseException, workspace: str) -> tuple[int, dict[str, Any]]:
    """The HTTP status and the reply body of a delete that raised *exc*. The body holds no text of *exc*."""
    from .block_cas import StaleBlockError
    from .block_create import WriteVerificationError
    from .block_store import CorpusEncodingError

    if isinstance(exc, EraseIncomplete):
        return 409, exc.reply()
    if isinstance(exc, StaleBlockError):
        return 409, {"error": STALE_ERROR}
    if isinstance(exc, CorpusEncodingError):
        body = {"error": "corpus file is not valid UTF-8", "code": "corpus_encoding", "detail": exc.reason}
        return 500, {**body, "file": _file_name(exc.path, workspace)}
    if isinstance(exc, GovernanceBypassError):  # refused before the first write: the block is still there
        return 403, {"error": REFUSED_ERROR, "detail": exc.public if isinstance(exc, ClosureRefused) else public_reason(exc, workspace)}
    return 500, {"error": _DROPPED if isinstance(exc, WriteVerificationError) else "internal block store error"}


def batch_failure(
    exc: BaseException | None, request: EraseRequest, receipt: AdmissionReceipt | None, workspace: str
) -> tuple[int, dict[str, Any]]:
    """The status and body of a batch erase that did not finish: it raised *exc*, or kept a source (``None``).

    Every batch reply names the ids it *removed*. A partial batch also names the *sources_left*.
    """
    removed = removals_of(receipt)
    state = request.state(workspace, removed)
    if state is None:
        status, body = failure_reply(exc or RuntimeError(), workspace)
        return status, {**body, "removed": []}
    detail = "a source was kept, see the lists of this reply" if exc is None else public_reason(exc, workspace)
    body = EraseIncomplete(state, detail).reply()
    if state.still_live and removed:
        body["error"] = _AGAIN_BATCH
    return 409, {**body, "removed": sorted(removed), "sources_left": list(state.sources_left)}


__all__ = [
    "INCOMPLETE_KEY",
    "REFUSED_ERROR",
    "STALE_ERROR",
    "EraseIncomplete",
    "EraseRequest",
    "EraseState",
    "Erased",
    "batch_failure",
    "erase_block",
    "error_class",
    "failure_reply",
    "public_reason",
    "removals_of",
]
