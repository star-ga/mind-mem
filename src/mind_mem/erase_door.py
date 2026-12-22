# Copyright 2026 STARGA, Inc.
"""What a delete door does around the gate's delete scope, and how it says what an erase did.

**Expectation first.** :class:`EraseRequest` carries the digest the caller expects (``If-Match``, or the door's
own read) into the gate, which compares it before the authorisation row and before the first tombstone. A
mismatch changes nothing. The compare under the removal's own lock stays (:mod:`mind_mem.block_cas`).

**A partial erase is told, not undone.** Tombstones are written before the source goes, and a written tombstone
is not rolled back: a withheld derived block is the safe side. So a door that stops part of the way raises
:class:`EraseIncomplete`, and its :class:`EraseState` names what a new read of every corpus finds. The same call
again finishes the erase. "Nothing was removed" is said only when no block was written.

**A delete removes the block of the root corpus only.** A namespace can hold another block under the same id. A
reply names such namespaces in ``other_copies``, and says ``verified: false`` when it could not read them. An id
that only a namespace holds is not found (:class:`AbsentBlockError`), and that call writes nothing.

**Replies.** :func:`failure_reply` gives every door the same words. A reply holds block ids, namespace names, file
names relative to the workspace and error class names. The text of an error goes to the local log only, through
:func:`logged_cause` and :func:`logged_trace`: secrets replaced, paths relative to the workspace.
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
from .path_redact import redacted_cause

if TYPE_CHECKING:
    from .admission import AdmissionReceipt

_log = get_logger("erase_door")

#: The key that holds the state of a partial erase, on every door.
INCOMPLETE_KEY: Final = "erase_incomplete"
#: The refusal of a record that no longer has the expected digest, on every door.
STALE_ERROR: Final = "block changed after it was read; nothing was removed, read it again"
REFUSED_ERROR: Final = "delete refused by governance"
#: An unexpected error that stopped a delete before its first write.
INTERNAL_ERROR: Final = "internal block store error"
_DROPPED: Final = "the store reported a delete, and the block is still in the store: nothing was removed"
_REPAIR: Final = "(repair the cause that detail names first, if it stays)"
_AGAIN: Final = f"erase incomplete: the same call again finishes the erase {_REPAIR}"
#: A clear finds no removed id again, so a derived block it left live needs a delete of the source it came from.
_AGAIN_BATCH: Final = (
    "erase incomplete: the same call again removes the ids of sources_left, "
    f"and a delete of each id of removed withholds the blocks of still_live {_REPAIR}"
)
#: The steps when a source is gone and a namespace holds its id: no delete of that id starts an erase again.
_STEP_AGAIN: Final = "the same call again"
_STEP_REMOVED: Final = "a delete of each id of removed"
_STEP_LIVE: Final = "a delete of each id of still_live"
_STEP_FILE: Final = "a removal by hand of each block of still_live that other_copies names (no delete door reaches a namespace file)"
_STEP_UNSEEN: Final = "a delete of each other live block that names a removed source in DerivedFrom (verified is false)"
_UNRECORDED: Final = "the blocks are erased, but a step after the erase failed; the server log names it"


@dataclass(frozen=True)
class EraseState:
    """What an erase that stopped has done: ids only, each list sorted.

    *source_removed* is true when no source is left in the store. *verified* is false when a corpus could not be
    read again: the lists then hold what the writes reported, and a derived block not named here can be live.
    *landed* is false when the new read shows that no tombstone and no removal of this call is in the store.
    *elsewhere* names the namespaces that hold a live block of a source or of *still_live*. *by_id* is true when a
    block of *still_live* needs a delete of its own: no delete of a source reaches it any more.
    """

    source_removed: bool
    tombstoned: tuple[str, ...]
    still_live: tuple[str, ...]
    verified: bool
    sources_left: tuple[str, ...] = ()
    landed: bool = True
    elsewhere: Mapping[str, list[str]] = field(default_factory=dict)
    by_id: bool = False

    def fields(self) -> dict[str, Any]:
        """The fixed fields of :data:`INCOMPLETE_KEY`."""
        return {
            "source_removed": self.source_removed,
            "tombstoned": list(self.tombstoned),
            "still_live": list(self.still_live),
            "verified": self.verified,
        }

    def advice(self, removed: tuple[str, ...]) -> str:
        """The words that say how to finish the erase; *removed* holds the ids that a batch removed."""
        if self.verified and self.source_removed and not self.still_live:
            return _UNRECORDED
        if not self.by_id:
            return _AGAIN_BATCH if self.still_live and removed else _AGAIN
        steps = [(_STEP_AGAIN, not self.source_removed), (_STEP_REMOVED, removed), (_STEP_LIVE, True)]
        steps += [(_STEP_FILE, any(bid in self.elsewhere for bid in self.still_live)), (_STEP_UNSEEN, not self.verified)]
        return f"erase incomplete: {', then '.join(step for step, needed in steps if needed)} finishes the erase {_REPAIR}"


class AbsentBlockError(LookupError):
    """The workspace store does not hold the block, and this call wrote nothing."""


class EraseIncomplete(RuntimeError):
    """The erase stopped after its first write. :attr:`state` says what it did; the cause is chained."""

    def __init__(self, state: EraseState, detail: str) -> None:
        super().__init__(f"the erase stopped after its first write: {detail}")
        self.state = state
        self.detail = detail

    def reply(self, removed: tuple[str, ...] = ()) -> dict[str, Any]:
        """The reply body of a partial erase, the same on every door."""
        body = {"error": self.state.advice(removed), "detail": self.detail, INCOMPLETE_KEY: self.state.fields()}
        return {**body, **_named(self.state.elsewhere)}


def _named(elsewhere: Mapping[str, list[str]]) -> dict[str, Any]:
    """The reply field of the namespaces that hold a live block under an id of the call, left out when there is none."""
    return {"other_copies": dict(elsewhere)} if elsewhere else {}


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


def _chain(exc: BaseException) -> list[BaseException]:
    """*exc*, then each error it was raised from or that was being handled, as Python's own traceback follows them."""
    chain = [exc]
    while (before := chain[-1].__cause__ or (None if chain[-1].__suppress_context__ else chain[-1].__context__)) is not None:
        if any(before is seen for seen in chain):
            break
        chain.append(before)
    return chain


def logged_cause(exc: BaseException, workspace: str) -> dict[str, str]:
    """The log fields of *exc*: its own text and, as ``cause``, the texts of the errors behind it."""
    first, *rest = (redacted_cause(one, workspace) for one in _chain(exc))
    return {"error": first, "cause": " <- ".join(rest)}


def logged_trace(exc: BaseException, workspace: str) -> BaseException:
    """*exc* and its chain for ``exc_info``: the same frames, with the redacted text in place of each error's own."""
    twin: BaseException | None = None
    for one in reversed(_chain(exc)):
        shown = RuntimeError(redacted_cause(one, workspace)).with_traceback(one.__traceback__)
        shown.__cause__, twin = twin, shown
    return twin or exc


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
        """Keep *plan*, and refuse a record that changed since the caller read it, before any row or tombstone.

        A record that is not there cannot be lost: the call goes on, so the same ``If-Match`` finishes a partial erase.
        When a namespace holds that id, its block can be the source of the derived blocks, so the call is refused.
        """
        from .block_cas import StaleBlockError, read_for_write

        self.plan = plan
        for block_id, seen in self.expected.items():
            if seen is not None:  # None: a store with no read (a test double)
                block, now = read_for_write(self.store, block_id)
                if block is not None and now != seen:
                    raise StaleBlockError(block_id)
                if block is None and block_id in plan.elsewhere:
                    raise AbsentBlockError(block_id)

    def others(self) -> dict[str, Any]:
        """The reply fields that name the namespace copies, or say that the corpora were not read."""
        return {"verified": False} if self.plan is None else _named(self.plan.elsewhere)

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

    def unfinished(self, workspace: str) -> EraseState | None:
        """The state of an erase that an earlier call left part of the way, by a new read; ``None`` when there is none."""
        plan = self.plan or ErasePlan(frozenset(self.expected), ERASE, store=self.store)
        state = _read_state(workspace, plan, frozenset())
        gone = len(state.sources_left) < len(plan.sources)
        return state if state.verified and ((gone and state.still_live) or (state.sources_left and state.tombstoned)) else None


def _read_state(workspace: str, plan: ErasePlan, gone: frozenset[str]) -> EraseState:
    """The state of *plan* by a new read of every served corpus, else by the ledgers of the writes."""
    from .derivation_corpora import corpora, corpus_copies, in_root, other_copies

    try:
        blocks, copies = corpus_copies(corpora(workspace, plan.store))
        reached = {*derivation_closure(workspace, plan.sources, blocks), *plan.reached}
        left, held = in_root(copies, plan.sources), other_copies(copies, plan.sources)
        again = derivation_closure(workspace, (bid for bid in plan.sources if bid in left or bid not in held), blocks)
    except Exception as exc:  # the reader that stopped the erase can still be broken
        _log.error("erase_state_unread", **logged_cause(exc, workspace))
        return _ledger_state(plan, gone)
    dead = {bid: all(is_tombstoned(copy.status) for copy in copies[bid]) for bid in sorted(reached) if bid in copies}
    live = tuple(bid for bid in dead if not dead[bid])
    landed = bool(plan.written or gone) or _dead_copies(plan.attempted, copies) > _dead_copies(plan.attempted, plan.copies)
    elsewhere, by_id = other_copies(copies, {*plan.sources, *live}), any(bid not in again for bid in live)
    return EraseState(not left, tuple(bid for bid in dead if dead[bid]), live, True, left, landed, elsewhere, by_id)


def _ledger_state(plan: ErasePlan, gone: frozenset[str]) -> EraseState:
    """What the writes and the removals of this call reported, and what the plan had read before them."""
    from .derivation_corpora import other_copies

    done = {*plan.written, *(bid for bid, held in plan.copies.items() if held and all(is_tombstoned(copy.status) for copy in held))}
    left = tuple(sorted(plan.sources - gone))
    live = tuple(sorted(set(plan.reached) - done))
    elsewhere, by_id = {**plan.elsewhere, **other_copies(plan.copies, live)}, any(bid not in left for bid in plan.elsewhere)
    return EraseState(not left, tuple(sorted(done)), live, False, left, elsewhere=elsewhere, by_id=by_id)


def _dead_copies(ids: Iterable[str], copies: Mapping[str, Iterable[Any]]) -> int:
    """How many copies of *ids* are tombstones: a write that raised after it landed is in no ledger."""
    return sum(is_tombstoned(copy.status) for bid in set(ids) for copy in copies.get(bid, ()))


def removals_of(receipt: AdmissionReceipt | None) -> tuple[str, ...]:
    """The ids the store removed under *receipt*; none when the scope never opened."""
    return () if receipt is None else receipt.removals.block_ids


@dataclass(frozen=True)
class Erased:
    """A delete scope that closed with no error: whether the source went, the derived blocks it withheld, and *others*."""

    receipt: AdmissionReceipt
    removed: bool
    tombstoned: tuple[str, ...]
    others: Mapping[str, Any] = field(default_factory=dict)

    def finished(self) -> dict[str, Any]:
        """The extra reply fields: *others*, and what was done when the source was gone before this call."""
        done = {} if self.removed else {"source_removed": True, "tombstoned": list(self.tombstoned), "still_live": []}
        return {**done, **self.others}


def erase_block(workspace: str, request: EraseRequest, **scope: Any) -> Erased:
    """Erase the one id of *request* in one governed delete scope (*scope* goes to ``admit_delete``), compare-and-set.

    An id with no expected digest gets the digest of this door's own read.

    Raises:
        StaleBlockError: the record does not hold the expected digest. Nothing was written.
        AbsentBlockError: the store does not hold the block, and a namespace does or a file was missing. Nothing was written.
        EraseIncomplete: the erase stopped after its first write; its cause is chained.
        Exception: any other error of the gate or the store. Nothing was written.
    """
    from .block_cas import StaleBlockError, delete_unchanged, door_read
    from .governance_gate import get_gate

    ((block_id, seen),) = request.expected.items()
    receipt: AdmissionReceipt | None = None
    try:
        request.expected = {block_id: seen or door_read(request.store, block_id)}
        with get_gate(workspace).admit_delete(block_id, request=request, **scope) as receipt:
            outcome = delete_unchanged(request.store, request.expected)
            if outcome.refused:  # changed between the gate's compare and the removal's own
                raise StaleBlockError(block_id)
    except Exception as exc:
        if (state := request.state(workspace, removals_of(receipt))) is not None:
            raise EraseIncomplete(state, public_reason(exc, workspace)) from exc
        if isinstance(exc, (FileNotFoundError, KeyError)) and _is_absent(workspace, request.store, block_id):
            raise AbsentBlockError(block_id) from exc
        raise
    return Erased(receipt, bool(outcome.removed), request.tombstoned(), request.others())


def _is_absent(workspace: str, store: Any, block_id: str) -> bool:
    """True when a new read shows that *store* does not hold *block_id*: a missing file alone does not say so."""
    from .block_cas import read_for_write

    try:
        return read_for_write(store, block_id)[0] is None
    except Exception as exc:  # the store cannot answer, so no reply may say that the block is absent
        _log.error("erase_absence_unread", **logged_cause(exc, workspace))
        return False


def failure_reply(exc: BaseException, workspace: str, request: EraseRequest | None = None) -> tuple[int, dict[str, Any]]:
    """The HTTP status and the reply body of a delete that raised *exc*. The body holds no text of *exc*."""
    if isinstance(exc, EraseIncomplete):
        return 409, exc.reply()
    status, body = _plain_reply(exc, workspace)
    if (state := _left_unfinished(status, request, workspace)) is not None:
        return 409, EraseIncomplete(state, public_reason(exc, workspace)).reply()
    return status, {**body, **({"verified": False} if request is None else request.others())}


def _left_unfinished(status: int, request: EraseRequest | None, workspace: str) -> EraseState | None:
    """The state behind a plain 500: a cause that stays gives no new write, and the earlier erase is still not finished."""
    return request.unfinished(workspace) if status == 500 and request is not None else None


def _plain_reply(exc: BaseException, workspace: str) -> tuple[int, dict[str, Any]]:
    """The reply that *exc* gives when this call wrote nothing."""
    from .block_cas import StaleBlockError
    from .block_create import WriteVerificationError
    from .block_store import CorpusEncodingError
    from .storage.refusal import StoreRefused, refusal_body

    if isinstance(exc, StoreRefused):  # a sealed file that does not open: the code and the cause
        return 500, refusal_body(exc)
    if isinstance(exc, AbsentBlockError):
        return 404, {"error": "block not found"}
    if isinstance(exc, StaleBlockError):
        return 409, {"error": STALE_ERROR}
    if isinstance(exc, CorpusEncodingError):
        body = {"error": "corpus file is not valid UTF-8", "code": "corpus_encoding", "detail": exc.reason}
        return 500, {**body, "file": _file_name(exc.path, workspace)}
    if isinstance(exc, GovernanceBypassError):  # refused before the first write: the block is still there
        return 403, {"error": REFUSED_ERROR, "detail": exc.public if isinstance(exc, ClosureRefused) else public_reason(exc, workspace)}
    return 500, {"error": _DROPPED if isinstance(exc, WriteVerificationError) else INTERNAL_ERROR}


def batch_failure(exc: Exception, request: EraseRequest, receipt: AdmissionReceipt | None, workspace: str) -> tuple[int, dict[str, Any]]:
    """The status and body of a batch erase that raised *exc*. Every such reply names the ids it *removed*."""
    removed = removals_of(receipt)
    status, body = _plain_reply(exc, workspace)
    if (state := request.state(workspace, removed) or _left_unfinished(status, request, workspace)) is not None:
        return 409, _batch_reply(state, public_reason(exc, workspace), removed)
    return status, {**body, **request.others(), "removed": []}


def batch_kept(request: EraseRequest, receipt: AdmissionReceipt, workspace: str) -> dict[str, Any] | None:
    """The body of a batch erase that kept a source while a derived block is withheld or still live; ``None`` for no such block."""
    removed = removals_of(receipt)
    state = request.state(workspace, removed) if request.tombstoned() else request.unfinished(workspace)
    return None if state is None else _batch_reply(state, "a source was kept, see the lists of this reply", removed)


def _batch_reply(state: EraseState, detail: str, removed: tuple[str, ...]) -> dict[str, Any]:
    """The body of a partial batch: the ids it *removed*, and the *sources_left* that the same call removes."""
    return {**EraseIncomplete(state, detail).reply(removed), "removed": sorted(removed), "sources_left": list(state.sources_left)}


__all__ = [
    "INCOMPLETE_KEY",
    "INTERNAL_ERROR",
    "REFUSED_ERROR",
    "STALE_ERROR",
    "AbsentBlockError",
    "EraseIncomplete",
    "EraseRequest",
    "EraseState",
    "Erased",
    "batch_failure",
    "batch_kept",
    "erase_block",
    "error_class",
    "failure_reply",
    "logged_cause",
    "logged_trace",
    "public_reason",
    "removals_of",
]
