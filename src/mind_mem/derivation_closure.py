# Copyright 2026 STARGA, Inc.
"""An erase reaches every block derived from what it erases.

A governed delete removed the named block and nothing else, so any block written
from it kept serving the erased text. The gate's delete scope, the one seam all
four delete doors share, closes that gap here. ``docs/GOVERNED_WRITES.md`` holds the contract.

**Relation.** A derived block names its sources in :data:`DERIVED_FROM_FIELD`, written by
the producer inside the governed write of that block. The closure is the reverse of that
field over every served corpus (:mod:`mind_mem.derivation_corpora`), united with typed
``derived_from`` lineage edges. The walk is iterative, keeps a visited set and has no depth
cap: a truncated walk is a leak. One configured ceiling bounds the closure size.

**Class.** Gate-owned code gives each door a class, keyed on the code object of the door that entered the delete scope
(:func:`entering_door`): :data:`ERASE` (the default) propagates, :data:`RETIRE` (only :data:`RETIRE_DOORS`) does not. No caller sets it.

**State.** The tombstone is the derived block's own ``Status`` (:data:`TOMBSTONE_STATUS`), written through the store of the
corpus that holds it. The admission predicate checks :func:`is_tombstoned` before the per-call allow-list and the release set.

**Order.** The authorisation row, then the tombstones, then the source delete, then the late pass
(:func:`late_derivations`) for a producer that raced the scope. A written tombstone is not rolled back: a
crash or a refusal withholds too much, never too little, and the door says what it reached (:mod:`mind_mem.erase_door`).
"""

from __future__ import annotations

import functools
import inspect
import json
import os
import re
import sqlite3
import sys
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from types import CodeType
from typing import Any, Final

from .admission import GovernanceBypassError
from .observability import get_logger
from .sqlite_uri import read_only_uri

_log = get_logger("derivation_closure")

#: Block field in which a derived block names every source it was made from.
DERIVED_FROM_FIELD: Final = "DerivedFrom"
#: Typed lineage edge kind (``src`` derived from ``dst``) that also reaches a derived block.
EDGE_KIND: Final = "derived_from"
#: The status an erase writes on each derived block. Outside the recognised
#: statuses, and refused by the admission predicate ahead of allow and release.
TOMBSTONE_STATUS: Final = "tombstoned"

ERASE: Final = "erase"
RETIRE: Final = "retire"
#: Gate-owned allow-list of the doors whose deletes retire (do not propagate), as ``module:function``.
RETIRE_DOORS: Final[frozenset[str]] = frozenset({"mind_mem.compaction:compact_signals"})
#: Modules whose frames sit between a door and the plan: the gate, this module, the context-manager machinery.
_SCOPE_MODULES: Final = frozenset({"contextlib", "mind_mem.governance_gate", __name__})
#: Closure keys only an erase plan writes; dropped from caller metadata (the class key is overwritten).
_PLAN_KEYS: Final = frozenset({"closure_ids", "closure_relations", "closure_namespaces", "closure_absent"})

#: ``mind-mem.json`` section and key of the closure ceiling.
CONFIG_SECTION: Final = "derivation_closure"
CEILING_KEY: Final = "max_closure"
DEFAULT_CEILING: Final = 1000

#: Text between two ids of a DerivedFrom value. A stored block id never holds one of these characters.
_SOURCE_SEPARATORS: Final = re.compile(r"[\s,\[\]\"']+")
#: How the parser keeps an earlier value of a repeated ``DerivedFrom:`` key in ``_unparsed``.
_REPEATED_PREFIX: Final = f"{DERIVED_FROM_FIELD}:"

RELATION_FIELD: Final = f"field:{DERIVED_FROM_FIELD}"
RELATION_EDGE: Final = f"edge:{EDGE_KIND}"

_DERIVING: ContextVar[tuple[str, ...]] = ContextVar("mind_mem_deriving_from", default=())


class ClosureRefused(GovernanceBypassError):
    """The erase was refused: its closure is over the ceiling, cannot be read or cannot be tombstoned.

    The text holds the text of *cause* and goes to the local log. A reply shows :attr:`reason` (what refused) or
    :attr:`public` (the same, and *then*): they name *cause* by its class, because its text can hold a path or a value.
    """

    def __init__(self, what: str, then: str = "", cause: BaseException | None = None) -> None:
        super().__init__(f"{what}{then}" if cause is None else f"{what} ({cause}){then}")
        self.reason = what if cause is None else f"{what} ({type(cause).__name__}, see the server log)"
        self.public = f"{self.reason}{then}"


@dataclass(frozen=True)
class ErasePlan:
    """What one delete scope will tombstone, frozen before its authorisation row.

    *reached* holds only ids a corpus holds (each one a tombstone the scope writes, or one already
    written), *copies* where each is held, and *absent* the ids the walk reached that no corpus holds.
    *attempted* and *written* are the ledgers of the tombstone writes, shared by the plan and its *late* pass.
    *elsewhere* names the namespaces that hold a live block under a source's id. *gone*: the root holds no source.
    """

    sources: frozenset[str]
    delete_class: str
    reached: Mapping[str, str] = field(default_factory=dict)
    absent: Mapping[str, str] = field(default_factory=dict)
    copies: Mapping[str, tuple[Any, ...]] = field(default_factory=dict, compare=False, repr=False)
    attempted: list[str] = field(default_factory=list, compare=False, repr=False)
    written: list[str] = field(default_factory=list, compare=False, repr=False)
    elsewhere: dict[str, list[str]] = field(default_factory=dict, compare=False, repr=False)
    late: bool = field(default=False, compare=False, repr=False)
    gone: bool = field(default=False, compare=False, repr=False)
    store: Any = field(default=None, compare=False, repr=False)  # the store of the door, for the later reads

    def stamp(self, metadata: Mapping[str, object] | None) -> dict[str, object]:
        """The door's metadata plus the class, the frozen closure ids and the relation that reached each."""
        stamped: dict[str, object] = {key: value for key, value in (metadata or {}).items() if key not in _PLAN_KEYS}
        stamped["delete_class"] = self.delete_class
        if self.delete_class == ERASE:
            stamped.update(closure_ids=sorted(self.reached), closure_relations=dict(sorted(self.reached.items())))
            stamped.update(closure_namespaces=self.namespaces(), closure_absent=sorted(self.absent))
        return stamped

    def namespaces(self) -> dict[str, list[str]]:
        """``id -> the namespaces that hold it`` (``""`` is the workspace root)."""
        return {bid: sorted({copy.corpus.namespace for copy in self.copies.get(bid, ())}) for bid in sorted(self.reached)}


def is_tombstoned(status: object) -> bool:
    """True when a whole line of a text, an item of a list, tuple or set, or a dict key or value is the tombstone (spelling ignored)."""
    if isinstance(status, str):  # one compare for the common one-line text; lines are split only when the word occurs
        text = status.strip().lower()
        return text == TOMBSTONE_STATUS or (TOMBSTONE_STATUS in text and any(row.strip() == TOMBSTONE_STATUS for row in text.splitlines()))
    if isinstance(status, dict):
        return any(map(is_tombstoned, (*status, *status.values())))
    return isinstance(status, (list, tuple, set, frozenset)) and any(map(is_tombstoned, status))


@functools.lru_cache(maxsize=1)
def _retire_codes() -> frozenset[CodeType]:
    """The code objects of :data:`RETIRE_DOORS`, each imported by its name in code (no lookup by a computed name)."""
    from .compaction import compact_signals  # deferred: compaction reaches the gate, which imports this module

    return frozenset({inspect.unwrap(compact_signals).__code__})


def door_class(code: CodeType | None) -> str:
    """The class gate-owned code gives the door whose code is *code*: :data:`RETIRE` for the allow-list, else :data:`ERASE`."""
    return RETIRE if code is not None and code in _retire_codes() else ERASE


def entering_door() -> CodeType | None:
    """The code of the frame that entered the delete scope: the first caller outside :data:`_SCOPE_MODULES`."""
    frame = sys._getframe(1)
    while frame is not None and frame.f_globals.get("__name__") in _SCOPE_MODULES:
        frame = frame.f_back  # type: ignore[assignment]
    return None if frame is None else frame.f_code


def source_ids_of(block: Mapping[str, Any]) -> tuple[str, ...]:
    """The source ids a block names in :data:`DERIVED_FROM_FIELD`, in every form the Markdown parser gives.

    A scalar, a comma list, a ``- <id>`` list, an inline ``[a, b]`` list, ids split by spaces,
    tabs or continuation lines, and the earlier values of a repeated key (kept in ``_unparsed``).
    """
    raw = block.get(DERIVED_FROM_FIELD)
    items = [*raw] if isinstance(raw, (list, tuple)) else [raw]
    for line in block.get("_unparsed") or ():
        if isinstance(line, str) and line.startswith(_REPEATED_PREFIX):
            items.append(line[len(_REPEATED_PREFIX) :])
    parts = (part for item in items for part in _SOURCE_SEPARATORS.split(str(item or "")))
    return tuple(dict.fromkeys(part for part in parts if part))


def as_sources(source_ids: Iterable[object]) -> tuple[str, ...]:
    """*source_ids* as texts, first-seen order, no repeats. A source given as one text is one source, not its characters."""
    return tuple(dict.fromkeys(str(item) for item in ((source_ids,) if isinstance(source_ids, str) else source_ids)))


@contextmanager
def deriving_from(source_ids: Iterable[str]) -> Iterator[tuple[str, ...]]:
    """Inside this scope a governed signal write names *source_ids* in its ``DerivedFrom`` field."""
    sources = as_sources(source_ids)
    token = _DERIVING.set(sources)
    try:
        yield sources
    finally:
        _DERIVING.reset(token)


def current_derivation() -> tuple[str, ...]:
    """The source ids of the derivation open in this context, or ``()``."""
    return _DERIVING.get()


def closure_ceiling(workspace: str) -> int:
    """The configured closure ceiling. A missing or malformed setting is the default, never unlimited."""
    try:
        with open(os.path.join(workspace, "mind-mem.json"), encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return DEFAULT_CEILING
    section = config.get(CONFIG_SECTION) if isinstance(config, dict) else None
    value = section.get(CEILING_KEY) if isinstance(section, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else DEFAULT_CEILING


def _field_index(blocks: Iterable[Mapping[str, Any]]) -> dict[str, set[str]]:
    """``source id -> ids of the blocks that name it in DerivedFrom``."""
    index: dict[str, set[str]] = {}
    for block in blocks:
        derived = str(block.get("_id") or "")
        for source in source_ids_of(block) if derived else ():
            index.setdefault(source, set()).add(derived)
    return index


def _edge_index(workspace: str) -> dict[str, set[str]]:
    """``source id -> ids with a derived_from edge to it``: row ``kind``, the kinds ``lineage_kinds`` kept, ``derives``."""
    from .lineage_kinds import kind_pairs
    from .retrieval_graph import _db_path

    path = _db_path(workspace)
    if not os.path.isfile(path):
        return {}
    index: dict[str, set[str]] = {}
    try:
        conn = sqlite3.connect(read_only_uri(path), uri=True, timeout=5)
        try:
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            columns = {row[1] for row in conn.execute("PRAGMA table_info(co_retrieval)")} if "co_retrieval" in tables else set()
            if "kind" not in columns:
                return {}
            pairs = kind_pairs(conn, EDGE_KIND)  # a derived_from call on a pair that held another kind first is kept there
            if "derives" in columns:
                pairs = [*pairs, *conn.execute("SELECT mem1_id, mem2_id FROM co_retrieval WHERE derives = 1")]
            for derived, source in pairs:
                index.setdefault(str(source), set()).add(str(derived))
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise ClosureRefused("refusing the erase: the lineage edges cannot be read", ", so its closure is unknown", exc) from exc
    return index


def derivation_closure(workspace: str, sources: Iterable[str], blocks: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Every block derived, at any depth, from *sources*: ``id -> the relation that first reached it``.

    The source ids themselves are not in the result. Iterative, with a visited
    set, and no depth cap.
    """
    by_field, by_edge = _field_index(blocks), _edge_index(workspace)
    roots = frozenset(str(item) for item in sources)
    reached: dict[str, str] = {}
    queue = deque(sorted(roots))
    visited = set(roots)
    while queue:
        current = queue.popleft()
        for relation, index in ((RELATION_FIELD, by_field), (RELATION_EDGE, by_edge)):
            for derived in sorted(index.get(current, ())):
                if derived not in visited:
                    visited.add(derived)
                    reached[derived] = relation
                    queue.append(derived)
    return reached


def plan_delete(workspace: str, covers: Iterable[str], store: Any = None) -> ErasePlan:
    """The plan of a delete scope over *covers*, classed by the door that entered it. Raises :class:`ClosureRefused` over the ceiling."""
    sources = frozenset(str(item) for item in covers)
    if door_class(entering_door()) == RETIRE:
        return ErasePlan(sources, RETIRE)
    plan = _resolve(workspace, sources, store=store)
    ceiling = closure_ceiling(workspace)
    if len(plan.reached) > ceiling:
        raise ClosureRefused(
            f"refusing the erase of {len(sources)} block(s): {len(plan.reached)} derived blocks exceed the "
            f"configured ceiling of {ceiling} ({CONFIG_SECTION}.{CEILING_KEY})",
            "; nothing was removed",
        )
    return plan


def _resolve(workspace: str, sources: frozenset[str], known: Mapping[str, str] | None = None, store: Any = None) -> ErasePlan:
    """The closure of *sources* over every served corpus, each id resolved to the copies that hold it.

    An id of *known* comes back only while a copy of it is not a tombstone (a copy made after the plan).
    Raises :class:`ClosureRefused` when a corpus cannot be read or a held copy cannot be tombstoned.
    """
    from .derivation_corpora import corpora, corpus_copies, in_root, other_copies, unwritable

    # shortcut: two full corpus reads per erase scope (plan, late pass) and one of the written corpora; upgrade when over budget.
    blocks, copies = corpus_copies(corpora(workspace, store))
    done = frozenset(known or ())
    closure = derivation_closure(workspace, sources, blocks)
    pending = {bid for bid, held in copies.items() if any(not is_tombstoned(copy.status) for copy in held)}
    reached = {bid: rel for bid, rel in closure.items() if bid not in done or bid in pending}
    held = {bid: rel for bid, rel in reached.items() if bid in copies}
    for block_id in sorted(held):
        if (reason := unwritable(block_id, copies[block_id])) is not None:
            then = "; nothing was removed" if known is None else ""  # the late pass runs after the source went
            raise ClosureRefused(f"refusing the erase of {len(sources)} block(s): {reason}", then)
    absent = {bid: rel for bid, rel in reached.items() if bid not in copies}
    held_copies, elsewhere = {bid: tuple(copies[bid]) for bid in held}, other_copies(copies, sources)
    return ErasePlan(sources, ERASE, held, absent, held_copies, elsewhere=elsewhere, gone=not in_root(copies, sources), store=store)


def late_derivations(workspace: str, plan: ErasePlan) -> ErasePlan:
    """The blocks derived from *plan*'s sources after it was frozen (a producer raced the delete scope).

    Read when the door body is done, so a derived block written between the plan and the source removal is still
    tombstoned, and so is a new copy of a planned id in any corpus. No ceiling: withholding too much is the safe failure.
    """
    if plan.delete_class != ERASE:
        return plan
    late = replace(_resolve(workspace, plan.sources, plan.reached, plan.store), attempted=plan.attempted, written=plan.written, late=True)
    plan.elsewhere.clear()  # the reply of the door names the namespace copies of this last read
    plan.elsewhere.update(late.elsewhere)
    return late


def tombstone_closure(gate: Any, plan: ErasePlan, actor: str, target_file: str) -> tuple[str, ...]:
    """Write :data:`TOMBSTONE_STATUS` on every copy of every block of *plan*, through the store of the corpus that holds it.

    One RESTAMP batch scope. Returns the ids written. A copy that can no longer be read or written raises
    :class:`ClosureRefused`, so the source delete that follows never runs: a skipped tombstone is a leak.
    """
    if plan.delete_class != ERASE or not plan.reached:
        return ()
    from .block_cas import read_for_write, write_unchanged
    from .block_create import BlockStoreError
    from .derivation_corpora import still_live
    from .enums import IngestTier

    ids = sorted(plan.reached)
    written: list[str] = []
    then = "" if plan.late or plan.gone else "; the source was not removed"
    with gate.admit_batch(
        action="WRITE",
        batch_id=f"tombstone:{','.join(sorted(plan.sources))[:200]}",
        block_ids=ids,
        content="\n".join(ids),
        tier=IngestTier.RESTAMP,
        actor=actor,
        target_file=target_file,
        metadata={
            "door": "derivation_closure.tombstone",
            "sources": sorted(plan.sources),
            "closure_relations": dict(plan.reached),
            "closure_namespaces": plan.namespaces(),
        },
    ):
        for block_id in ids:
            copies = plan.copies.get(block_id) or ()
            for copy in copies:
                where = f"derived block {block_id} in {copy.corpus.label}"
                try:
                    block, seen = read_for_write(copy.corpus.store, block_id)
                    if block is None:
                        raise ClosureRefused(f"refusing the erase: {where} can no longer be read", then)
                    if not is_tombstoned(block.get("Status")):
                        plan.attempted.append(block_id)
                        write_unchanged(copy.corpus.store, {**block, "Status": TOMBSTONE_STATUS}, seen)
                        written.append(block_id)
                        plan.written.append(block_id)
                except (OSError, ValueError, BlockStoreError) as exc:
                    raise ClosureRefused(f"refusing the erase: {where} cannot be tombstoned", then, exc) from exc
            if not copies:
                raise ClosureRefused(f"refusing the erase: derived block {block_id} has no stored copy to tombstone")
        if live := still_live({block_id: plan.copies.get(block_id) or () for block_id in ids}):
            raise ClosureRefused(f"refusing the erase: derived block(s) {', '.join(live)} keep a live copy after the tombstone write")
    _log.info("derived_blocks_tombstoned", sources=len(plan.sources), tombstoned=len(written))
    return tuple(dict.fromkeys(written))


__all__ = [
    "CEILING_KEY",
    "CONFIG_SECTION",
    "DEFAULT_CEILING",
    "DERIVED_FROM_FIELD",
    "ERASE",
    "RETIRE",
    "RETIRE_DOORS",
    "TOMBSTONE_STATUS",
    "ClosureRefused",
    "ErasePlan",
    "as_sources",
    "closure_ceiling",
    "current_derivation",
    "derivation_closure",
    "deriving_from",
    "door_class",
    "entering_door",
    "is_tombstoned",
    "late_derivations",
    "plan_delete",
    "source_ids_of",
    "tombstone_closure",
]
