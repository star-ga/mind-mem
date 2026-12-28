"""What recall is allowed to serve — the servability allow-list.

Recall used to answer "may I serve this?" with a **deny-list**: drop the
hits whose status spells ``quarantined``, plus an id-set recomputed off
``memory/IMPORTED.md`` for the legs whose hits carry no status. Two holes
follow from that shape:

* it is **fail-open on unknown statuses** — a status nobody had told it
  about (a new ingest door minting ``Status: staged``) was served by
  default;
* the id-set rule named exactly one corpus file, so every *other*
  withheld corpus — the inbox drop folder, agent messages — fell through
  it, and the three legs that splice raw parsed blocks into the result
  list (graph expansion, KG fusion, entity prefetch) leaked through the
  capital-vs-lowercase ``Status`` mismatch as well.

This module inverts it. :func:`is_admissible_status` is an allow-list, so
a status nobody has named — one a future ingest door invents included —
is withheld by default.

**Which axis the allow-list is on.** ``SERVABLE = {ACTIVE}`` in
:mod:`mind_mem.enums` is the allow-list on what a governed write may
*mint*, and it stays exactly that. Serving is a different question, and
reading the mint allow-list as the serve allow-list does not survive
contact with a live corpus: ``superseded`` / ``deprecated`` / ``archived``
/ ``rejected`` blocks are served **and demoted** on purpose
(``validity_gate`` scores them down rather than hiding them, because the
history of a decision is the product), and a Task block spends its whole
life on ``todo`` / ``doing`` / ``done``. A verbatim ``{ACTIVE}`` serve
gate deletes task recall and decision history.

So the withholding rule is on the *admission* axis, where the security
property actually lives:

    withheld(block) := status in UNADMITTED     (never passed the gate)
                    or status not RECOGNISED    (nobody has named it)

:data:`UNADMITTED` is derived from
:data:`~mind_mem.enums.INITIAL_STATUS` — the one table that decides what
an ingest tier mints — so a new withheld tier withholds its blocks the
moment its row exists, with nothing here to update. The second clause is
the fail-closed half and is the whole point: it is what makes a status
nobody has named unservable by default.

**Purity.** The core is a pure function of the blocks or hits it is
handed. No clock, no filesystem, no configuration. The release set is
derived from the decision blocks *already in the list*, which is what
makes the admissibility decision free: the corpus a caller has parsed
already contains its own answer, so an import-free workspace pays no
``stat`` at all (it used to pay one per recall).

One function breaks that purity, deliberately and in its own section:
:func:`workspace_release_ids`. The indexed retrieval paths never load the
Markdown corpus — that is the whole point of having an index — so they
have no decision blocks in hand to read the release set off. It is
resolved lazily, only once a candidate has actually failed the status
allow-list, so the common all-servable case still touches no disk.

**Ordering.** The filter must run *before* fusion. RRF scores an item at
``sum_leg 1/(k + rank_leg(i))``; drop a withheld item after fusion and
every admitted item below it carries a worse rank than it should, so the
presence of withheld content stays observable through its neighbours'
ranks. Filtering the candidates of each leg closes that channel.
"""

from __future__ import annotations

import re
from typing import Any, Final, Iterable, Mapping, Sequence

from .derivation_closure import TOMBSTONE_STATUS, is_tombstoned
from .enums import INITIAL_STATUS, TaskStatus, is_servable, mints_quarantine
from .observability import get_logger, metrics
from .storage.corpus_files import Reader, start_reader

__all__ = [
    "DECISIONS_FILE",
    "RECOGNISED_STATUSES",
    "UNADMITTED",
    "UNREADABLE_STATUS",
    "RELEASE_FIELD",
    "admissible",
    "admit_corpus",
    "admit_expansion_corpus",
    "admit_workspace_blocks",
    "admit_leg",
    "count_unresolved",
    "is_admissible_status",
    "live_statuses",
    "release_ids",
    "unresolved_count",
    "with_live_statuses",
    "workspace_release_ids",
]

_log = get_logger("admissibility")

#: Block field on a release decision naming the ids it admits.
RELEASE_FIELD: Final = "Releases"

#: The only file a release decision can be written to. Written by the apply
#: engine alone, so an id can appear here only via an approved proposal.
DECISIONS_FILE: Final = "decisions/DECISIONS.md"

#: Metric incremented when an id reaches a resolution point that no block
#: in the corpus answers. Diagnostic only — an unresolvable id is dropped,
#: and the run is NOT marked degraded.
UNRESOLVED_METRIC: Final = "recall_unresolved_ids"

#: What :func:`_parse_statuses` writes for a ``Status`` the parser produced
#: as a **populated non-string** — a list, a mapping, a number.
#:
#: The live-status map is ``id -> str`` because that is the shape the indexed
#: legs' ``status`` column has, so the raw object cannot be carried through it.
#: Collapsing an unreadable status to ``""`` would be a lie in the fail-OPEN
#: direction: ``""`` means *unstated*, which :func:`is_admissible_status`
#: serves. This value is deliberately outside :data:`RECOGNISED_STATUSES`, so
#: the same predicate withholds it — the stale-index path then reaches the same
#: verdict as the direct-parse path, which is the entire reason
#: :func:`live_statuses` exists.
#:
#: A collision with an operator-written status is harmless: an unrecognised
#: status is withheld either way. It cannot collide with the ``allow`` widening,
#: which only ever carries recognised lifecycle statuses.
UNREADABLE_STATUS: Final = "!unreadable"


#: Statuses meaning "this block has not passed the governance gate".
#:
#: Derived from :data:`~mind_mem.enums.INITIAL_STATUS` through
#: :func:`~mind_mem.enums.mints_quarantine`, never hand-listed: a tier
#: whose row mints a non-servable status contributes that status here
#: automatically, so adding a withheld ingest tier needs no edit in this
#: module.
#:
#: The predicate is ``mints_quarantine`` rather than ``not is_servable``
#: because those two questions came apart when a **confined** tier
#: arrived (``enums.TIER_ID_PREFIXES``). ``DETECTOR_FINDING`` mints
#: ``open`` on ``C-``/``DREF-`` ids only; ``open`` is a lifecycle state a
#: live corpus has always held and recall has always served (Task blocks,
#: open loops), so folding it in here would have withheld every ``open``
#: block in the product to record one scanner. A confined tier's row is
#: not evidence that a block skipped the gate — its receipt is evidence
#: that it did not.
UNADMITTED: Final[frozenset[str]] = frozenset(
    INITIAL_STATUS[tier].value  # type: ignore[union-attr]  # mints_quarantine excludes the None rows
    for tier in INITIAL_STATUS
    if mints_quarantine(tier)
)

#: Lifecycle statuses recall recognises. Anything outside this set is
#: withheld — that is the fail-closed clause.
#:
#: Assembled from the vocabularies that already exist in the package so it
#: cannot silently disagree with them; ``tests/test_recall_admissibility``
#: pins each source, so a value added to one of them and not here fails the
#: build rather than being quietly withheld from every caller.
RECOGNISED_STATUSES: Final[frozenset[str]] = frozenset(
    {
        # mint vocabulary — mind_mem.enums
        "active",
        *(member.value for member in TaskStatus),
        # not-yet-done — _recall_constants.VALIDITY_STATUS_WIP
        "wip",
        "in-progress",
        "in_progress",
        # done-with, served demoted — _recall_constants.VALIDITY_STATUS_DEAD
        "deprecated",
        "archived",
        "rejected",
        "superseded",
        # committed work — contradiction_detector.COMMITTED_STATUSES
        "monitoring",
        "completed",
        # proposal lifecycle — apply_engine.VALID_STATUSES
        "staged",
        "applied",
        "deferred",
        "expired",
        "rolled_back",
        # open loops — sqlite_index active_only
        "open",
        # governance outcomes already written into live corpora
        "revoked",
        "resolved",
        "pending-review",
        "draft",
        "planning",
        "roadmap",
        "working",
        # dead-end registry lifecycle — dead_ends._LIVE_STATUSES
        "confirmed",
    }
    - UNADMITTED
)


def is_admissible_status(status: object) -> bool:
    """True when *status* names a block state recall may serve.

    Total and fail-closed over arbitrary input. Spelling is normalised
    (case, surrounding space) because a live corpus really does hold
    ``Active`` beside ``active``, and they are one state.

    An **unstated** status is servable. That is not a hole left open by
    accident: since the governed write paths landed, every write carries
    a receipt whose tier stamps a status, so a block with no status can
    only be one written before the gate existed — a new ingest door
    cannot produce one.

    "Unstated" has three on-disk spellings and they mean one thing: the
    field absent (``None``), the field empty (``""``), and the field
    written as a bare ``Status:`` with nothing after it, which the block
    parser renders as an empty **list** under its list-field convention.
    Treating the third differently from the first two would withhold a
    block for how its author spaced a line.
    """
    if status is None:
        return True
    if not isinstance(status, str):
        # Anything else is unstated only if it is empty; a populated non-string is a status this code cannot read, so it is withheld.
        return isinstance(status, (list, tuple, set, frozenset)) and not status
    normalised = status.strip().lower()
    if not normalised:
        return True
    return normalised in RECOGNISED_STATUSES


def _releasable_id_pattern() -> re.Pattern[str]:
    """Ids a release decision may name: the ingest drop corpora, only.

    Derived from the block-id prefix routing table rather than spelled
    out, so a new ingest corpus under ``memory/`` is releasable the
    moment it is routed. The restriction is the point: a release decision
    is a governed instrument for admitting what a *non-servable ingest
    tier* minted, and it must not double as a way to resurrect a
    superseded decision.
    """
    from .block_store import _BLOCK_PREFIX_MAP

    prefixes = sorted(prefix for prefix, (subdir, _file) in _BLOCK_PREFIX_MAP.items() if subdir == "memory")
    return re.compile(rf"^(?:{'|'.join(prefixes)})-[a-zA-Z0-9_.-]+$")


_RELEASE_ID_RE: re.Pattern[str] | None = None


def _release_id_re() -> re.Pattern[str]:
    global _RELEASE_ID_RE
    if _RELEASE_ID_RE is None:
        _RELEASE_ID_RE = _releasable_id_pattern()
    return _RELEASE_ID_RE


def _block_id(block: Mapping[str, Any]) -> str:
    return str(block.get("_id") or "")


def release_ids(blocks: Iterable[Mapping[str, Any]]) -> frozenset[str]:
    """Ids admitted by an **active** release decision inside *blocks*.

    The source of truth is ``decisions/DECISIONS.md``, written only by
    the apply engine — so an id can only appear here via an approved
    proposal, and a revoked or superseded release decision stops
    admitting its batch, which is what makes rollback re-quarantine for
    free.

    Reading it off the already-parsed block list rather than off disk is
    what removes the filesystem probe from the recall path. Every corpus
    the retrieval legs load (``CORPUS_FILES`` on the scan path,
    ``CORPUS_DIRS`` on the indexed one) contains the decisions file, so
    the answer travels with the question.
    """
    pattern = _release_id_re()
    released: set[str] = set()
    for block in blocks:
        # An ACTIVE release decision, and only an active one: revoking or
        # superseding it stops admitting its batch, which is what makes a
        # governance rollback re-quarantine for free.
        if not is_servable(block.get("Status")):
            continue
        raw = block.get(RELEASE_FIELD)
        if isinstance(raw, str):
            candidates: Sequence[str] = [raw]
        elif isinstance(raw, list):
            candidates = [str(item) for item in raw]
        else:
            continue
        released.update(c.strip() for c in candidates if pattern.match(c.strip()))
    return frozenset(released)


def _admitted(item: Mapping[str, Any], status_key: str, releases: frozenset[str], allow: frozenset[str]) -> bool:
    """``admissible := not tombstoned, and a recognised-and-admitted status, released, or allowed``."""
    status = item.get(status_key)
    if is_tombstoned(status):  # an erased source's derived block: refused ahead of the allow-list and the release set
        return False
    if is_admissible_status(status) or (isinstance(status, str) and status.strip().lower() in allow):
        return True
    return _block_id(item) in releases


def admissible(
    blocks: Sequence[Mapping[str, Any]],
    *,
    releases: frozenset[str] | None = None,
    status_key: str = "Status",
    allow: frozenset[str] = frozenset(),
) -> frozenset[str]:
    """The ids in *blocks* recall may serve: one pass for the release set, one for the answer, no IO."""
    admitted = releases if releases is not None else release_ids(blocks)
    return frozenset(bid for block in blocks if (bid := _block_id(block)) and _admitted(block, status_key, admitted, allow))


def admit_corpus(
    blocks: Sequence[Mapping[str, Any]],
    *,
    status_key: str = "Status",
    allow: frozenset[str] = frozenset(),
    workspace: str | None = None,
    releases: frozenset[str] = frozenset(),
) -> list[dict]:
    """The servable subset of a parsed corpus, order preserved.

    This is the form the block-splicing legs need. Graph expansion, KG
    fusion and entity prefetch each resolve a neighbour id straight out
    of the corpus they were handed, so filtering the corpus is what makes
    a withheld block *unresolvable* to them — closure by construction,
    rather than a filter each of them has to remember to call.

    *allow* readmits named statuses for one call. The only caller is
    ``recall(include_pending=True)``, where the operator has explicitly
    asked to see unreviewed signals; it is a per-call widening with a
    caller behind it, never a default.

    *releases* adds ids admitted by a release decision the list itself
    does not carry — :func:`admit_workspace_blocks` passes the workspace's
    governed release set here. It is a union with the in-list answer,
    never a replacement.
    """
    rows = [dict(b) for b in blocks]
    if workspace is not None:
        from .content_lifecycle import filter_revoked_credentials

        rows = filter_revoked_credentials(rows, workspace)
    admitted = release_ids(rows) | releases
    return [dict(b) for b in rows if _admitted(b, status_key, admitted, allow)]


def admit_workspace_blocks(
    blocks: Sequence[Mapping[str, Any]],
    *,
    workspace: str,
    status_key: str = "Status",
) -> list[dict]:
    """:func:`admit_corpus` for a leg whose blocks do not travel with the release set.

    The lifecycle legs (guardrails, task frames, dead ends), the dream
    cycle's daily-log passes and the index readers each read a slice that
    does not contain ``decisions/DECISIONS.md``, so the in-list release
    set :func:`admit_corpus` derives is empty for them by construction —
    a governed release would never reach them. This resolves the
    workspace's release set and hands it in.

    Lazily, as :func:`workspace_release_ids` requires: a slice whose every
    status is admissible cannot be changed by the release set, so the
    common case pays no decisions-file probe. Revoked-credential filtering
    and the fail-closed status allow-list are :func:`admit_corpus`'s own,
    unchanged.
    """
    rows = list(blocks)
    releases: frozenset[str] = frozenset()
    if any(not is_admissible_status(row.get(status_key)) for row in rows):
        releases = workspace_release_ids(workspace)
    return admit_corpus(rows, status_key=status_key, workspace=workspace, releases=releases)


def admit_expansion_corpus(
    blocks: Sequence[Mapping[str, Any]],
    *,
    workspace: str | None,
    status_key: str = "Status",
    allow: frozenset[str] = frozenset(),
) -> list[dict]:
    """Return an admitted corpus with source-ambiguous IDs removed.

    Graph and knowledge-graph expansion resolve an edge to a block through
    an ID map.  A duplicate ID from two source identities would otherwise
    make that map choose whichever row happened to be last.  Only the
    workspace-bound expansion path has enough authority to enforce this
    boundary; the no-workspace helpers retain their historical pre-admitted
    contract.  This function adds no lifecycle or ACL rule: it only removes
    IDs whose source identity cannot be unique after :func:`admit_corpus`.
    """
    rows = admit_corpus(blocks, status_key=status_key, allow=allow, workspace=workspace)
    if workspace is None or not rows:
        return rows

    from .content_lifecycle import content_identity

    identities: dict[str, set[object]] = {}
    counts: dict[str, int] = {}
    for row in rows:
        bid = _block_id(row)
        if not bid:
            continue
        identity = content_identity(row)
        # A missing or malformed source is itself ambiguous once the same ID
        # appears more than once; it cannot be allowed to borrow a sibling's
        # source-bound lifecycle state.
        identities.setdefault(bid, set()).add(identity)
        counts[bid] = counts.get(bid, 0) + 1
    # Even repeated rows from one source are unsafe to resolve by dict
    # insertion order.  Source identities remain collected for the shared
    # identity boundary and diagnostics, while the ID map rejects every
    # duplicate visible row conservatively.
    ambiguous = {bid for bid, count in counts.items() if count > 1}
    if ambiguous:
        source_aliases = sum(1 for values in identities.values() if len(values) > 1)
        _log.warning(
            "expansion_ambiguous_block_ids_withheld",
            count=len(ambiguous),
            source_aliases=source_aliases,
        )
    return [row for row in rows if _block_id(row) not in ambiguous]


def admit_leg(
    hits: Sequence[Mapping[str, Any]],
    *,
    status_key: str = "status",
    releases: frozenset[str] | None = None,
    allow: frozenset[str] = frozenset(),
    leg: str | None = None,
) -> list[dict]:
    """The servable subset of one leg's candidates, order preserved.

    Runs before fusion. *releases* is optional and resolved lazily by the
    caller: a candidate list that is entirely admissible cannot be
    changed by the release set, so the common case never resolves it.
    """
    admitted = releases or frozenset()
    kept = [dict(h) for h in hits if _admitted(h, status_key, admitted, allow)]
    if len(kept) != len(hits):
        _log.info("recall_withheld", leg=leg or "?", withheld=len(hits) - len(kept))
        metrics.inc("recall_withheld_candidates", len(hits) - len(kept))
    return kept


def count_unresolved(n: int = 1) -> None:
    """Record *n* ids that reached a resolution point no block answers.

    Diagnostic only. An unresolvable id is dropped — ``served`` is a
    subset of ``resolved`` is a subset of ``admissible`` — and the run is
    NOT marked degraded, because an index that has outrun the corpus is
    an ordinary consequence of a block being edited between two writes,
    not a failure of the retrieval.
    """
    if n > 0:
        metrics.inc(UNRESOLVED_METRIC, n)


def unresolved_count() -> int | float:
    """Process-wide count of dropped unresolvable ids."""
    return metrics.get(UNRESOLVED_METRIC)


# ---------------------------------------------------------------------------
# The one lookup that touches disk — for paths with no corpus in hand
# ---------------------------------------------------------------------------

#: Single-slot cache keyed on ``(realpath, mtime_ns, size)`` of the decisions
#: file. Any governance apply rewrites it and therefore changes the key, so a
#: release takes effect on the next recall without a reindex.
_RELEASE_CACHE: dict[tuple[object, ...], frozenset[str]] = {}


#: Single-slot cache keyed on the identity of every corpus file the live
#: status map was built from, so a workspace whose files have not moved
#: since the last resolution re-reads nothing.
_LIVE_STATUS_CACHE: dict[tuple[object, ...], dict[str, str]] = {}


def live_statuses(workspace: str) -> Mapping[str, str]:
    """``id -> live status``, or empty when the index's cache can be trusted.

    The FTS/vector indexes carry ``status`` as a **cache** of block state,
    and the indexed legs hand that cached copy straight to the allow-list.
    A cache is only as good as its freshness, and this one goes stale in
    the **fail-open** direction: ``apply_engine``'s governed ``set_status``
    operation flips an already-indexed ``active`` block to ``quarantined``
    in place, and an operator quarantining a block by editing the Markdown
    does the same. Until something reindexes, every indexed leg still reads
    ``active`` — and serves it. An admission decision read from a stale
    cache is not an admission decision.

    Release is deliberately NOT exposed to this: it is resolved live from
    ``decisions/DECISIONS.md`` by :func:`workspace_release_ids`, so a
    release still takes effect with no reindex and the attested index
    anchor stays stable across one.

    Returns empty — costing one staleness check and no corpus load — when
    either the index does not exist (nothing cached, so the hits came from
    a live parse already) or it is current (the cached column agrees with
    the corpus by construction).
    """
    import os

    start_reader(workspace)  # before the index is opened: a failed encrypted start refuses first
    from .sqlite_index import DB_REL_PATH, is_stale

    if not os.path.isfile(os.path.join(workspace, DB_REL_PATH)):
        return {}
    try:
        if not is_stale(workspace):
            return {}
    except Exception as exc:  # pragma: no cover — defensive
        # Unreadable index: resolve live rather than trust it. Fail-closed.
        _log.warning("index_staleness_check_failed", error=str(exc))

    from .corpus_registry import discover_corpus_files

    # ``discover_corpus_files``, not ``MarkdownBlockStore.list_blocks()``
    # and no longer ``CORPUS_FILES`` alone. The status map has to cover
    # every file a block can be served from, and that is the union of two
    # halves: the corpus TABLE — which names the four ``memory/`` drop
    # corpora (IMPORTED, INBOX, MESSAGES, INGEST), where withheld content
    # lives and which the store's directory walk cannot see — and the
    # ``CORPUS_DIRS`` markdown walk, which names every unnamed ``.md`` in
    # a corpus directory, which the table cannot see. A map built off
    # either half alone silently never covers the other (I-14).
    paths = [os.path.join(workspace, rel) for _label, rel in sorted(discover_corpus_files(workspace), key=lambda row: row[1])]
    paths = [path for path in paths if os.path.isfile(path)]
    looks = [_look(path) for path in paths]
    key = tuple(look for look, _rest in looks)
    cached = _LIVE_STATUS_CACHE.get(key)
    if cached is not None:
        return cached

    statuses = _parse_statuses(paths, start_reader(workspace))  # a failed encrypted start refuses before any read
    _LIVE_STATUS_CACHE.clear()
    if all(rest for _key, rest in looks):  # else a change in the same tick would not be seen
        _LIVE_STATUS_CACHE[key] = statuses
    _log.info("live_statuses_resolved", blocks=len(statuses))
    metrics.inc("recall_live_status_resolutions")
    return statuses


def _parse_statuses(paths: Sequence[str], read: Reader) -> dict[str, str]:
    """``id -> Status`` over *paths*, skipping whatever will not parse.

    A file that cannot be read contributes nothing rather than raising:
    the caller is deciding admissibility, and an unreadable corpus file
    must not take recall down. Its blocks simply keep whatever status
    the leg already carried, which the allow-list then judges.

    A ``Status`` of any form that holds the tombstone maps to the tombstone, so
    a release cannot readmit it here either. Any other non-string one is classified by
    :func:`is_admissible_status` itself, so the two cannot drift: what the
    direct-parse path would serve maps to the unstated spelling ``""``, and
    what it would withhold maps to :data:`UNREADABLE_STATUS` (flattening both
    to ``""`` served a ``["quarantined"]`` block once a stale index sent it here).
    """

    statuses: dict[str, str] = {}
    for path in paths:
        try:
            blocks = read(path)
        except (OSError, UnicodeDecodeError, ValueError):  # pragma: no cover
            continue
        for block in blocks:
            bid = _block_id(block)
            if not bid:
                continue
            raw = block.get("Status")
            if is_tombstoned(raw):  # the tombstone dominates every form, so the map cannot lose it
                statuses[bid] = TOMBSTONE_STATUS
            elif isinstance(raw, str):
                statuses[bid] = raw
            else:
                statuses[bid] = "" if is_admissible_status(raw) else UNREADABLE_STATUS
    return statuses


def _look(path: str) -> tuple[tuple[object, ...], bool]:
    """The cache key of one corpus file, and whether an answer from it may be kept (:mod:`mind_mem.file_stamp`)."""
    import os

    from .file_stamp import at_rest, stamp

    try:
        stat = os.stat(path)
    except OSError:  # pragma: no cover — defensive
        return (path,), False
    return (os.path.realpath(path), *stamp(stat)), at_rest(stat)


def _bytes_key(path: str) -> tuple[object, ...]:
    from .file_stamp import digest_of

    try:
        return (path, digest_of(path))
    except OSError:
        return (path, object())  # equal to nothing


def with_live_statuses(
    hits: list[dict],
    overrides: Mapping[str, str],
    *,
    status_key: str = "status",
) -> list[dict]:
    """*hits* with every index-cached status replaced by the live one.

    Returns the input object untouched when *overrides* is empty, so the
    fresh-index path — the common one — copies nothing.

    A hit the live map does not name is left alone rather than dropped:
    resolving it is :func:`admit_leg`'s job, and an id the corpus cannot
    answer for is handled as an unresolvable id, not as a status change.
    """
    if not overrides:
        return hits
    refreshed: list[dict] = []
    for hit in hits:
        bid = _block_id(hit)
        item = dict(hit)
        if bid in overrides:
            item[status_key] = overrides[bid]
        refreshed.append(item)
    return refreshed


def workspace_release_ids(workspace: str) -> frozenset[str]:
    """Release set for an indexed path, read from ``decisions/DECISIONS.md``.

    Call this **only** after a candidate has failed the status allow-list:
    an all-servable candidate list cannot be changed by the answer, so
    resolving it eagerly would be a filesystem probe that buys nothing.

    Never raises. An unreadable decisions file admits nothing, which is
    the fail-closed direction.
    """
    import os

    path = os.path.join(workspace, DECISIONS_FILE)
    if not os.path.exists(path):
        return frozenset()
    key, rest = _look(path)
    if not rest:  # it changed just now: its bytes are the key, so one search does not parse it at each step
        key = _bytes_key(path)
    cached = _RELEASE_CACHE.get(key)
    if cached is not None:
        return cached

    read = start_reader(workspace)  # the store starts first: a failed encrypted start refuses before any read

    try:
        blocks = read(path)
    except (OSError, UnicodeDecodeError, ValueError):
        return frozenset()
    result = release_ids(blocks)
    # Single slot: drop older keys rather than grow unbounded.
    _RELEASE_CACHE.clear()
    if rest or key == _bytes_key(path):  # a change during the read belongs to the next question
        _RELEASE_CACHE[key] = result
    return result
