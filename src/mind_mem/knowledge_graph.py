# Copyright 2026 STARGA, Inc.
"""Knowledge graph layer (v2.2.0) — SQLite-backed triple store.

Every memory block exists in a small relational graph. A triple
``(subject, predicate, object)`` captures a typed relationship, backed
by an SQLite adjacency table. The default backend requires no external
services; Neo4j / FalkorDB drop-ins stay on the roadmap.

Design highlights:

- Subjects and objects are canonicalised through an entity registry so
  alias chains (``"STARGA"`` ↔ ``"STARGA Inc"``) resolve to a single id.
- Predicates are typed (:class:`Predicate`) to avoid free-form string
  drift; callers wishing to register custom predicates use
  :func:`Predicate.register`.
- Each edge carries provenance: the `source_block_id`, a
  `confidence` in [0, 1], and optional `valid_from` / `valid_until`
  timestamps so downstream retrieval can weight or filter by freshness.
  Both bounds are *read* on every default query (:func:`_is_live`), so an
  edge dated in the future is not served until its window opens; a NULL
  bound means unbounded on that side.

**An edge is content, so it is admitted like content (5.0.2).** Edges are
served — ``graph_query`` and ``traverse_graph`` return them and
``kg_fusion`` splices their endpoints into recall — and until 5.0.2 they
entered with no receipt and no chain row: the measurement was
``add_edge(...)`` followed by *evidence +0, hash_chain +0, audit_chain +0*
through three separate doors. :meth:`KnowledgeGraph.add_edge` now begins
with :func:`~mind_mem.admission.require_admission` on the deterministic
:func:`edge_id`, exactly as every ``BlockStore.write_block`` begins with
it on the block id. The choke point is here rather than at the doors on
purpose: ``approve_edge`` delegates to ``add_edge``, so does the ingest
approval and so does the admin tool, and a door added tomorrow inherits
the refusal instead of having to remember the rule.

Pure Python, stdlib-only except two leaf modules: ``admission`` (which
itself imports only ``enums``) and ``graph_schema``, which folds the
predicate vocabulary, the entity-folding rule and the extraction prompt
into the deterministic ``schema_version`` every edge is stamped with —
the receipt says who authorised the edge, the stamp says what rules
produced it, and re-extraction needs both. Concurrency-safe.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable, Mapping, Optional
from urllib.parse import quote

from .admission import require_admission
from .graph_schema import stamp as stamp_schema_version
from .graph_schema import version_of as schema_version_of
from .observability import get_logger

# ---------------------------------------------------------------------------
# Predicate registry
# ---------------------------------------------------------------------------


class Predicate(str, Enum):
    """Typed predicates for the triple store.

    Inherits ``str`` so values serialise cleanly into MCP / JSONL
    envelopes. Callers may register additional predicates at runtime
    via :meth:`register` — they join the enum set under the same value
    convention (lowercase snake_case).
    """

    AUTHORED_BY = "authored_by"
    DEPENDS_ON = "depends_on"
    CONTRADICTS = "contradicts"
    SUPERSEDES = "supersedes"
    PART_OF = "part_of"
    MENTIONED_IN = "mentioned_in"
    RELATED_TO = "related_to"
    SUPPORTS = "supports"
    REFINES = "refines"
    DERIVED_FROM = "derived_from"

    # The four relation classes our corpus is actually made of, which the
    # repo-topology predicates above cannot express. Added 2026-09-07.
    #
    # Safe to widen here because the vocabulary is VERSIONED: graph_schema
    # folds ",".join(predicate_vocabulary()) into the schema_version stamped on
    # every edge, so adding a member moves the version (measured:
    # gs1-1c6c120ab419 -> gs1-9c14774a8026) and pre-widening edges stay
    # distinguishable through schema_version_histogram() and
    # edges_by_schema_version(). That sequencing — version before widening —
    # is what the roadmap item asked for, and it was already satisfied.
    #
    # Nothing else needs updating: llm_extractor builds its prompt vocabulary
    # from this enum directly, and graph_schema.predicate_vocabulary() reads it
    # too, so both pick these up without a second edit.
    MEMBER_OF = "member_of"  # person <-> organization
    JUSTIFIED_BY = "justified_by"  # decision <-> rationale
    OWNED_BY = "owned_by"  # commitment <-> owner
    EVIDENCED_BY = "evidenced_by"  # claim <-> evidence
    SAME_AS = "same_as"  # governed reversible entity equivalence

    @classmethod
    def from_str(cls, name: str) -> "Predicate":
        """Hyphen-tolerant, case-insensitive lookup. Honors runtime-registered predicates.

        Legacy predicate spellings recorded before the typed-edge layer
        existed (:data:`_PREDICATE_ALIASES` — e.g. the singular
        ``"contradiction"`` or the older ``"contraindicates"``) are folded
        onto their canonical typed relation so historical data keeps
        resolving. This is the back-compat half of subsuming the existing
        contradiction-edge work onto :attr:`CONTRADICTS`.
        """
        normalised = name.strip().lower().replace("-", "_")
        normalised = _PREDICATE_ALIASES.get(normalised, normalised)
        for pred in cls:
            if pred.value == normalised:
                return pred
        if normalised in _RUNTIME_PREDICATES:
            return _RUNTIME_PREDICATES[normalised]  # type: ignore[return-value]
        valid_builtin = [p.value for p in cls]
        valid_runtime = list(_RUNTIME_PREDICATES.keys())
        valid = ", ".join(valid_builtin + valid_runtime)
        raise ValueError(f"Unknown predicate: {name!r}. Valid: {valid}")

    @classmethod
    def register(cls, name: str) -> "Predicate":
        """Register a new predicate at runtime.

        Returns a stable enum-like sentinel under the same lowercase
        snake_case value convention as the built-in predicates. Idempotent —
        re-registering an existing value (built-in or runtime) returns
        the same instance.

        The sentinel inherits ``str`` so it serialises identically to
        built-in predicates into MCP / JSONL envelopes. ``from_str`` looks
        runtime-registered values up alongside the closed enum members.
        """
        normalised = name.strip().lower().replace("-", "_")
        for pred in cls:
            if pred.value == normalised:
                return pred
        if normalised in _RUNTIME_PREDICATES:
            return _RUNTIME_PREDICATES[normalised]  # type: ignore[return-value]
        sentinel = str.__new__(_RuntimePredicate, normalised)
        sentinel._name_ = normalised.upper()
        sentinel._value_ = normalised
        _RUNTIME_PREDICATES[normalised] = sentinel
        return sentinel  # type: ignore[return-value]


class _RuntimePredicate(str):
    """str-subclass sentinel for runtime-registered predicates.

    Quacks like a closed ``Predicate`` enum member in the contexts where
    the rest of the module touches predicates (``.value`` / equality on
    the string form / SQLite TEXT serialisation). Not a true enum member,
    but indistinguishable for the call sites that read ``predicate.value``
    or compare to a string predicate field.
    """

    __slots__ = ("_name_", "_value_")
    # Slot type annotations so mypy treats the attributes as declared
    # instance state instead of "no attribute" on dynamic assignment.
    _name_: str
    _value_: str

    @property
    def name(self) -> str:
        return self._name_

    @property
    def value(self) -> str:
        return self._value_

    def __repr__(self) -> str:
        return f"<Predicate.{self._name_}: {self._value_!r}>"


_RUNTIME_PREDICATES: dict[str, "_RuntimePredicate"] = {}

#: Legacy / synonymous predicate spellings folded onto a canonical typed
#: relation by :meth:`Predicate.from_str`. Keys are already
#: hyphen-normalised (``-`` → ``_``, lowercased). The contradiction entries
#: subsume the pre-typed-edge contradiction-edge work onto
#: :attr:`Predicate.CONTRADICTS` without a data migration: any row or caller
#: still using the old spelling resolves to the one canonical predicate.
_PREDICATE_ALIASES: dict[str, str] = {
    "contradiction": "contradicts",
    "contradicted_by": "contradicts",
    "contraindicates": "contradicts",
    "refined_by": "refines",
    "supported_by": "supports",
    "superseded_by": "supersedes",
}

#: The five first-class typed relations of the edge layer (roadmap §a).
#: Recall can weight edges per relation rather than fusing a flat edge set.
TYPED_RELATIONS: frozenset[Predicate] = frozenset(
    {
        Predicate.SUPPORTS,
        Predicate.CONTRADICTS,
        Predicate.REFINES,
        Predicate.SUPERSEDES,
        Predicate.DERIVED_FROM,
    }
)

#: Lex-sorted string values of the typed relations — a deterministic order
#: for iteration / bucketing (no clock, no set-iteration nondeterminism).
TYPED_RELATION_VALUES: tuple[str, ...] = tuple(sorted(p.value for p in TYPED_RELATIONS))


def is_typed_relation(predicate: "Predicate | str") -> bool:
    """True iff *predicate* is one of the five first-class typed relations."""
    try:
        pred = predicate if isinstance(predicate, Predicate) else Predicate.from_str(predicate)
    except ValueError:
        return False
    return pred.value in {p.value for p in TYPED_RELATIONS}


# ---------------------------------------------------------------------------
# Entity registry — canonical entity resolution
# ---------------------------------------------------------------------------


def _canonicalise(name: str) -> str:
    """Lowercased + whitespace-collapsed canonical form for an entity name."""
    return " ".join(name.strip().lower().split())


def _decode_observations(raw: Optional[str]) -> list[str]:
    """Parse the ``entities.observations`` JSON column into a list of facts.

    Tolerant of NULL / malformed content (returns ``[]``) so a corrupt row
    can never crash a read. Non-string members are dropped; the result is
    lex-sorted for a deterministic view regardless of stored order.
    """
    import json as _json

    if not raw:
        return []
    try:
        data = _json.loads(raw)
    except (ValueError, TypeError):
        return []
    if not isinstance(data, list):
        return []
    return sorted(str(x) for x in data if isinstance(x, str))


def default_db_path(workspace: str) -> str:
    """Canonical on-disk location of the workspace knowledge graph.

    Mirrors the MCP layer's ``_kg_path`` helper so library callers
    (ingest, recall fusion, CLI) and the MCP tools always address the
    same database file.
    """
    return os.path.join(workspace, "memory", "knowledge_graph.db")


def _parse_iso8601(value: str) -> datetime:
    """Parse ``value`` as an ISO 8601 UTC timestamp.

    Accepts both ``Z`` and explicit ``+00:00`` suffixes. Raises
    :class:`ValueError` on malformed input so the caller can refuse
    the write instead of corrupting the store.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(f"timestamp must be a non-empty ISO 8601 string, got {value!r}")
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _is_live(valid_from: Optional[str], valid_until: Optional[str], moment: datetime) -> bool:
    """Whether a validity window contains *moment*.

    Both bounds are inclusive and both are optional. ``valid_from=None``
    means "no lower bound" — the claim has always held — and
    ``valid_until=None`` means "no upper bound": it has not been retired.
    A wholly NULL interval, the shape of every edge written while these
    columns had a writer but no reader, is therefore live at every
    instant, which is what keeps reading ``valid_from`` a patch-level
    change on an existing store rather than a silent mass withdrawal.

    A malformed bound is not live, in either direction. Corrupt data must
    not be able to keep a retired claim alive; by symmetry it must not be
    able to admit a claim whose start instant cannot be read either.

    This is the single place the window is interpreted. ``_query_edges``
    and the edge-grounded answer path both come through here so a
    point-in-time answer and a live read can never disagree about what
    "live" means.
    """
    if valid_from is not None:
        try:
            if _parse_iso8601(valid_from) > moment:
                return False
        except ValueError:
            return False
    if valid_until is not None:
        try:
            if _parse_iso8601(valid_until) < moment:
                return False
        except ValueError:
            return False
    return True


class EntityRegistry:
    """Map surface forms (aliases) to canonical entity ids.

    The registry is intentionally lightweight — no fuzzy matching, no
    embeddings. It handles the common coreference case where the same
    entity appears under varied capitalisation or abbreviation.

    Backed by two SQLite tables:

        entities(id PRIMARY KEY, canonical TEXT)
        aliases(alias PRIMARY KEY, entity_id TEXT)

    The ``alias`` column is the canonicalised surface form so lookups
    never depend on the caller's casing.
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS entities (
        id         TEXT PRIMARY KEY,
        canonical  TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS aliases (
        alias      TEXT PRIMARY KEY,
        entity_id  TEXT NOT NULL,
        FOREIGN KEY (entity_id) REFERENCES entities(id)
    );
    CREATE INDEX IF NOT EXISTS idx_aliases_entity ON aliases(entity_id);
    """

    def __init__(self, conn: sqlite3.Connection, lock: threading.RLock) -> None:
        self._conn = conn
        self._lock = lock

    def resolve(self, surface: str) -> str:
        """Return the canonical entity id for *surface*, creating it if new."""
        canon = _canonicalise(surface)
        if not canon:
            raise ValueError("entity name must not be empty")
        with self._lock:
            row = self._conn.execute("SELECT entity_id FROM aliases WHERE alias = ?", (canon,)).fetchone()
            if row is not None:
                return str(row["entity_id"])
            # New entity — id derived from the canonical form. Surface
            # strings that canonicalise identically are intentionally
            # merged (that's the whole point of the registry).
            entity_id = canon
            self._conn.execute(
                "INSERT OR IGNORE INTO entities(id, canonical) VALUES (?, ?)",
                (entity_id, canon),
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO aliases(alias, entity_id) VALUES (?, ?)",
                (canon, entity_id),
            )
            self._conn.commit()
            return entity_id

    def lookup(self, surface: str) -> Optional[str]:
        """Read-only alias resolution: return the entity id for
        *surface* or ``None`` when unknown.

        Unlike :meth:`resolve`, this never creates an entity — safe to
        call from read paths (recall fusion) where minting registry
        rows as a side effect of a query would pollute the graph.
        """
        canon = _canonicalise(surface)
        if not canon:
            return None
        with self._lock:
            row = self._conn.execute("SELECT entity_id FROM aliases WHERE alias = ?", (canon,)).fetchone()
        return None if row is None else str(row["entity_id"])

    def add_alias(self, alias: str, entity_id: str) -> None:
        """Bind *alias* → *entity_id*. Idempotent.

        Raises ValueError when the target id is unknown.
        """
        with self._lock:
            exists = self._conn.execute("SELECT 1 FROM entities WHERE id = ?", (entity_id,)).fetchone()
            if exists is None:
                raise ValueError(f"unknown entity_id: {entity_id!r}")
            self._conn.execute(
                "INSERT OR IGNORE INTO aliases(alias, entity_id) VALUES (?, ?)",
                (_canonicalise(alias), entity_id),
            )
            self._conn.commit()

    def aliases_for(self, entity_id: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT alias FROM aliases WHERE entity_id = ? ORDER BY alias",
                (entity_id,),
            ).fetchall()
        return [r["alias"] for r in rows]

    # ------------------------------------------------------------------
    # Observations — accreted per-entity facts (roadmap §b, flag-gated)
    # ------------------------------------------------------------------

    def migrate_observations(self) -> bool:
        """Idempotently add the ``entities.observations`` column.

        ``observations`` is a JSON list of accreted facts about an entity,
        so entity-centric multi-hop questions that never mention a block id
        have somewhere to aggregate. Guarded by a column-exists check, so
        re-running on an already-migrated database is a pure no-op.

        Returns ``True`` when the column was added by this call, ``False``
        when it already existed (no-op). Deterministic — no clock / rand.
        """
        with self._lock:
            cols = {row[1] for row in self._conn.execute("PRAGMA table_info(entities)").fetchall()}
            if "observations" in cols:
                return False
            self._conn.execute("ALTER TABLE entities ADD COLUMN observations TEXT NOT NULL DEFAULT '[]'")
            self._conn.commit()
        return True

    def migrate_entity_type(self) -> bool:
        """Add the nullable ``entity_type`` column. Idempotent, no clock, no rand.

        Entities were ``(id, canonical)`` — untyped. That is why the graph would
        accept ``DOG --works_at--> MICROSOFT``: not because no rule existed, but
        because there was no type for a rule to check. Predicate domain/range
        (``ontology.PredicateConstraint``) needs a type on each end.

        NULLABLE on purpose. Every entity already in a store predates typing,
        and back-filling a guess would manufacture provenance the operator never
        asserted. An untyped entity is honestly unknown, and
        ``Ontology.validate_triple`` treats unknown against a constrained side
        as a violation rather than a pass — so typing is required to write a
        constrained edge, never assumed.

        Returns ``True`` when this call added the column.
        """
        with self._lock:
            cols = {row[1] for row in self._conn.execute("PRAGMA table_info(entities)").fetchall()}
            if "entity_type" in cols:
                return False
            self._conn.execute("ALTER TABLE entities ADD COLUMN entity_type TEXT")
            self._conn.commit()
        return True

    def set_entity_type(self, entity_id: str, entity_type: Optional[str]) -> None:
        """Record (or clear) the type of a resolved entity."""
        self.migrate_entity_type()
        with self._lock:
            self._conn.execute("UPDATE entities SET entity_type = ? WHERE id = ?", (entity_type, entity_id))
            self._conn.commit()

    def type_of(self, entity_id: str) -> Optional[str]:
        """Return the entity's declared type, or ``None`` when untyped."""
        self.migrate_entity_type()
        with self._lock:
            row = self._conn.execute("SELECT entity_type FROM entities WHERE id = ?", (entity_id,)).fetchone()
        if row is None:
            return None
        value = row["entity_type"]
        return str(value) if value else None

    def _require_observations(self) -> None:
        """Gate observation access behind the v4 ``entity_observations`` flag
        and ensure the column exists (lazy, idempotent migration)."""
        from .v4 import feature_flags

        feature_flags.require_enabled("entity_observations")
        self.migrate_observations()

    def add_observation(self, surface: str, fact: str) -> list[str]:
        """Append *fact* to *surface*'s entity observation list.

        Facts are deduplicated and stored in lexicographic order so the
        serialised column is a deterministic function of the fact *set* —
        re-adding the same fact, or adding facts in a different order,
        yields byte-identical storage. Returns the full accreted list.

        Requires the ``entity_observations`` v4 flag.
        """
        import json as _json

        text = fact.strip()
        if not text:
            raise ValueError("observation fact must be a non-empty string")
        self._require_observations()
        entity_id = self.resolve(surface)
        with self._lock:
            row = self._conn.execute("SELECT observations FROM entities WHERE id = ?", (entity_id,)).fetchone()
            current = _decode_observations(row["observations"] if row is not None else "[]")
            merged = sorted(set(current) | {text})
            self._conn.execute(
                "UPDATE entities SET observations = ? WHERE id = ?",
                (_json.dumps(merged, separators=(",", ":"), ensure_ascii=False), entity_id),
            )
            self._conn.commit()
        return merged

    def observations(self, surface: str) -> list[str]:
        """Return the lex-ordered accreted fact list for *surface*.

        Read-only: never mints a registry row. Unknown entities and
        never-observed entities both return ``[]``. Requires the
        ``entity_observations`` v4 flag.
        """
        self._require_observations()
        entity_id = self.lookup(surface)
        if entity_id is None:
            return []
        with self._lock:
            row = self._conn.execute("SELECT observations FROM entities WHERE id = ?", (entity_id,)).fetchone()
        if row is None:
            return []
        return _decode_observations(row["observations"])


# ---------------------------------------------------------------------------
# Edge value object
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Edge:
    """Immutable representation of a triple + provenance."""

    subject: str
    predicate: Predicate
    object: str
    source_block_id: str
    confidence: float = 1.0
    valid_from: Optional[str] = None  # ISO8601; None = "always"
    valid_until: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence!r}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "predicate": self.predicate.value,
            "object": self.object,
            "source_block_id": self.source_block_id,
            "confidence": round(self.confidence, 6),
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Edge proposal — HITL-gated typed-edge write (wedge guardrail, roadmap §a)
# ---------------------------------------------------------------------------

#: Proposal lifecycle states. A staged proposal has NOT touched the
#: source-of-truth ``edges`` table; only ``approve_edge`` commits.
PROPOSAL_STAGED = "staged"
PROPOSAL_APPLIED = "applied"
PROPOSAL_REJECTED = "rejected"
MERGE_REVERSED = "reversed"

#: Provenance markers stamped onto an edge's ``metadata.origin`` so the write
#: path is auditable after the fact. ``approve_edge`` (the HITL propose→approve
#: flow) stamps :data:`EDGE_ORIGIN_HITL_APPROVED`; the direct admin-scoped MCP
#: ``graph_add_edge`` tool stamps :data:`EDGE_ORIGIN_DIRECT_ADMIN`. A read of an
#: edge's origin thus tells an operator whether it went through review or an
#: admin bypass.
EDGE_ORIGIN_HITL_APPROVED = "hitl_approved"
EDGE_ORIGIN_DIRECT_ADMIN = "direct_admin"

#: Domain separator in the :func:`edge_id` preimage. Distinct from the
#: proposal id's tag so a staged proposal and the edge it commits to can
#: never collide on one id — the chain has to be able to tell the operator
#: decision apart from the write it authorised.
_EDGE_ID_TAG = "mm-edge-v1"


def edge_id(subject: str, predicate: "Predicate | str", object_: str, source_block_id: str) -> str:
    """The id an admission receipt names when it authorises this edge.

    Derived by SHA-256 over a canonical, NUL-separated preimage of the
    edge tuple — no clock, no counter, no randomness — so a door can
    compute exactly what :meth:`KnowledgeGraph.add_edge` will demand
    before it opens a scope, and re-adding the same edge (``INSERT OR
    IGNORE`` makes that idempotent) asks for the same id twice.

    Canonicalisation matches the storage key: the entity surfaces are
    folded the way :class:`EntityRegistry` folds them and the predicate
    through :meth:`Predicate.from_str`, so ``"STARGA"`` and
    ``"  starga "`` — which land on one row — also land on one id. An id
    that varied with the caller's spelling would let a receipt cover a
    write it did not describe.

    ``source_block_id`` is part of the preimage because it is part of the
    edges primary key: two edges that differ only in provenance are two
    rows, so they are two admissions.

    Raises:
        ValueError: an unknown predicate, or a blank ``source_block_id``
            — both refused here rather than after a scope was opened.
    """
    pred = predicate if isinstance(predicate, Predicate) else Predicate.from_str(str(predicate))
    if not source_block_id or not source_block_id.strip():
        raise ValueError("source_block_id is required for provenance")
    preimage = "\x00".join(
        [
            _EDGE_ID_TAG,
            _canonicalise(subject),
            pred.value,
            _canonicalise(object_),
            source_block_id.strip(),
        ]
    ).encode("utf-8")
    return "E-" + hashlib.sha256(preimage).hexdigest()[:16]


def _edge_proposal_id(subject: str, predicate_value: str, object_: str, source_block_id: str) -> str:
    """Deterministic id for an edge proposal.

    Derived by SHA-256 over a canonical, NUL-separated preimage of the
    edge tuple — no clock, no counter, no randomness — so proposing the
    same edge twice collapses onto one id (idempotent staging) and the id
    is reproducible across processes and substrates.
    """
    preimage = "\x00".join(
        [
            "mm-edge-proposal-v1",
            _canonicalise(subject),
            predicate_value,
            _canonicalise(object_),
            source_block_id.strip(),
        ]
    ).encode("utf-8")
    return "EP-" + hashlib.sha256(preimage).hexdigest()[:16]


def _entity_merge_proposal_id(winner_id: str, loser_id: str) -> str:
    """Derive a stable id for one explicitly directed merge proposal."""
    preimage = "\x00".join(("mm-entity-merge-v1", winner_id, loser_id)).encode("utf-8")
    return "EMP-" + hashlib.sha256(preimage).hexdigest()[:16]


def _validate_entity_merge_identity(proposal_id: str, proposal: "EntityMergeProposal") -> None:
    """Validate the persisted proposal fields used to authorize a merge.

    The proposal table is a persistence boundary: a row can be malformed or
    edited independently of the Python staging method.  Approval and reversal
    must therefore bind the row's primary key to its endpoint pair before
    opening an admission scope.  This binds endpoint identity, not a claim
    that the rationale is immutable; the admission content still records the
    rationale currently present in the row.
    """
    if not isinstance(proposal_id, str) or proposal_id != proposal.proposal_id:
        raise EntityMergeError("entity merge proposal identity is malformed")
    if not all(isinstance(value, str) and value.strip() for value in (proposal.winner_id, proposal.loser_id)):
        raise EntityMergeError("entity merge proposal endpoints are malformed")
    if proposal.winner_id == proposal.loser_id:
        raise EntityMergeError("entity merge proposal endpoints must be distinct")
    if not isinstance(proposal.rationale, str) or sum(not char.isspace() for char in proposal.rationale) < 8:
        raise EntityMergeError("entity merge proposal rationale is malformed")
    expected = _entity_merge_proposal_id(proposal.winner_id, proposal.loser_id)
    if proposal_id != expected:
        raise EntityMergeError("entity merge proposal identity does not match its endpoints")


@dataclass(frozen=True)
class EdgeProposal:
    """A staged, human-review-gated typed edge.

    The source-of-truth graph never self-modifies: an ``EdgeProposal`` sits
    in a separate ``edge_proposals`` table until :meth:`KnowledgeGraph.approve_edge`
    commits it. Entity resolution is deferred to approval time so staging a
    proposal touches neither the ``entities`` nor the ``edges`` table.
    """

    proposal_id: str
    subject: str
    predicate: Predicate
    object: str
    source_block_id: str
    status: str = PROPOSAL_STAGED
    confidence: float = 1.0
    valid_from: Optional[str] = None
    valid_until: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "subject": self.subject,
            "predicate": self.predicate.value,
            "object": self.object,
            "source_block_id": self.source_block_id,
            "status": self.status,
            "confidence": round(self.confidence, 6),
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class EntityMergeProposal:
    """A staged, directed proposal to assert a reversible ``SAME_AS`` edge."""

    proposal_id: str
    winner_id: str
    loser_id: str
    rationale: str
    status: str = PROPOSAL_STAGED
    metadata: dict = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "winner_id": self.winner_id,
            "loser_id": self.loser_id,
            "rationale": self.rationale,
            "status": self.status,
            "metadata": self.metadata,
        }


class EntityMergeError(ValueError):
    """A governed entity equivalence proposal cannot be safely applied."""


# ---------------------------------------------------------------------------
# KnowledgeGraph — the public surface
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Corroboration:
    """How many independent blocks assert one claim, and how strongly.

    ``corroborated_confidence`` combines the per-edge confidences as
    independent evidence for the same claim (``1 - prod(1 - c_i)``): two
    sources at 0.6 outrank one source at 0.8, and no amount of
    corroboration can exceed 1.0. Inputs are sorted before the product so
    the floating-point result is a function of the *set* of confidences,
    not of row order — the same claim scores identically on any machine.

    It is a **combiner, not a calibration**: it says how much independent
    support a claim has, not what fraction of such claims turn out true.
    Fitting that mapping to outcomes is the conformal-calibration work
    tracked separately; naming this one honestly is what keeps the two
    from being confused.
    """

    subject: str
    predicate: str
    object: str
    source_block_ids: tuple[str, ...]
    confidences: tuple[float, ...]

    @property
    def sources(self) -> int:
        """Distinct blocks asserting this claim."""
        return len(self.source_block_ids)

    @property
    def corroborated_confidence(self) -> float:
        """Independent-evidence combination of the per-source confidences."""
        remaining = 1.0
        for value in self.confidences:
            remaining *= 1.0 - value
        return round(1.0 - remaining, 6)

    @classmethod
    def from_edges(cls, claim: tuple[str, str, str], edges: list["Edge"]) -> "Corroboration":
        """Build from the rows of one claim.

        Deduplicates by ``source_block_id``: one block asserting a claim
        twice is one source, or a repeated document would manufacture
        corroboration out of nothing. When it does appear twice the
        strongest confidence for that block wins.
        """
        best: dict[str, float] = {}
        for edge in edges:
            block = edge.source_block_id
            if block not in best or edge.confidence > best[block]:
                best[block] = edge.confidence
        blocks = tuple(sorted(best))
        return cls(
            subject=claim[0],
            predicate=claim[1],
            object=claim[2],
            source_block_ids=blocks,
            confidences=tuple(sorted(best[b] for b in blocks)),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "sources": self.sources,
            "source_block_ids": list(self.source_block_ids),
            "corroborated_confidence": self.corroborated_confidence,
        }


@dataclass(frozen=True)
class GraphStats:
    """Snapshot of graph size for observability."""

    entities: int
    edges: int
    predicates: dict[str, int]
    orphan_entities: int  # entities with no incoming or outgoing edges

    def as_dict(self) -> dict[str, Any]:
        return {
            "entities": self.entities,
            "edges": self.edges,
            "predicates": self.predicates,
            "orphan_entities": self.orphan_entities,
        }


_log = get_logger("knowledge_graph")


class OntologyViolation(ValueError):
    """An edge contradicts the active ontology's domain/range for its predicate.

    Raised only in ``enforce`` mode. In ``warn`` the violation is logged and the
    edge is written, so a store can be measured before it is policed.
    """


class KnowledgeGraph:
    """SQLite-backed triple store with entity registry + N-hop traversal.

    Args:
        db_path: Absolute path to the SQLite database. The directory
            is created if absent.
    """

    SCHEMA = (
        EntityRegistry.SCHEMA
        + """
    CREATE TABLE IF NOT EXISTS edges (
        subject          TEXT NOT NULL,
        predicate        TEXT NOT NULL,
        object           TEXT NOT NULL,
        source_block_id  TEXT NOT NULL,
        confidence       REAL NOT NULL DEFAULT 1.0,
        valid_from       TEXT,
        valid_until      TEXT,
        metadata         TEXT NOT NULL DEFAULT '{}',
        PRIMARY KEY (subject, predicate, object, source_block_id)
    );
    CREATE INDEX IF NOT EXISTS idx_edges_subject ON edges(subject);
    CREATE INDEX IF NOT EXISTS idx_edges_object ON edges(object);
    CREATE INDEX IF NOT EXISTS idx_edges_predicate ON edges(predicate);
    CREATE TABLE IF NOT EXISTS edge_proposals (
        proposal_id      TEXT PRIMARY KEY,
        subject          TEXT NOT NULL,
        predicate        TEXT NOT NULL,
        object           TEXT NOT NULL,
        source_block_id  TEXT NOT NULL,
        status           TEXT NOT NULL DEFAULT 'staged',
        confidence       REAL NOT NULL DEFAULT 1.0,
        valid_from       TEXT,
        valid_until      TEXT,
        metadata         TEXT NOT NULL DEFAULT '{}'
    );
    CREATE INDEX IF NOT EXISTS idx_edge_proposals_status ON edge_proposals(status);
    CREATE TABLE IF NOT EXISTS entity_merge_proposals (
        proposal_id TEXT PRIMARY KEY,
        winner_id TEXT NOT NULL,
        loser_id TEXT NOT NULL,
        rationale TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'staged',
        metadata TEXT NOT NULL DEFAULT '{}'
    );
    CREATE INDEX IF NOT EXISTS idx_entity_merge_proposals_status
        ON entity_merge_proposals(status);
    CREATE TABLE IF NOT EXISTS entity_merge_lineage (
        proposal_id TEXT PRIMARY KEY,
        winner_id TEXT NOT NULL,
        loser_id TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'applied',
        same_as_source_block_id TEXT NOT NULL,
        FOREIGN KEY (proposal_id) REFERENCES entity_merge_proposals(proposal_id)
    );
    """
    )

    def __init__(self, db_path: str) -> None:
        self._db_path = os.path.realpath(db_path)
        os.makedirs(os.path.dirname(self._db_path), exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self._db_path,
            timeout=30.0,
            isolation_level="DEFERRED",
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        with self._lock:
            self._conn.executescript(self.SCHEMA)
            self._conn.commit()
        self.entities = EntityRegistry(self._conn, self._lock)
        # Ontology gate, inert until an operator sets it. Held as plain
        # attributes rather than read from config on each call so the OFF path
        # costs one string compare and never touches disk.
        self._ontology_mode: str = "off"
        self._ontology = None

    @classmethod
    def open_read_only(cls, db_path: str) -> "KnowledgeGraph":
        """Open an existing graph without creating or migrating graph data.

        The normal constructor is intentionally a writable store constructor:
        it creates the parent, enables WAL, and installs the current schema.
        Read surfaces must not use that path because even a malformed or
        partially initialized database would be changed by a question.  This
        factory binds SQLite's ``mode=ro`` URI and validates only the tables
        needed by traversal; callers receive ``sqlite3.DatabaseError`` when
        the file is not a usable graph. SQLite may update WAL shared-memory
        coordination for a live graph; read-only here forbids logical database
        writes and schema changes, not SQLite reader bookkeeping.
        """
        path = os.path.realpath(db_path)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        uri = f"file:{quote(path, safe='/')}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0, check_same_thread=False)
        try:
            tables = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}
            required = {"entities", "aliases", "edges"}
            if not required.issubset(tables):
                missing = ", ".join(sorted(required - tables))
                raise sqlite3.DatabaseError(f"graph schema is incomplete; missing {missing}")
        except Exception:
            conn.close()
            raise

        graph = cls.__new__(cls)
        graph._db_path = path
        graph._lock = threading.RLock()
        graph._conn = conn
        graph._conn.row_factory = sqlite3.Row
        graph.entities = EntityRegistry(graph._conn, graph._lock)
        graph._ontology_mode = "off"
        graph._ontology = None
        return graph

    # ------------------------------------------------------------------
    # Edge CRUD
    # ------------------------------------------------------------------

    def set_ontology(self, ontology, *, mode: str = "enforce") -> None:
        """Install an ontology and choose how violations are handled.

        *mode* is ``off`` / ``warn`` / ``enforce``. Passing ``None`` for
        *ontology* removes it, which returns the graph to its previous
        behaviour exactly.
        """
        valid = {"off", "warn", "enforce"}
        if mode not in valid:
            raise ValueError(f"ontology mode must be one of {sorted(valid)}, got {mode!r}")
        self._ontology = ontology
        self._ontology_mode = "off" if ontology is None else mode

    def _active_ontology(self):
        return self._ontology

    def _enforce_ontology(self, s_id: str, pred: "Predicate | str", o_id: str) -> None:
        """Refuse an edge the active ontology says cannot exist.

        The predicate vocabulary said which verbs are spellable; it never said
        which subjects and objects they are meaningful between, so
        ``DOG --works_at--> MICROSOFT`` was as writable as a true statement.
        ``ontology.PredicateConstraint`` supplies domain and range;
        ``entities.type_of`` supplies the two ends.

        Three modes, matching the redaction layer's idiom rather than inventing
        a second one:

        ``off``      (default) no check at all — not even a type lookup, so a
                     store that does not use this pays nothing for it;
        ``warn``     log the violation and write the edge anyway;
        ``enforce``  raise ``OntologyViolation`` and write nothing.

        Off by default because enabling it rejects edges the store previously
        accepted, and because an untyped entity fails a constrained side by
        design — a store that predates typing would refuse most writes until
        its entities are typed. That is the correct order (type, then enforce),
        and it is the operator's to sequence.
        """
        mode = str(self._ontology_mode or "off").lower()
        if mode == "off":
            return
        onto = self._active_ontology()
        if onto is None:
            return
        name = pred.value if hasattr(pred, "value") else str(pred)
        errors = onto.validate_triple(self.entities.type_of(s_id), name, self.entities.type_of(o_id))
        if not errors:
            return
        detail = f"{s_id} --{name}--> {o_id}: " + "; ".join(errors)
        if mode == "warn":
            _log.warning("ontology_violation_admitted", detail=detail, mode=mode)
            return
        _log.warning("ontology_violation_refused", detail=detail, mode=mode)
        raise OntologyViolation(detail)

    def add_edge(
        self,
        subject: str,
        predicate: "Predicate | str",
        object: str,
        *,
        source_block_id: str,
        confidence: float = 1.0,
        valid_from: Optional[str] = None,
        valid_until: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Edge:
        """Admit the edge, resolve both ends via the registry, then insert it.

        Duplicate edges with the same ``(subject, predicate, object,
        source_block_id)`` tuple collapse to a single row; the ``INSERT
        OR IGNORE`` ensures repeated ingestion is idempotent.

        This is the governance choke point for the graph, and the only
        one: :meth:`approve_edge`, ``graph_ingest.approve_relation_signals``
        and the admin ``graph_add_edge`` tool all land their edge through
        here, so a receipt is required once instead of at three doors that
        each have to remember.

        The admission check runs **before** ``entities.resolve``, which
        writes rows of its own — an ungated call must leave the database
        exactly as it found it, not half-populated with entities for an
        edge that was refused. ``source_block_id`` is validated first
        because the id is derived from it.

        A receipt carries no ``status`` for an edge (there is no such
        field), and ``require_admission`` reads an unstated status as
        servable — which is the truth here, since ``graph_query`` serves
        every edge it finds. The consequence is deliberate: a tier that
        mints a withheld status (external ingest, agent message, auto
        capture) **cannot** land an edge, and the scopes that can are
        ``admit_edge`` — the one the three doors open, whose
        :attr:`~mind_mem.enums.IngestTier.EDGE_APPROVAL` tier exists for
        exactly this — the proposal apply, and the carrying tiers.

        Raises:
            UngatedWriteError: no admission scope is open, or the open one
                does not cover this edge's :func:`edge_id`.
            ValueError: unknown predicate, blank ``source_block_id``,
                out-of-range confidence, or malformed validity timestamps.
        """
        import json as _json

        pred = predicate if isinstance(predicate, Predicate) else Predicate.from_str(predicate)
        if pred.value == Predicate.SAME_AS.value:
            raise EntityMergeError("SAME_AS edges require propose_entity_merge and admin approval")
        if not source_block_id or not source_block_id.strip():
            raise ValueError("source_block_id is required for provenance")
        # Before the admission check, and therefore before ``resolve``
        # mints entity rows: a malformed stamp is a refusable call, and a
        # refusable call must leave the database exactly as it found it.
        # An id the caller already carries is preserved rather than
        # overwritten -- that is how a proposal staged under one
        # vocabulary keeps its extraction-time schema through an approval
        # committed under a wider one.
        stamped_metadata = stamp_schema_version(metadata)
        require_admission(edge_id(subject, pred, object, source_block_id))
        s_id = self.entities.resolve(subject)
        o_id = self.entities.resolve(object)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {confidence!r}")
        # Validate timestamps up front so malformed ISO 8601 is caught
        # at write time, not silently compared as a raw string at read.
        if valid_from is not None:
            _parse_iso8601(valid_from)
        if valid_until is not None:
            _parse_iso8601(valid_until)
        if valid_from is not None and valid_until is not None:
            if _parse_iso8601(valid_until) < _parse_iso8601(valid_from):
                raise ValueError("valid_until must be >= valid_from")

        # ONTOLOGY GATE — what this edge may CONNECT, checked after both ends
        # resolve (their types are needed) and before anything is written.
        #
        # Default OFF. Turning it on rejects edges the store previously
        # accepted, so it is opt-in per the versioning rule; and an untyped
        # entity fails a constrained side, which would refuse most writes in a
        # store that predates typing until its entities are typed.
        self._enforce_ontology(s_id, pred, o_id)

        edge = Edge(
            subject=s_id,
            predicate=pred,
            object=o_id,
            source_block_id=source_block_id.strip(),
            confidence=float(confidence),
            valid_from=valid_from,
            valid_until=valid_until,
            metadata=stamped_metadata,
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO edges
                    (subject, predicate, object, source_block_id,
                     confidence, valid_from, valid_until, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    edge.subject,
                    edge.predicate.value,
                    edge.object,
                    edge.source_block_id,
                    edge.confidence,
                    edge.valid_from,
                    edge.valid_until,
                    # default=str handles datetime / set / other non-
                    # JSON-native metadata values gracefully instead of
                    # crashing mid-insert.
                    _json.dumps(
                        edge.metadata,
                        separators=(",", ":"),
                        default=str,
                        sort_keys=True,
                    ),
                ),
            )
            self._conn.commit()
        return edge

    # ------------------------------------------------------------------
    # HITL-gated typed-edge proposals (wedge guardrail, roadmap §a)
    # ------------------------------------------------------------------

    def propose_edge_ex(
        self,
        subject: str,
        predicate: "Predicate | str",
        object: str,
        *,
        source_block_id: str,
        confidence: float = 1.0,
        valid_from: Optional[str] = None,
        valid_until: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> tuple[EdgeProposal, bool]:
        """Stage a typed edge for human review — the ONLY sanctioned write
        path for the typed-edge layer.

        The source-of-truth graph never self-modifies: this inserts a row
        into ``edge_proposals`` and touches neither ``entities`` nor
        ``edges``. A later :meth:`approve_edge` is the sole committer.
        Restaging the same tuple with the same content is idempotent and
        never clobbers a decided status; another confidence or validity
        window is a new proposal under its own id. Returns ``(proposal, created)``.

        All validation (predicate, provenance, confidence, ISO-8601 timestamps)
        runs here, so a malformed proposal is refused up front.
        """
        pred = predicate if isinstance(predicate, Predicate) else Predicate.from_str(predicate)
        if not source_block_id or not source_block_id.strip():
            raise ValueError("source_block_id is required for provenance")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {confidence!r}")
        if valid_from is not None:
            _parse_iso8601(valid_from)
        if valid_until is not None:
            _parse_iso8601(valid_until)
        if valid_from is not None and valid_until is not None:
            if _parse_iso8601(valid_until) < _parse_iso8601(valid_from):
                raise ValueError("valid_until must be >= valid_from")

        # Stamped at staging, not at approval: the schema that produced
        # the triple is the one in force when it was proposed, and
        # ``add_edge`` preserves an id it is handed.
        meta = stamp_schema_version(metadata)
        pid = _edge_proposal_id(subject, pred.value, object, source_block_id)
        from .edge_proposal_claim import claim_edge_row

        stored_id, created = claim_edge_row(
            self._conn,
            self._lock,
            pid,
            (
                subject,
                pred.value,
                object,
                source_block_id.strip(),
                PROPOSAL_STAGED,
                float(confidence),
                valid_from,
                valid_until,
                json.dumps(meta, separators=(",", ":"), default=str, sort_keys=True),
            ),
        )
        got = self.get_edge_proposal(stored_id)
        assert got is not None  # nosec B101 — just inserted-or-found above
        return got, created

    def propose_edge(self, *args: Any, **kwargs: Any) -> EdgeProposal:
        """Stage a typed edge for human review: :meth:`propose_edge_ex` with the same arguments, returning only the proposal."""
        return self.propose_edge_ex(*args, **kwargs)[0]

    def get_edge_proposal(self, proposal_id: str) -> Optional[EdgeProposal]:
        """Return the staged/decided proposal by id, or ``None`` if unknown."""
        import json as _json

        with self._lock:
            row = self._conn.execute(
                "SELECT proposal_id, subject, predicate, object, source_block_id, "
                "status, confidence, valid_from, valid_until, metadata "
                "FROM edge_proposals WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
        if row is None:
            return None
        try:
            meta = _json.loads(row["metadata"] or "{}")
        except (ValueError, TypeError):
            meta = {}
        return EdgeProposal(
            proposal_id=row["proposal_id"],
            subject=row["subject"],
            predicate=Predicate.from_str(row["predicate"]),
            object=row["object"],
            source_block_id=row["source_block_id"],
            status=row["status"],
            confidence=float(row["confidence"]),
            valid_from=row["valid_from"],
            valid_until=row["valid_until"],
            metadata=meta if isinstance(meta, dict) else {},
        )

    def list_edge_proposals(self, *, status: Optional[str] = None) -> list[EdgeProposal]:
        """List proposals, optionally filtered by status, in deterministic
        (``proposal_id`` lex) order."""
        import json as _json

        clauses = ""
        params: tuple[Any, ...] = ()
        if status is not None:
            clauses = "WHERE status = ?"
            params = (status,)
        sql = (
            "SELECT proposal_id, subject, predicate, object, source_block_id, "
            "status, confidence, valid_from, valid_until, metadata "
            f"FROM edge_proposals {clauses} ORDER BY proposal_id"  # nosec B608 — `clauses` is a fixed literal; status passes as a bind param
        )
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        out: list[EdgeProposal] = []
        for row in rows:
            try:
                meta = _json.loads(row["metadata"] or "{}")
            except (ValueError, TypeError):
                meta = {}
            out.append(
                EdgeProposal(
                    proposal_id=row["proposal_id"],
                    subject=row["subject"],
                    predicate=Predicate.from_str(row["predicate"]),
                    object=row["object"],
                    source_block_id=row["source_block_id"],
                    status=row["status"],
                    confidence=float(row["confidence"]),
                    valid_from=row["valid_from"],
                    valid_until=row["valid_until"],
                    metadata=meta if isinstance(meta, dict) else {},
                )
            )
        return out

    def approve_edge(self, proposal_id: str) -> Edge:
        """Commit a staged proposal to the source-of-truth graph.

        This is the sole path that turns a proposal into a real edge:
        it resolves both endpoints and delegates to :meth:`add_edge`
        (idempotent), then marks the proposal ``applied``. Approving an
        already-applied proposal re-commits idempotently. A ``rejected``
        proposal cannot be approved.

        Provenance: the committed edge is stamped ``metadata.origin =
        "hitl_approved"`` so an operator-approved edge is distinguishable
        from one written through the direct admin-scoped :meth:`add_edge`
        path (which stamps ``"direct_admin"``). This closes the audit gap
        where an approved edge and a directly-added edge were byte-identical.

        Governance: this opens no scope of its own — it commits through
        :meth:`add_edge`, so it runs inside the caller's. The door is
        ``mcp.tools.graph.approve_edge``, which opens ``admit_edge``
        over :func:`edge_id` of the proposal's own tuple (computable from
        the proposal before this is called, because both ids are derived
        from the same canonical preimage). An approval with no scope open
        raises :class:`~mind_mem.admission.UngatedWriteError` and leaves
        the proposal ``staged``.
        """
        prop = self.get_edge_proposal(proposal_id)
        if prop is None:
            raise KeyError(f"unknown edge proposal: {proposal_id!r}")
        if prop.status == PROPOSAL_REJECTED:
            raise ValueError(f"cannot approve a rejected proposal: {proposal_id!r}")
        edge = self.add_edge(
            prop.subject,
            prop.predicate,
            prop.object,
            source_block_id=prop.source_block_id,
            confidence=prop.confidence,
            valid_from=prop.valid_from,
            valid_until=prop.valid_until,
            metadata={**prop.metadata, "origin": EDGE_ORIGIN_HITL_APPROVED},
        )
        with self._lock:
            self._conn.execute(
                "UPDATE edge_proposals SET status = ? WHERE proposal_id = ?",
                (PROPOSAL_APPLIED, proposal_id),
            )
            self._conn.commit()
        return edge

    def reject_edge(self, proposal_id: str) -> EdgeProposal:
        """Mark a staged proposal ``rejected``. No edge is ever written.

        Rejecting an already-applied proposal is refused (the edge is
        already committed — rejecting the proposal would misrepresent the
        graph). Rejecting an already-rejected proposal is idempotent.
        """
        prop = self.get_edge_proposal(proposal_id)
        if prop is None:
            raise KeyError(f"unknown edge proposal: {proposal_id!r}")
        if prop.status == PROPOSAL_APPLIED:
            raise ValueError(f"cannot reject an already-applied proposal: {proposal_id!r}")
        with self._lock:
            self._conn.execute(
                "UPDATE edge_proposals SET status = ? WHERE proposal_id = ?",
                (PROPOSAL_REJECTED, proposal_id),
            )
            self._conn.commit()
        updated = self.get_edge_proposal(proposal_id)
        assert updated is not None  # nosec B101 — row existed above, only status changed
        return updated

    # ------------------------------------------------------------------
    # Governed entity equivalence (RA.4)
    # ------------------------------------------------------------------

    def propose_entity_merge(
        self,
        winner_id: str,
        loser_id: str,
        *,
        rationale: str,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> EntityMergeProposal:
        """Stage a directed, reversible ``SAME_AS`` assertion.

        The names are exact registry ids: staging never resolves a surface
        form, creates an entity, or changes source-of-truth graph rows.
        """
        if not isinstance(winner_id, str) or not winner_id.strip():
            raise EntityMergeError("winner_id must be a non-empty entity id")
        if not isinstance(loser_id, str) or not loser_id.strip():
            raise EntityMergeError("loser_id must be a non-empty entity id")
        winner, loser = winner_id.strip(), loser_id.strip()
        if winner == loser:
            raise EntityMergeError("winner_id and loser_id must be distinct")
        if not isinstance(rationale, str) or sum(not char.isspace() for char in rationale) < 8:
            raise EntityMergeError("entity merge rationale must be at least 8 non-whitespace characters")
        with self._lock:
            rows = self._conn.execute("SELECT id FROM entities WHERE id IN (?, ?)", (winner, loser)).fetchall()
            if {str(row["id"]) for row in rows} != {winner, loser}:
                raise EntityMergeError("winner_id and loser_id must name existing entities")
            proposal_id = _entity_merge_proposal_id(winner, loser)
            held = self.get_entity_merge_proposal(proposal_id)
            if held is not None and held.rationale != rationale.strip():
                raise EntityMergeError(f"{proposal_id} already exists with another rationale; the pair has one proposal")
            self._conn.execute(
                "INSERT OR IGNORE INTO entity_merge_proposals "
                "(proposal_id, winner_id, loser_id, rationale, status, metadata) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    proposal_id,
                    winner,
                    loser,
                    rationale.strip(),
                    PROPOSAL_STAGED,
                    json.dumps(dict(metadata or {}), separators=(",", ":"), sort_keys=True, default=str),
                ),
            )
            self._conn.commit()
        proposal = self.get_entity_merge_proposal(proposal_id)
        assert proposal is not None  # nosec B101 — inserted-or-ignored above
        return proposal

    def get_entity_merge_proposal(self, proposal_id: str) -> Optional[EntityMergeProposal]:
        """Return one entity-equivalence proposal, if it exists."""
        with self._lock:
            row = self._conn.execute(
                "SELECT proposal_id, winner_id, loser_id, rationale, status, metadata FROM entity_merge_proposals WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
        if row is None:
            return None
        try:
            metadata = json.loads(row["metadata"] or "{}")
        except (TypeError, ValueError):
            metadata = {}
        return EntityMergeProposal(
            proposal_id=row["proposal_id"],
            winner_id=row["winner_id"],
            loser_id=row["loser_id"],
            rationale=row["rationale"],
            status=row["status"],
            metadata=metadata if isinstance(metadata, dict) else {},
        )

    def list_entity_merge_proposals(self, *, status: Optional[str] = None) -> list[EntityMergeProposal]:
        """List proposals in deterministic id order."""
        with self._lock:
            if status is None:
                rows = self._conn.execute("SELECT proposal_id FROM entity_merge_proposals ORDER BY proposal_id").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT proposal_id FROM entity_merge_proposals WHERE status = ? ORDER BY proposal_id",
                    (status,),
                ).fetchall()
        return [proposal for row in rows if (proposal := self.get_entity_merge_proposal(row["proposal_id"])) is not None]

    def _validate_applied_entity_merge_state(self, proposal: EntityMergeProposal) -> None:
        """Verify the persisted lineage and edge behind an applied proposal.

        An idempotent approval must not turn a missing or edited edge into an
        ``applied`` success.  Keep this check under the caller's transaction
        lock so the proposal, lineage, and exact SAME_AS edge are one state.
        """
        lineage = self._conn.execute(
            "SELECT winner_id, loser_id, status, same_as_source_block_id FROM entity_merge_lineage WHERE proposal_id = ?",
            (proposal.proposal_id,),
        ).fetchone()
        if lineage is None or lineage["status"] != PROPOSAL_APPLIED:
            raise EntityMergeError("entity merge lineage is missing or already reversed")
        if (lineage["winner_id"], lineage["loser_id"]) != (proposal.winner_id, proposal.loser_id):
            raise EntityMergeError("entity merge proposal and lineage endpoints do not match")
        if lineage["same_as_source_block_id"] != proposal.proposal_id:
            raise EntityMergeError("entity merge lineage source does not match proposal")
        exists = self._conn.execute(
            "SELECT 1 FROM edges WHERE subject = ? AND predicate = ? AND object = ? AND source_block_id = ?",
            (proposal.winner_id, Predicate.SAME_AS.value, proposal.loser_id, proposal.proposal_id),
        ).fetchone()
        if exists is None:
            raise EntityMergeError("entity merge SAME_AS edge is missing or changed")

    def approve_entity_merge(self, proposal_id: str) -> EntityMergeProposal:
        """Apply a staged proposal by adding one governed ``SAME_AS`` edge.

        Entity rows, aliases, observations, and source edges remain intact.
        The edge is the reversible lineage record and the read-side
        :meth:`same_as_component` method supplies the union-find view.
        Admission names the exact edge, rechecked against the locked proposal.
        Proposal identity alone is not authority to write unrelated corpus blocks.
        """
        proposal = self.get_entity_merge_proposal(proposal_id)
        if proposal is None:
            raise KeyError(f"unknown entity merge proposal: {proposal_id!r}")
        _validate_entity_merge_identity(proposal_id, proposal)
        if proposal.status in {PROPOSAL_REJECTED, MERGE_REVERSED}:
            raise EntityMergeError(f"cannot approve entity merge in status {proposal.status!r}")
        require_admission(edge_id(proposal.winner_id, Predicate.SAME_AS, proposal.loser_id, proposal_id))
        source_id = proposal_id.strip()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = self.get_entity_merge_proposal(proposal_id)
                if current is None:
                    raise KeyError(f"unknown entity merge proposal: {proposal_id!r}")
                _validate_entity_merge_identity(proposal_id, current)
                require_admission(edge_id(current.winner_id, Predicate.SAME_AS, current.loser_id, proposal_id))
                if current.status == PROPOSAL_APPLIED:
                    self._validate_applied_entity_merge_state(current)
                    self._conn.commit()
                    return current
                if current.status != PROPOSAL_STAGED:
                    raise EntityMergeError(f"cannot approve entity merge in status {current.status!r}")
                ids = self._conn.execute("SELECT id FROM entities WHERE id IN (?, ?)", (current.winner_id, current.loser_id)).fetchall()
                if {str(row["id"]) for row in ids} != {current.winner_id, current.loser_id}:
                    raise EntityMergeError("entity merge references an entity that no longer exists")
                conflict = self._conn.execute(
                    "SELECT 1 FROM edges WHERE predicate = ? AND ((subject = ? AND object = ?) OR (subject = ? AND object = ?)) LIMIT 1",
                    (Predicate.SAME_AS.value, current.winner_id, current.loser_id, current.loser_id, current.winner_id),
                ).fetchone()
                if conflict is not None:
                    raise EntityMergeError("entity merge conflicts with an existing SAME_AS edge")
                if current.loser_id in self.same_as_component(current.winner_id):
                    raise EntityMergeError("entity merge would create a SAME_AS cycle")
                stamped = stamp_schema_version({"origin": EDGE_ORIGIN_HITL_APPROVED, "merge_proposal_id": proposal_id})
                self._conn.execute(
                    "INSERT INTO edges (subject, predicate, object, source_block_id, confidence, "
                    "valid_from, valid_until, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        current.winner_id,
                        Predicate.SAME_AS.value,
                        current.loser_id,
                        source_id,
                        1.0,
                        None,
                        None,
                        json.dumps(stamped, separators=(",", ":"), sort_keys=True, default=str),
                    ),
                )
                self._conn.execute(
                    "INSERT INTO entity_merge_lineage "
                    "(proposal_id, winner_id, loser_id, status, same_as_source_block_id) VALUES (?, ?, ?, ?, ?)",
                    (proposal_id, current.winner_id, current.loser_id, PROPOSAL_APPLIED, source_id),
                )
                self._conn.execute(
                    "UPDATE entity_merge_proposals SET status = ? WHERE proposal_id = ?",
                    (PROPOSAL_APPLIED, proposal_id),
                )
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
        updated = self.get_entity_merge_proposal(proposal_id)
        assert updated is not None  # nosec B101 — committed above
        return updated

    def reverse_entity_merge(self, proposal_id: str) -> EntityMergeProposal:
        """Retract the governed ``SAME_AS`` edge, restoring the raw view.

        This is an approved graph-state transition under the same exact edge
        scope as approval, with reversal recorded in admission metadata. It
        does not grant permission to delete any corpus block.
        """
        proposal = self.get_entity_merge_proposal(proposal_id)
        if proposal is None:
            raise KeyError(f"unknown entity merge proposal: {proposal_id!r}")
        _validate_entity_merge_identity(proposal_id, proposal)
        if proposal.status not in {PROPOSAL_APPLIED, MERGE_REVERSED}:
            raise EntityMergeError("only an applied entity merge can be reversed")
        require_admission(edge_id(proposal.winner_id, Predicate.SAME_AS, proposal.loser_id, proposal_id))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # The pre-lock row only decides whether this call may enter
                # the governed operation.  A concurrent writer can change a
                # proposal between that read and BEGIN IMMEDIATE, so the
                # locked row is authoritative for status, identity, and the
                # exact lineage/edge selected below.
                current = self.get_entity_merge_proposal(proposal_id)
                if current is None:
                    raise KeyError(f"unknown entity merge proposal: {proposal_id!r}")
                _validate_entity_merge_identity(proposal_id, current)
                require_admission(edge_id(current.winner_id, Predicate.SAME_AS, current.loser_id, proposal_id))
                if current.status == MERGE_REVERSED:
                    self._conn.commit()
                    return current
                if current.status != PROPOSAL_APPLIED:
                    raise EntityMergeError("only an applied entity merge can be reversed")
                self._validate_applied_entity_merge_state(current)
                self._conn.execute(
                    "DELETE FROM edges WHERE subject = ? AND predicate = ? AND object = ? AND source_block_id = ?",
                    (current.winner_id, Predicate.SAME_AS.value, current.loser_id, current.proposal_id),
                )
                self._conn.execute("UPDATE entity_merge_lineage SET status = ? WHERE proposal_id = ?", (MERGE_REVERSED, proposal_id))
                self._conn.execute("UPDATE entity_merge_proposals SET status = ? WHERE proposal_id = ?", (MERGE_REVERSED, proposal_id))
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
        updated = self.get_entity_merge_proposal(proposal_id)
        assert updated is not None  # nosec B101 — committed above
        return updated

    # ------------------------------------------------------------------
    # Relationship-aware view (roadmap §a — weight per relation, not flat)
    # ------------------------------------------------------------------

    def relations_of(
        self,
        entity: str,
        *,
        direction: str = "outgoing",
        include_expired: bool = False,
    ) -> dict[str, list[Edge]]:
        """Bucket an entity's typed edges by relation for relationship-aware
        recall.

        Returns a dict keyed by every typed-relation value (lex order,
        always all five keys present — empty lists when absent) so a recall
        fuser can weight ``supports`` differently from ``contradicts``
        instead of collapsing them into one flat neighbour set. ``direction``
        is ``"outgoing"`` (subject→object), ``"incoming"`` (object→subject),
        or ``"both"``.
        """
        direction = direction.lower()
        if direction not in {"outgoing", "incoming", "both"}:
            raise ValueError("direction must be 'outgoing', 'incoming', or 'both'")
        buckets: dict[str, list[Edge]] = {value: [] for value in TYPED_RELATION_VALUES}
        for value in TYPED_RELATION_VALUES:
            pred = Predicate.from_str(value)
            collected: list[Edge] = []
            if direction in {"outgoing", "both"}:
                collected.extend(self.edges_from(entity, predicate=pred, include_expired=include_expired))
            if direction in {"incoming", "both"}:
                collected.extend(self.edges_to(entity, predicate=pred, include_expired=include_expired))
            collected.sort(key=lambda e: (-e.confidence, e.subject, e.object, e.source_block_id))
            buckets[value] = collected
        return buckets

    def edges_from(
        self,
        subject: str,
        *,
        predicate: "Predicate | str | None" = None,
        include_expired: bool = False,
    ) -> list[Edge]:
        """Return outgoing edges from *subject*, optionally filtered."""
        s_id = self.entities.resolve(subject)
        return self._query_edges(
            subject=s_id,
            predicate=predicate,
            include_expired=include_expired,
        )

    def edges_to(
        self,
        object: str,
        *,
        predicate: "Predicate | str | None" = None,
        include_expired: bool = False,
    ) -> list[Edge]:
        """Return incoming edges to *object*."""
        o_id = self.entities.resolve(object)
        return self._query_edges(
            object_=o_id,
            predicate=predicate,
            include_expired=include_expired,
        )

    def edges_of(
        self,
        entity: str,
        *,
        direction: str = "both",
        predicate: "Predicate | str | None" = None,
        include_expired: bool = False,
        include_equivalents: bool = False,
    ) -> list[Edge]:
        """Edges touching *entity*, resolved **without minting a row**.

        :meth:`edges_from` and :meth:`edges_to` go through
        ``entities.resolve``, which creates the entity when it is unknown
        — correct for a write path, wrong for one that answers questions:
        asking "what does the graph know about X" would silently add X to
        the graph. This uses :meth:`EntityRegistry.lookup` instead, so an
        unknown entity yields ``[]`` and the registry is untouched.

        ``direction`` is ``"outgoing"``, ``"incoming"`` or ``"both"``;
        results are de-duplicated (a self-edge appears once) and ordered
        deterministically by ``(-confidence, subject, predicate, object,
        source_block_id)``.
        """
        direction = direction.lower()
        if direction not in {"outgoing", "incoming", "both"}:
            raise ValueError("direction must be 'outgoing', 'incoming', or 'both'")
        entity_id = self.entities.lookup(entity)
        if entity_id is None:
            return []
        entity_ids = self.same_as_component(entity_id) if include_equivalents else (entity_id,)
        collected: list[Edge] = []
        for current_id in entity_ids:
            if direction in {"outgoing", "both"}:
                collected.extend(self._query_edges(subject=current_id, predicate=predicate, include_expired=include_expired))
            if direction in {"incoming", "both"}:
                collected.extend(self._query_edges(object_=current_id, predicate=predicate, include_expired=include_expired))
        seen: set[tuple[str, str, str, str]] = set()
        unique: list[Edge] = []
        for edge in collected:
            key = (edge.subject, edge.predicate.value, edge.object, edge.source_block_id)
            if key in seen:
                continue
            seen.add(key)
            unique.append(edge)
        unique.sort(key=lambda e: (-e.confidence, e.subject, e.predicate.value, e.object, e.source_block_id))
        return unique

    def same_as_component(self, entity: str) -> tuple[str, ...]:
        """Return the deterministic union-find view of an entity.

        ``SAME_AS`` edges are the sole source of equivalence. This read-only
        traversal never rewrites entity IDs, aliases, observations, or source
        edges; absent entities return an empty tuple and cyclic edges are safe.
        """
        with self._lock:
            start = self.entities.lookup(entity)
            if start is None and isinstance(entity, str):
                row = self._conn.execute("SELECT id FROM entities WHERE id = ?", (entity,)).fetchone()
                start = None if row is None else str(row["id"])
            if start is None:
                return ()
            seen = {start}
            queue = deque([start])
            while queue:
                node = queue.popleft()
                rows = self._conn.execute(
                    "SELECT subject, object FROM edges WHERE predicate = ? AND (subject = ? OR object = ?) ORDER BY subject, object",
                    (Predicate.SAME_AS.value, node, node),
                ).fetchall()
                for row in rows:
                    other = row["object"] if row["subject"] == node else row["subject"]
                    if other not in seen:
                        seen.add(other)
                        queue.append(other)
            return tuple(sorted(seen))

    def _query_edges(
        self,
        *,
        subject: Optional[str] = None,
        object_: Optional[str] = None,
        predicate: "Predicate | str | None" = None,
        include_expired: bool = False,
    ) -> list[Edge]:
        import json as _json

        clauses: list[str] = []
        params: list[Any] = []
        if subject is not None:
            clauses.append("subject = ?")
            params.append(subject)
        if object_ is not None:
            clauses.append("object = ?")
            params.append(object_)
        if predicate is not None:
            pred = predicate if isinstance(predicate, Predicate) else Predicate.from_str(predicate)
            clauses.append("predicate = ?")
            params.append(pred.value)
        # We load the raw rows and apply the temporal filter in Python
        # because SQLite's text comparison on ISO 8601 strings breaks
        # on fractional seconds (`12:34:56.999Z` < `12:34:56Z` by ASCII
        # ordering). Parsing to datetime keeps the comparison correct
        # for both ends of the window.
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT subject, predicate, object, source_block_id, confidence, "
            "valid_from, valid_until, metadata FROM edges "
            f"{where} ORDER BY confidence DESC, subject, predicate, object"  # nosec B608 — clauses are built from a fixed set of column names ("subject", "object", "predicate"); all values pass as bind params via `params`
        )
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        if not include_expired:
            # BOTH bounds, against one clock read. Testing only
            # ``valid_until`` left ``valid_from`` write-validated and
            # never read, which made an edge dated in the future live
            # today. :func:`_is_live` owns the semantics (inclusive
            # bounds, NULL = unbounded, malformed = not live).
            now_dt = datetime.now(timezone.utc)
            rows = [row for row in rows if _is_live(row["valid_from"], row["valid_until"], now_dt)]
        out: list[Edge] = []
        for row in rows:
            try:
                meta = _json.loads(row["metadata"] or "{}")
            except (ValueError, TypeError):
                meta = {}
            out.append(
                Edge(
                    subject=row["subject"],
                    predicate=Predicate.from_str(row["predicate"]),
                    object=row["object"],
                    source_block_id=row["source_block_id"],
                    confidence=float(row["confidence"]),
                    valid_from=row["valid_from"],
                    valid_until=row["valid_until"],
                    metadata=meta if isinstance(meta, dict) else {},
                )
            )
        return out

    # ------------------------------------------------------------------
    # Traversal
    # ------------------------------------------------------------------

    def neighbors(
        self,
        entity: str,
        *,
        depth: int = 1,
        predicate: "Predicate | str | None" = None,
        direction: str = "outgoing",
        include_expired: bool = False,
        max_results: int = 256,
        resolve_same_as: bool = False,
    ) -> list[dict[str, Any]]:
        """Breadth-first N-hop expansion from *entity*.

        Args:
            entity: Starting entity (any alias — it's resolved).
            depth: Maximum hops (1 = direct neighbours). Capped at 8
                so hostile callers can't blow up CPU on huge graphs.
            predicate: Optional predicate filter. `None` traverses all.
            direction: ``"outgoing"`` follows subject→object, ``"incoming"``
                follows object→subject, ``"both"`` does both.
            include_expired: Bypass the validity window entirely —
                include edges past their ``valid_until`` **and** edges
                whose ``valid_from`` has not been reached.
            max_results: Cap on returned neighbours (stops the traversal
                once reached).
            resolve_same_as: Treat each approved SAME_AS component as one
                zero-hop state, so every component member contributes edges
                at the current BFS level.

        Returns:
            List of dicts: ``{entity, hop, path}`` where ``path`` is the
            sequence of intermediate entities.
        """
        if depth < 1:
            return []
        depth = min(int(depth), 8)
        direction = direction.lower()
        if direction not in {"outgoing", "incoming", "both"}:
            raise ValueError("direction must be 'outgoing', 'incoming', or 'both'")

        start = self.entities.resolve(entity)
        component_cache: dict[str, tuple[str, ...]] = {}

        def component_for(node: str) -> tuple[str, ...]:
            """Return the equivalence component without charging a hop.

            A resolved neighborhood treats SAME_AS as a quotient: every
            member of the component supplies edges at the current BFS
            level.  Caching the component for each member keeps a chain of
            equivalent entities from repeatedly walking the same rows.
            """
            if not resolve_same_as:
                return (node,)
            cached = component_cache.get(node)
            if cached is not None:
                return cached
            component = self.same_as_component(node)
            for member in component:
                component_cache[member] = component
            return component

        starts = component_for(start)
        seen: set[str] = set(starts)
        # The component is one logical start state.  Its members are all
        # queried below, so enqueueing each member would duplicate work and
        # make paths depend on the order of the SAME_AS rows.
        queue: deque[tuple[str, int, tuple[str, ...]]] = deque([(start, 0, (start,))])
        out: list[dict[str, Any]] = []

        while queue and len(out) < max_results:
            node, hop, path = queue.popleft()
            if hop >= depth:
                continue
            neighbours: list[tuple[str, str]] = []  # (next_node, predicate)
            for source_id in component_for(node):
                if direction in {"outgoing", "both"}:
                    for e in self._query_edges(
                        subject=source_id,
                        predicate=predicate,
                        include_expired=include_expired,
                    ):
                        neighbours.append((e.object, e.predicate.value))
                if direction in {"incoming", "both"}:
                    for e in self._query_edges(
                        object_=source_id,
                        predicate=predicate,
                        include_expired=include_expired,
                    ):
                        neighbours.append((e.subject, e.predicate.value))
            for nxt, pred in neighbours:
                # SAME_AS is the quotient relation in this mode, so do not
                # expose component-internal edges as ordinary neighbours.
                if resolve_same_as and pred == Predicate.SAME_AS.value:
                    continue
                target_component = component_for(nxt)
                if any(member in seen for member in target_component):
                    continue
                seen.update(target_component)
                new_path = path + (nxt,)
                out.append({"entity": nxt, "hop": hop + 1, "path": list(new_path), "predicate": pred})
                if len(out) >= max_results:
                    break
                queue.append((nxt, hop + 1, new_path))

        return out

    # ------------------------------------------------------------------
    # Corroboration — an edge asserted by three blocks is not one edge
    # ------------------------------------------------------------------

    def corroboration_index(
        self,
        *,
        source_block_ids: "Iterable[str] | None" = None,
    ) -> dict[tuple[str, str, str], "Corroboration"]:
        """Every distinct triple, with the independent sources behind it.

        ``(subject, predicate, object)`` is the *claim*; ``source_block_id``
        is part of the edges primary key, so one claim asserted by three
        blocks is three rows. Until now those three rows ranked exactly
        like one row asserted once, which is the opposite of how evidence
        works.

        Derived, never stored. It is a pure function of the ``edges``
        table — recomputed on demand, identical on any machine, and it
        writes nothing, so a corroboration score can never become
        ungoverned content that entered the graph without a receipt. That
        is the "sidecar only, never in the sealed preimage" rule taken to
        its end: there is no sidecar to keep in sync.
        """
        allowed = None if source_block_ids is None else frozenset(str(item) for item in source_block_ids)
        grouped: dict[tuple[str, str, str], list[Edge]] = {}
        for edge in self._all_edges():
            if allowed is not None and edge.source_block_id not in allowed:
                continue
            grouped.setdefault((edge.subject, edge.predicate.value, edge.object), []).append(edge)
        return {claim: Corroboration.from_edges(claim, edges) for claim, edges in sorted(grouped.items())}

    def corroboration_of(
        self,
        subject: str,
        predicate: "Predicate | str",
        object: str,
    ) -> "Corroboration":
        """Corroboration for one claim. Unknown claims score zero.

        Entity surfaces are folded exactly as the store folds them, so a
        caller may pass any alias.
        """
        pred = predicate if isinstance(predicate, Predicate) else Predicate.from_str(predicate)
        s_id = self.entities.lookup(subject) or _canonicalise(subject)
        o_id = self.entities.lookup(object) or _canonicalise(object)
        claim = (s_id, pred.value, o_id)
        matching = [e for e in self._all_edges() if (e.subject, e.predicate.value, e.object) == claim]
        return Corroboration.from_edges(claim, matching)

    def single_source_claims(self) -> list["Corroboration"]:
        """Claims resting on exactly one block, in deterministic order.

        Not a defect list — most claims legitimately have one source. It
        is the set a reviewer should read differently from a claim three
        independent blocks agree on, and naming it is what lets a consumer
        weight the two apart.
        """
        return [c for c in self.corroboration_index().values() if c.sources == 1]

    # ------------------------------------------------------------------
    # Schema generations — distinguishable, comparable, re-extractable
    # ------------------------------------------------------------------

    def _all_edges(self) -> list[Edge]:
        """Every stored edge, expired ones included.

        ``include_expired=True`` on purpose: the temporal filter reads a
        clock, and a schema report that changed its answer at midnight
        would not be a schema report. A stale-schema edge is stale
        whether or not its validity window has closed.
        """
        return self._query_edges(include_expired=True)

    def schema_version_histogram(self) -> dict[str, int]:
        """Edge count per stamped schema id, lex-ordered.

        Edges written before stamping existed (and any row whose stamp is
        malformed) are counted under the empty-string key rather than
        dropped: "how many edges cannot say what produced them" is the
        first number an operator needs, and silently omitting them would
        report a cleaner graph than the one on disk.
        """
        counts: dict[str, int] = {}
        for edge in self._all_edges():
            key = schema_version_of(edge.metadata) or ""
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    def edges_by_schema_version(self, version: Optional[str]) -> list[Edge]:
        """Edges stamped with *version*; ``None`` selects the unstamped ones."""
        return [e for e in self._all_edges() if schema_version_of(e.metadata) == version]

    def stale_schema_edges(self, *, current: Optional[str] = None) -> list[Edge]:
        """Edges whose stamp is not *current* (default: the live schema id).

        Includes unstamped edges — they are the oldest generation of all.
        This is the "distinguishable" half of schema versioning made
        answerable: before this, an edge extracted under a narrower
        vocabulary was indistinguishable from one extracted today.
        """
        from .graph_schema import current_version

        target = current if current is not None else current_version()
        return [e for e in self._all_edges() if schema_version_of(e.metadata) != target]

    def stale_schema_source_blocks(self, *, current: Optional[str] = None) -> list[str]:
        """Lex-sorted, de-duplicated source blocks behind the stale edges.

        The "re-extractable" half: this is the corpus slice a re-extraction
        run has to cover to bring the graph up to the live schema, and it
        is derived from the graph rather than guessed.
        """
        return sorted({e.source_block_id for e in self.stale_schema_edges(current=current)})

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> GraphStats:
        with self._lock:
            entity_count = self._conn.execute("SELECT COUNT(*) AS c FROM entities").fetchone()["c"]
            edge_count = self._conn.execute("SELECT COUNT(*) AS c FROM edges").fetchone()["c"]
            rows = self._conn.execute("SELECT predicate, COUNT(*) AS c FROM edges GROUP BY predicate").fetchall()
            pred_counts = {r["predicate"]: r["c"] for r in rows}
            # Orphans: entities that do not appear as subject or object.
            orphan_row = self._conn.execute(
                """
                SELECT COUNT(*) AS c FROM entities e
                WHERE NOT EXISTS (
                    SELECT 1 FROM edges WHERE subject = e.id OR object = e.id
                )
                """
            ).fetchone()
        return GraphStats(
            entities=entity_count,
            edges=edge_count,
            predicates=pred_counts,
            orphan_entities=orphan_row["c"],
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "KnowledgeGraph":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


__all__ = [
    "Predicate",
    "Edge",
    "EdgeProposal",
    "EntityMergeProposal",
    "EntityMergeError",
    "EntityRegistry",
    "KnowledgeGraph",
    "GraphStats",
    "Corroboration",
    "TYPED_RELATIONS",
    "TYPED_RELATION_VALUES",
    "is_typed_relation",
    "default_db_path",
    "PROPOSAL_STAGED",
    "PROPOSAL_APPLIED",
    "PROPOSAL_REJECTED",
    "MERGE_REVERSED",
    "EDGE_ORIGIN_HITL_APPROVED",
    "EDGE_ORIGIN_DIRECT_ADMIN",
    "edge_id",
    "stamp_schema_version",
    "schema_version_of",
]
