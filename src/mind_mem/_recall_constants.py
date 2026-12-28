"""Recall engine constants — search fields, BM25 params, regex patterns, limits."""

from __future__ import annotations

import re

from .corpus_registry import CORPUS_FILE_MAP

__all__ = [
    "SEARCH_FIELDS",
    "SIG_FIELDS",
    "CORPUS_FILES",
    "BM25_K1",
    "BM25_B",
    "FIELD_WEIGHTS",
    "_STOPWORDS",
    "_IRREGULAR_LEMMA",
    "GRAPH_BOOST_FACTOR",
    "_BLOCK_ID_RE",
    "MAX_BLOCKS_PER_QUERY",
    "MAX_GRAPH_NEIGHBORS_PER_HOP",
    "MAX_RERANK_CANDIDATES",
    "_VALID_RECALL_KEYS",
    # Scoring boost/penalty factors
    "STATUS_BOOST_ACTIVE",
    "STATUS_BOOST_WIP",
    "PRIORITY_BOOST",
    "ENTITY_BOOST_PER_HIT",
    "MAX_ENTITY_HITS",
    "ADVERSARIAL_NEGATION_BOOST",
    "BIGRAM_BOOST_PER_MATCH",
    "CHUNK_BLEND_BEST",
    "CHUNK_BLEND_FULL",
    "HARD_NEGATIVE_PENALTY",
    "VALIDITY_GATE_THRESHOLD",
    "VALIDITY_DEMOTION",
    "VALIDITY_STATUS_WIP",
    "VALIDITY_STATUS_DEAD",
    "LIFECYCLE_RETENTION",
    "PRF_WEIGHT_DEFAULT",
    "PRF_WEIGHT_MULTIHOP",
    "RM3_BLEND_WEIGHT",
    "BRIDGE_SCORE_WEIGHT",
    "INTENT_DEMAND",
    "DEFAULT_INTENT_DEMAND",
    "SUFFICIENCY_STARVED_THRESHOLD",
    # Month name mapping
    "MONTH_NAMES",
    "MONTH_TOKEN_SET",
]

# Fields to index for search (in priority order)
SEARCH_FIELDS = [
    "Statement",
    "Title",
    "Summary",
    "Description",
    "Context",
    "Rationale",
    "Tags",
    "Keywords",
    "Name",
    "Purpose",
    "RootCause",
    "Fix",
    "Prevention",
    "ProposedFix",
    "Sources",  # Provenance links emitted by fact extractor (e.g. "DIA-D1-3")
]

# Fields from ConstraintSignatures
SIG_FIELDS = ["subject", "predicate", "object", "domain"]

# Files to scan — DERIVED, never declared here.
#
# ``corpus_registry.CORPUS_TABLE`` is the one corpus definition; this is its
# recall/index projection (label → workspace-relative path, in table order).
# It was a literal, and it disagreed with the two other tables that also
# claimed to say what "the corpus" is: the store's ``CORPUS_DIRS`` walk could
# not see the four ``memory/`` files listed here, so recall served blocks
# ``get_by_id`` swore did not exist and no HTTP door could delete. A corpus
# registered here and nowhere else is now unrepresentable.
#
# The label is written onto every block as ``_source_label`` and is branched
# on downstream (``storage._iter_markdown_active_blocks`` applies the #429
# pending-signal rule to ``signals``), so labels and their order are API.
CORPUS_FILES = CORPUS_FILE_MAP

# BM25 parameters
BM25_K1 = 1.2  # Term frequency saturation
BM25_B = 0.75  # Document length normalization

# Weight multipliers per field for BM25F scoring.
# Higher weight = terms in this field contribute more to the score.
FIELD_WEIGHTS = {
    "Statement": 3.0,
    "Title": 2.5,
    "Name": 2.0,
    "Summary": 1.5,
    "Description": 1.2,
    "Purpose": 1.2,
    "RootCause": 1.2,
    "Fix": 1.2,
    "Prevention": 1.0,
    "Tags": 0.8,
    "Keywords": 0.8,
    "Context": 0.5,
    "Rationale": 0.5,
    "ProposedFix": 0.5,
    "History": 0.3,
}


_STOPWORDS = frozenset(
    {
        "a",
        "i",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "can",
        "could",
        "must",
        "and",
        "but",
        "or",
        "nor",
        "not",
        "so",
        "yet",
        "for",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "with",
        "from",
        "as",
        "into",
        "about",
        "between",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "up",
        "down",
        "out",
        "off",
        "over",
        "under",
        "again",
        "further",
        "then",
        "once",
        "here",
        "there",
        "when",
        "where",
        "why",
        "how",
        "all",
        "each",
        "every",
        "both",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "no",
        "only",
        "own",
        "same",
        "than",
        "too",
        "very",
        "just",
        "because",
        "if",
        "while",
        "that",
        "this",
        "it",
        "its",
        "we",
        "they",
        "them",
        "their",
        "he",
        "she",
        "his",
        "her",
    }
)


# ---------------------------------------------------------------------------
# Irregular verb lemmatization — maps irregular past tenses to base form
# ---------------------------------------------------------------------------

_IRREGULAR_LEMMA = {
    # go
    "went": "go",
    "gone": "go",
    # get
    "got": "get",
    "gotten": "get",
    # meet
    "met": "meet",
    # eat
    "ate": "eat",
    "eaten": "eat",
    # give
    "gave": "give",
    "given": "give",
    # take
    "took": "take",
    "taken": "take",
    # come
    "came": "come",
    # see
    "saw": "see",
    "seen": "see",
    # know
    "knew": "know",
    "known": "know",
    # think
    "thought": "think",
    # buy
    "bought": "buy",
    # bring
    "brought": "bring",
    # drive
    "drove": "drive",
    "driven": "drive",
    # write
    "wrote": "write",
    "written": "write",
    # break
    "broke": "break",
    "broken": "break",
    # speak
    "spoke": "speak",
    "spoken": "speak",
    # sing
    "sang": "sing",
    "sung": "sing",
    # run
    "ran": "run",
    # begin
    "began": "begin",
    "begun": "begin",
    # fall
    "fell": "fall",
    "fallen": "fall",
    # tell
    "told": "tell",
    # find
    "found": "find",
    # make
    "made": "make",
    # say
    "said": "say",
    # lose
    "lost": "lose",
    # win
    "won": "win",
    # sit
    "sat": "sit",
    # stand
    "stood": "stand",
    # leave
    "left": "leave",
    # build
    "built": "build",
    # send
    "sent": "send",
    # spend
    "spent": "spend",
    # catch
    "caught": "catch",
    # teach
    "taught": "teach",
    # feel
    "felt": "feel",
    # keep
    "kept": "keep",
    # sleep
    "slept": "sleep",
    # pay
    "paid": "pay",
    # lend
    "lent": "lend",
    # choose
    "chose": "choose",
    "chosen": "choose",
    # grow
    "grew": "grow",
    "grown": "grow",
    # throw
    "threw": "throw",
    "thrown": "throw",
    # fly
    "flew": "fly",
    "flown": "fly",
    # draw
    "drew": "draw",
    "drawn": "draw",
    # wear
    "wore": "wear",
    "worn": "wear",
    # ride
    "rode": "ride",
    "ridden": "ride",
    # hide
    "hid": "hide",
    "hidden": "hide",
    # hang
    "hung": "hang",
    # hold
    "held": "hold",
    # lead
    "led": "lead",
    # fight
    "fought": "fight",
    # sell
    "sold": "sell",
    # swim
    "swam": "swim",
    "swum": "swim",
    # drink
    "drank": "drink",
    "drunk": "drink",
}


#: Declared generic block-id kinds. Each entry is a regex fragment for one
#: kind of block identifier. :data:`_BLOCK_ID_RE` is built from this table,
#: so adding a kind here is the single declaration point. The fragments are
#: order-independent alternatives; any match is a block id mention.
_BLOCK_ID_KINDS: tuple[str, ...] = (
    r"D-\d{8}-\d{3}",  # decision records
    r"T-\d{8}-\d{3}",  # task records
    r"PRJ-\d{3}",  # project entities
    r"PER-\d{3}",  # person entities
    r"TOOL-\d{3}",  # tool entities
    r"INC-\d{3}",  # incident entities
    r"C-\d{8}-\d{3}",  # contradiction records
    r"SIG-\d{8}-\d{3}",  # signal records
    r"P-\d{8}-\d{3}",  # proposal records
    r"DIA-[A-Za-z0-9]+-\d+",  # dialogue turns: PREFIX-SESSION-INDEX
    r"FACT-\d{3,}",  # extracted fact cards
)

# Regex matching any block ID pattern (D-..., T-..., PRJ-..., DIA-..., FACT-..., etc.)
_BLOCK_ID_RE = re.compile(r"\b(" + "|".join(_BLOCK_ID_KINDS) + r")\b")

# Graph neighbor boost factor: a neighbor gets this fraction of the referencing block's score
GRAPH_BOOST_FACTOR = 0.4

# Cap neighbors per hop to prevent blowup on dense graphs (recommendation)
MAX_GRAPH_NEIGHBORS_PER_HOP = 50

# Maximum rerank candidates to prevent latency spikes (#9)
MAX_RERANK_CANDIDATES = 200

# Maximum blocks to process in a single recall query (#15)
MAX_BLOCKS_PER_QUERY = 50000

# --- Scoring boost/penalty factors (named to avoid magic numbers) ---

# Status boosts: active blocks are more relevant than archived ones
STATUS_BOOST_ACTIVE = 1.2
STATUS_BOOST_WIP = 1.1  # todo, doing

# Priority boost for high-urgency blocks (P0/P1)
PRIORITY_BOOST = 1.1

# Entity overlap: per-entity relevance multiplier (capped at 3 entities)
ENTITY_BOOST_PER_HIT = 0.15
MAX_ENTITY_HITS = 3

# Adversarial negation boost: reward blocks containing negated facts
ADVERSARIAL_NEGATION_BOOST = 1.2

# Bigram phrase match boost: per-matching-bigram multiplier
BIGRAM_BOOST_PER_MATCH = 0.25

# Chunk blending: when a sub-chunk outscores the full block, blend
CHUNK_BLEND_BEST = 0.6  # weight for best chunk
CHUNK_BLEND_FULL = 0.4  # weight for full-block score

# Hard negative penalty: demote blocks flagged as misleading
HARD_NEGATIVE_PENALTY = 0.7

# Validity gate (Phase 2, flag-gated): deterministic corroboration/status/
# contradiction/staleness composite score. Fires (demotes, never drops)
# when the composite falls below the threshold. See validity_gate.py.
VALIDITY_GATE_THRESHOLD = 0.8  # fires iff V < 0.8
VALIDITY_DEMOTION = 0.5

# Validity gate status vocab (c2 criterion). Deliberately distinct from
# block_maturity._status_component's vocab, which scores missing/unknown
# status as 0.0 — a *gate* must not punish absent metadata, so anything
# outside these two sets (including missing/unknown) defaults to 1.0.
VALIDITY_STATUS_WIP = frozenset({"wip", "in-progress", "in_progress"})
VALIDITY_STATUS_DEAD = frozenset({"deprecated", "archived", "rejected", "superseded"})
#: A block with one of these is in no way what is decided today.
_REPLACED_STATUSES = VALIDITY_STATUS_DEAD | {"revoked"}

# Feedback-quality credit (Group I, flag-gated): lifecycle retention
# weights for the `retained` component. Missing/unknown lifecycle is
# neutral (1.0) — same absence-is-neutral rule as the validity gate.
LIFECYCLE_RETENTION = {"durable": 1.0, "generated": 0.75, "ephemeral": 0.5}

# Recall-sufficiency (Group I item 2): expected on-task durable-context
# demand per IntentRouter class. Point lookups need one good hit;
# corroborated facts two; causal/procedural chains three; comparisons,
# timelines, and enumerations progressively more. Unknown/unrouted -> 2.0.
INTENT_DEMAND: dict[str, float] = {
    "ENTITY": 1.0,
    "WHEN": 1.0,
    "WHAT": 2.0,
    "VERIFY": 2.0,
    "WHY": 3.0,
    "HOW": 3.0,
    "COMPARE": 4.0,
    "TRACE": 5.0,
    "LIST": 6.0,
}
DEFAULT_INTENT_DEMAND = 2.0
SUFFICIENCY_STARVED_THRESHOLD = 0.5  # diagnostics starved_rate cutoff

# Pseudo-relevance feedback (PRF) blending weight
PRF_WEIGHT_DEFAULT = 0.4
PRF_WEIGHT_MULTIHOP = 0.25  # lower for multi-hop to avoid query drift

# RM3 expansion blending weight
RM3_BLEND_WEIGHT = 0.4

# Bridge (chain-of-retrieval) score blend — second-hop is supplementary
BRIDGE_SCORE_WEIGHT = 0.3


# ---------------------------------------------------------------------------
# Canonical month name -> number mapping (used across recall subsystem)
# ---------------------------------------------------------------------------

MONTH_NAMES: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

MONTH_TOKEN_SET: frozenset[str] = frozenset(MONTH_NAMES.keys())

_VALID_RECALL_KEYS = frozenset(
    {
        # Narrows query expansion; see _recall_detection.resolve_expand_mode.
        "expand_query",
        "backend",
        "limit",
        "bm25_k1",
        "bm25_b",
        "recency_weight",
        "top_k",
        "rm3",
        "cross_encoder",
        "graph_boost",
        "pinecone_index",
        "pinecone_environment",
        "pinecone_namespace",
        "qdrant_url",
        "qdrant_collection",
        "embedding_model",
        "retrieve_wide_k",
        "rerank",
        "active_only",
        "temporal_hard_filter",
        "llm_rerank",
        "llm_rerank_url",
        "llm_rerank_model",
        "llm_rerank_weight",
        "chunk_overlap",
        "max_chunk_tokens",
        "knee_cutoff",
        "min_score",
        "dedup",
        "validity_gate",
        # Computed abstention (mind_mem.recall_abstention): read by the serving
        # doors, never by the ranking. Listed so a workspace that opts in does
        # not log ``unknown_recall_config_keys`` on every recall.
        "abstention",
        "feedback_credit",
        "namespace_properties",
        # Vector / hybrid recall keys (Postgres pgvector + RRF path). These
        # are consumed by PostgresRecallBackend / VectorBackend / the pgvector
        # hybrid_search; previously they lived only in recall_vector's own
        # allowlist, so a `recall` block authored against the hybrid backend
        # spuriously logged `unknown_recall_config_keys` and the loader fell
        # back to BM25-only. See _recall_core.PostgresRecallBackend.search.
        "rrf_k",
        "bm25_weight",
        "vector_weight",
        "vector_enabled",
        "vector_device",
        "vector_model",
        "dimension",
        "index_path",
        "sqlite_vec_db",
        "llama_cpp_url",
        "ollama_url",
        "strict_hybrid",
        "query_expansion",
        "rerank_depth",
        "retrieval",
        "onnx_backend",
        "provider",
        "model",
        "ollama_embed_model",
        "postgres",
        # Fail-fast bounds for the embedding / vector legs so recall never
        # blocks when the embedder (ollama / llama.cpp) is cold or down.
        "embed_timeout_seconds",
        "vector_deadline_seconds",
        # GUARDRAIL blocks: {"enabled": bool, "max_surfaced": int,
        # "sources": [paths]}. Read by guardrails.GuardrailPolicy.
        "guardrails",
        # TASK-FRAME / DEAD-END blocks: {"enabled": bool,
        # "max_warnings": int, "frame_sources": [paths],
        # "dead_end_sources": [paths]}. Read by task_frames.FramePolicy.
        "frames",
        # Build the FTS5 index on first recall when absent (default FALSE).
        # Read by hybrid_recall.HybridBackend; see sqlite_index.ensure_index
        # for why turning it on changes which leg serves, and therefore rank.
        "auto_build_index",
    }
)
