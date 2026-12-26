#!/usr/bin/env python3
"""mind-mem Contradiction Detector — Surface conflicts at the governance gate.

At review time, runs proposal text against committed corpus using the existing
retrieval pipeline (BM25 + optional vector) to find semantically similar
memories. When high-similarity-but-conflicting entries exist, flags them
for the reviewer alongside the proposal.

Usage (library):
    from .contradiction_detector import detect_contradictions
    conflicts = detect_contradictions(workspace, proposal)
    # → List of {block_id, similarity, content_excerpt, conflict_type}

Usage (CLI):
    python3 -m mind_mem.contradiction_detector P-20260227-001 /path/to/workspace

Integrates with approve_apply flow via check_proposal_contradictions().

Related: #429 (corpus isolation), #432 (this feature)
"""

from __future__ import annotations

import json
import os
import re

from .apply_text_ops import op_text
from .block_parser import parse_blocks
from .fact_slots import changed_fact
from .file_share import read_text
from .granularity_align import _marked_superseded
from .observability import get_logger, metrics
from .path_redact import config_number
from .storage.corpus_files import pass_refusal, start_reader

_log = get_logger("contradiction_detector")

# --------------------------------------------------------------------------- Configuration
# ---------------------------------------------------------------------------

# Maximum characters for extracted text (guards against unbounded input).
_MAX_TEXT_LENGTH = 10_000

# Default similarity threshold for flagging potential conflicts. Lower = more flags (false positives cheap), higher = fewer.
DEFAULT_SIMILARITY_THRESHOLD = 0.7

# Maximum number of similar blocks to retrieve for comparison.
DEFAULT_TOP_K = 10

# Files that contain committed corpus (not proposed/).
COMMITTED_CORPUS_FILES = [
    "decisions/DECISIONS.md",
    "tasks/TASKS.md",
    "entities/ENTITIES.md",
    "memory/MEMORY.md",
    "MEMORY.md",
    "AGENTS.md",
]

# Block statuses that indicate committed (active) knowledge.
COMMITTED_STATUSES = {"active", "in_progress", "monitoring", "completed"}


# --------------------------------------------------------------------------- Text extraction helpers
# ---------------------------------------------------------------------------


def _extract_proposal_text(proposal: dict) -> str:
    """Extract searchable text from a proposal block.

    Combines title, description, evidence, and op patches into a single
    text for retrieval queries.
    """
    parts = []

    # Title / summary
    for field in ("Statement", "Title", "Summary", "Description", "Rationale"):
        val = proposal.get(field)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())

    # Evidence (list or string)
    evidence = proposal.get("Evidence", [])
    if isinstance(evidence, str):
        evidence = [evidence]
    for e in evidence:
        if isinstance(e, str) and e.strip():
            parts.append(e.strip())

    # Op patches (the actual content being proposed)
    for op in proposal.get("Ops", []):
        patch = op.get("patch", "")
        if isinstance(patch, str) and patch.strip():
            parts.append(patch.strip())
        value = op.get("value", "")
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())

    return " ".join(parts)[:_MAX_TEXT_LENGTH]


#: Ops whose patch is the block the proposal would commit.
_BLOCK_PAYLOAD_OPS = frozenset({"append_block", "insert_after_block", "supersede_decision"})


def _payload_blocks(proposal: dict) -> list[dict]:
    """Blocks carried in the proposal's op patches (what an apply would write)."""
    blocks: list[dict] = []
    ops = proposal.get("Ops", [])
    if not isinstance(ops, list):
        return blocks
    for op in ops:
        if not isinstance(op, dict) or op.get("op") not in _BLOCK_PAYLOAD_OPS:
            continue
        patch = op_text(op)
        if not isinstance(patch, str) or not patch.strip():
            continue
        try:
            blocks.extend(parse_blocks(patch))
        except Exception as exc:  # a malformed patch falls back to the raw-text path
            _log.debug("proposal_patch_parse_failed", error=str(exc))
    return blocks


#: The fields of a record that state something: a new value of one of them is a claim of its own.
_CLAIM_FIELDS = ("Statement", "Title", "Summary", "Description", "Rationale", "Decision", "Content", "Action", "Details")


def _proposal_texts(proposal: dict) -> list[tuple[str, str, frozenset[str]]]:
    """``(text, claim, replaced)`` for each comparison. A proposal that carries no whole record is compared as a whole too."""
    claims = [(claim, claim, replaced) for claim, replaced in _proposal_claims(proposal).items()]
    if proposal.get("Statement") or any(block.get("Statement") for block in _payload_blocks(proposal)):
        return claims
    whole = _extract_proposal_text(proposal)
    every = frozenset().union(_superseded_targets(proposal), *(replaced for _text, _claim, replaced in claims))
    return [*claims, (whole, _statement(proposal, whole), every)]


def _proposal_claims(proposal: dict) -> dict[str, frozenset[str]]:
    """Each text that the proposal would commit, on its own, with the ids whose text it replaces; empty when it carries none.

    A proposal from ``propose_update`` states it directly; a staged proposal
    carries it inside the op patch, beside field labels (``Date:``,
    ``Status:``, ``Sources:``) that are not part of the claim. Reading the
    patch's ``Statement`` is what makes propose time and apply time compare
    the same text and reach the same verdict. No text stands for another: a
    long record beside a short one, or a field of the proposal that no op
    writes, does not hide what lands. A changed field replaces the text of its
    own target only: it resolves no conflict of another record beside it.
    """
    retired = _superseded_targets(proposal)
    said = [(proposal.get("Statement"), retired), *((block.get("Statement"), retired) for block in _payload_blocks(proposal))]
    ops = proposal.get("Ops", [])
    for op in ops if isinstance(ops, list) else []:
        if isinstance(op, dict) and op.get("op") == "update_field" and op.get("field") in _CLAIM_FIELDS:
            said.append((op.get("value"), frozenset({str(op.get("target"))})))
        elif isinstance(op, dict) and op.get("op") == "replace_range":
            said.append((op.get("patch"), frozenset({str(op.get("target"))})))
    claims: dict[str, frozenset[str]] = {}
    for text, replaced in said:
        if isinstance(text, str) and text.strip():
            claim = text.strip()[:_MAX_TEXT_LENGTH]
            claims[claim] = claims.get(claim, replaced) & replaced  # one text from two ops: only what both replace
    return claims


def _superseded_targets(proposal: dict) -> frozenset[str]:
    """Block ids this proposal retires: a conflict with them is the one it resolves."""
    ops = proposal.get("Ops", [])
    if not isinstance(ops, list):
        return frozenset()
    return frozenset(str(op["target"]) for op in ops if isinstance(op, dict) and op.get("op") == "supersede_decision" and op.get("target"))


def _resolve_supersede(entry: dict, resolved: frozenset[str]) -> dict:
    """Downgrade a contradiction with a block this proposal retires.

    The conflict with the retired value is exactly what a
    ``supersede_decision`` resolves; counting it would block every
    correction at the apply gate. It stays in the report, as a refinement
    marked ``resolved_by_supersede``, so the reviewer still sees what the
    apply replaces.
    """
    if entry["block_id"] in resolved and entry["conflict_type"] == "contradiction":
        return {**entry, "conflict_type": "refinement", "resolved_by_supersede": True}
    return entry


def _is_committed_status(status: object) -> bool:
    """True for a live status, or for a block that states none (legacy corpus)."""
    if not isinstance(status, str) or not status.strip():
        return True
    return status.strip().lower() in COMMITTED_STATUSES


def _extract_block_text(block: dict) -> str:
    """Extract searchable text from a committed block."""
    parts = []
    for field in ("Statement", "Title", "Summary", "Description", "Rationale", "Decision", "Content", "Action", "Details"):
        val = block.get(field)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())

    # Include list fields
    for field in ("Evidence", "Constraints", "Implications"):
        val = block.get(field, [])
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    parts.append(item.strip())

    return " ".join(parts)[:_MAX_TEXT_LENGTH]


# ---------------------------------------------------------------------------
# Similarity computation (zero-dep fallback)
# ---------------------------------------------------------------------------


_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?")


def _words(text: str) -> list[str]:
    """Unicode word tokens, case-folded; CJK ideographs one per token (they carry no spaces)."""
    from .fact_slots import _cjk_spaced

    return _WORD_RE.findall(_cjk_spaced(text).casefold())


def _tokenize(text: str) -> set[str]:
    """Simple word tokenization with lowering and dedup."""
    return set(_words(text))


def _jaccard_similarity(text_a: str, text_b: str) -> float:
    """Jaccard similarity between two text strings.

    Fast, zero-dependency fallback when vector search is unavailable.
    """
    tokens_a = _tokenize(text_a)
    tokens_b = _tokenize(text_b)
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union)


def _tfidf_cosine_similarity(text_a: str, text_b: str) -> float:
    """TF-based cosine similarity between two text strings.

    Better than Jaccard for longer texts — accounts for term frequency.
    Zero external dependencies.
    """
    import math
    from collections import Counter

    tokens_a = _words(text_a)
    tokens_b = _words(text_b)

    if not tokens_a or not tokens_b:
        return 0.0

    freq_a = Counter(tokens_a)
    freq_b = Counter(tokens_b)

    # All unique terms
    all_terms = set(freq_a.keys()) | set(freq_b.keys())

    # Dot product and magnitudes
    dot = sum(freq_a.get(t, 0) * freq_b.get(t, 0) for t in all_terms)
    mag_a = math.sqrt(sum(v * v for v in freq_a.values()))
    mag_b = math.sqrt(sum(v * v for v in freq_b.values()))

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return dot / (mag_a * mag_b)


# ---------------------------------------------------------------------------
# Conflict classification
# ---------------------------------------------------------------------------


#: Below the flag threshold a pair is still a candidate when it is a changed
#: fact: a correction rewrites the very slot that carries the meaning.
_CHANGED_FACT_MIN_SIMILARITY = 0.3


def _statement(block: dict, fallback: str) -> str:
    """The claim itself; who/when slots are read from it, never from a rationale."""
    for key in ("Statement", "excerpt"):
        val = block.get(key)
        if isinstance(val, str) and val.strip():
            return val[:_MAX_TEXT_LENGTH]  # the bound of the proposal claim it is compared with
    return fallback


def _same_subject(proposal_text: str, existing_text: str, reversal: tuple[str, ...] = ()) -> bool:
    """False when the statements differ only in who or what they are about.

    Set aside the reversal words ("enable"/"disable"); if every remaining word
    that appears in only one statement is a capitalised name on both sides
    ("Ilona" vs "Bob"), the two are separate facts about different subjects,
    not a reversal. Any other difference keeps the older keyword rules.
    """
    from .fact_slots import _raw_tokens

    def words(text: str) -> dict[str, bool]:
        out: dict[str, bool] = {}
        for tok in _raw_tokens(text):
            if tok.isalpha():
                key = tok.casefold()
                out[key] = out.get(key, False) or tok[:1].isupper()
        return out

    skip = {w.casefold() for w in reversal}
    wa, wb = words(proposal_text), words(existing_text)
    only_a = [w for w in wa if w not in wb and not any(w.startswith(r) for r in skip)]
    only_b = [w for w in wb if w not in wa and not any(w.startswith(r) for r in skip)]
    names_only = bool(only_a) and bool(only_b) and all(wa[w] for w in only_a) and all(wb[w] for w in only_b)
    return not names_only


def _classify_conflict(proposal_text: str, existing_text: str, similarity: float, *, changed: bool | None = None) -> str:
    """Classify the type of relationship between a proposal and an existing block.

    Returns one of:
        "contradiction" — Statements appear to conflict
        "refinement"    — Proposal refines/extends existing knowledge
        "duplicate"     — Near-identical content
        "related"       — Similar topic but no clear conflict
    """
    # A restatement about the same people with a different day, time or zone
    # is a changed fact, however similar the wording: "Tuesday" -> "Thursday"
    # changes one token and used to read as a duplicate. Checked first.
    if changed is None:
        changed = changed_fact(proposal_text, existing_text)
    if similarity > _CHANGED_FACT_MIN_SIMILARITY and changed:
        return "contradiction"

    # Very high similarity suggests duplicate or refinement
    if similarity > 0.9:
        return "duplicate"

    # Check for negation patterns that suggest contradiction
    negation_patterns = [
        r"\bnot\b",
        r"\bnever\b",
        r"\bdon't\b",
        r"\bdoesn't\b",
        r"\bshouldn't\b",
        r"\bwon't\b",
        r"\bcannot\b",
        r"\bcan't\b",
        r"\bdisable\b",
        r"\bremove\b",
        r"\bdelete\b",
        r"\bdeprecate\b",
        r"\brevert\b",
        r"\bundo\b",
        r"\broll\s*back\b",
        r"\binstead\b",
        r"\breplace\b",
    ]

    proposal_lower = proposal_text.lower()
    existing_lower = existing_text.lower()

    # Count negation signals in each
    proposal_negations = sum(1 for p in negation_patterns if re.search(p, proposal_lower))
    existing_negations = sum(1 for p in negation_patterns if re.search(p, existing_lower))

    # If one has significantly more negation language than the other,
    # and they're discussing the same topic (high similarity), likely a contradiction
    negation_diff = abs(proposal_negations - existing_negations)
    if negation_diff >= 3 and similarity > 0.5 and _same_subject(proposal_text, existing_text):
        return "contradiction"

    # Check for status change patterns (e.g., "active" → "deprecated")
    status_reversal_pairs = [
        ("active", "deprecated"),
        ("enable", "disable"),
        ("allow", "deny"),
        ("accept", "reject"),
        ("start", "stop"),
        ("add", "remove"),
        ("increase", "decrease"),
        ("true", "false"),
    ]

    for word_a, word_b in status_reversal_pairs:
        a_in_proposal = bool(re.search(r"\b" + re.escape(word_a) + r"\b", proposal_lower))
        b_in_existing = bool(re.search(r"\b" + re.escape(word_b) + r"\b", existing_lower))
        b_in_proposal = bool(re.search(r"\b" + re.escape(word_b) + r"\b", proposal_lower))
        a_in_existing = bool(re.search(r"\b" + re.escape(word_a) + r"\b", existing_lower))
        if (a_in_proposal and b_in_existing) or (b_in_proposal and a_in_existing):
            # Only a reversal about the same subject: "Enable the report for Ilona"
            # vs "Disable the report for Bob" is two facts, not a contradiction.
            if similarity > 0.4 and _same_subject(proposal_text, existing_text, (word_a, word_b)):
                return "contradiction"

    # High similarity but no contradiction signals = refinement
    if similarity > 0.7:
        return "refinement"

    return "related"


# ---------------------------------------------------------------------------
# Core detection pipeline
# ---------------------------------------------------------------------------


_BLOCK_ID_RE = re.compile(r"\b[A-Z]+-[A-Za-z0-9_.-]+\b")


def _store_block(workspace: str, block_id: str) -> dict | None:
    """The full admitted block from the configured store (store-backed corpora carry no committed files)."""
    try:
        from .admissibility import admit_corpus
        from .storage import get_block_store  # the configured backend (mind-mem.json), not only markdown

        block = get_block_store(workspace).get_by_id(block_id)
        if not block:
            return None
        admitted = admit_corpus([block], workspace=workspace)
        return admitted[0] if admitted else None
    except Exception as exc:  # a store that cannot answer leaves the recall hit as the only text
        pass_refusal(exc)  # a refusal is the answer
        return None


def _superseded_ids(blocks: list[dict]) -> set[str]:
    """IDs named in any block's Supersedes field (string or list form)."""
    out: set[str] = set()
    for block in blocks:
        raw = block.get("Supersedes")
        for value in raw if isinstance(raw, list) else [raw]:
            if isinstance(value, str) and value.strip().lower() not in ("", "none", "n/a"):
                out.update(
                    t.casefold()
                    for t in re.findall(r"[A-Za-z0-9](?:[A-Za-z0-9_.-]*[A-Za-z0-9])?", value)
                    if t.casefold() not in ("none", "n/a")
                )
    return out


def _load_committed_blocks(workspace: str) -> list[dict]:
    """Load all committed (non-proposed) blocks from the workspace."""
    read = start_reader(workspace)  # the store starts first: a failed encrypted start refuses before any read
    ws = os.path.abspath(workspace)
    blocks = []

    for rel_path in COMMITTED_CORPUS_FILES:
        path = os.path.join(ws, rel_path)
        if not os.path.isfile(path):
            continue
        try:
            parsed = read(path)
            for block in parsed:
                block["_source_file"] = rel_path
                blocks.append(block)
        except Exception as e:
            _log.warning("parse_error", file=rel_path, error=str(e))

    # Admission-filtered: the conflict report echoes existing block text
    # (existing_excerpt) back to the proposer, so a quarantined or pending
    # block must be unresolvable here exactly as it is in recall.
    from .admissibility import admit_corpus

    return admit_corpus(blocks, workspace=ws)


def detect_contradictions(
    workspace: str,
    proposal: dict,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
    use_bm25: bool = True,
) -> list[dict]:
    """Detect potential contradictions between a proposal and committed corpus.

    This is the main entry point. Runs the proposal text against all committed
    blocks using text similarity (BM25 when available, TF-IDF cosine fallback).

    Args:
        workspace: Workspace root path.
        proposal: Proposal block dict (from block_parser).
        threshold: Minimum similarity to flag (default 0.7).
        top_k: Maximum similar blocks to return.
        use_bm25: Try to use BM25 recall pipeline (falls back to cosine).

    Returns:
        List of conflict dicts, sorted by similarity (descending):
        [{
            "block_id": str,
            "source_file": str,
            "similarity": float,
            "conflict_type": str,  # "contradiction", "refinement", "duplicate", "related"
            "existing_excerpt": str,
            "proposal_excerpt": str,
        }]
    """
    ws = os.path.abspath(workspace)
    # Compare each claim when the proposal carries one, wherever it carries it.
    texts = [entry for entry in _proposal_texts(proposal) if entry[0].strip()]

    if not texts:
        _log.info("empty_proposal_text", proposal_id=proposal.get("ProposalId"))
        return []

    committed_blocks = _load_committed_blocks(ws)
    worst: dict[str, dict] = {}
    checked: set[str] = set()
    for text, claim, resolved in texts:
        ranked = _bm25_recall(ws, text, top_k * 3) if use_bm25 else []
        found, seen = _conflicts_of(ws, text, claim, ranked[: top_k * 2], committed_blocks, threshold)
        checked |= seen
        for entry in (_resolve_supersede(c, resolved) for c in found):
            known = worst.get(str(entry["block_id"]))
            if known is None or _weight(entry) > _weight(known):
                worst[str(entry["block_id"])] = entry

    # A contradiction is never cut away by a more similar entry that is none.
    conflicts = sorted(worst.values(), key=_weight, reverse=True)[:top_k]
    conflicts.sort(key=lambda c: c["similarity"], reverse=True)

    metrics.inc("contradiction_checks")
    metrics.inc("contradictions_found", sum(1 for c in conflicts if c["conflict_type"] == "contradiction"))

    _log.info(
        "contradiction_check",
        proposal_id=proposal.get("ProposalId", "?"),
        candidates_checked=len(checked),
        conflicts_found=len(conflicts),
        contradictions=sum(1 for c in conflicts if c["conflict_type"] == "contradiction"),
    )

    return conflicts


def _weight(entry: dict) -> tuple[bool, float]:
    return entry["conflict_type"] == "contradiction", entry["similarity"]


def _conflicts_of(
    ws: str, proposal_text: str, proposal_claim: str, bm25_results: list[dict], committed_blocks: list[dict], threshold: float
) -> tuple[list[dict], set[str]]:
    """The conflicts of one text of a proposal with the committed blocks, and the ids it was compared with."""
    corpus_status = {b.get("_id", ""): b.get("Status", "") for b in committed_blocks}
    # A block named in another block's Supersedes field is history even when
    # its own Status was never updated: it is not a live fact to contradict.
    replaced_ids = _superseded_ids(committed_blocks)
    # Recall hits carry a truncated excerpt (300 chars); comparisons use the full admitted block.
    committed_by_id = {str(b.get("_id", "")): b for b in committed_blocks if b.get("_id")}

    # Build results: compare proposal against each candidate
    conflicts = []
    seen_ids: set[str] = set()

    # If BM25 returned results, use those as candidates (already ranked by relevance)
    if bm25_results:
        for result in bm25_results:
            block_id = result.get("_id", result.get("id", ""))
            if block_id in seen_ids:
                continue
            seen_ids.add(block_id)
            if (
                str(block_id).casefold() in replaced_ids
                or _marked_superseded(result)
                or _marked_superseded(committed_by_id.get(str(block_id), {}))
            ):
                continue
            # Superseded, archived or retracted memory is history: a proposal cannot contradict it.
            result_status = str(result.get("status") or result.get("Status") or "active").strip().lower()
            if result_status not in COMMITTED_STATUSES:
                continue

            # The same live-status rule as the direct scan below: a superseded
            # or revoked block is history, never a live contradiction. A hit
            # that does not carry its status is judged by the corpus copy.
            if not _is_committed_status(result.get("Status") or corpus_status.get(block_id, "")):
                continue

            existing_text = result.get("excerpt", result.get("text", ""))
            if not existing_text:
                existing_text = _extract_block_text(result)

            similarity = _tfidf_cosine_similarity(proposal_text, existing_text)
            # The recall hit carries a 300-char excerpt; the changed-fact comparison reads the
            # full admitted statement (a store-backed corpus without committed files keeps the hit).
            full_block = committed_by_id.get(str(block_id)) or _store_block(ws, str(block_id)) or result
            if _marked_superseded(full_block):
                continue  # the full block says it was superseded: history, not a live fact
            changed = changed_fact(proposal_claim, _statement(full_block, existing_text))
            if similarity < threshold and not (changed and similarity > _CHANGED_FACT_MIN_SIMILARITY):
                continue

            conflict_type = _classify_conflict(proposal_text, existing_text, similarity, changed=changed)
            conflicts.append(
                {
                    "block_id": block_id,
                    "source_file": result.get("_source_file", result.get("file", "unknown")),
                    "similarity": round(similarity, 4),
                    "conflict_type": conflict_type,
                    "existing_excerpt": existing_text[:300],
                    "proposal_excerpt": proposal_text[:300],
                }
            )

    # Also scan all committed blocks directly (catches things BM25 might miss)
    for block in committed_blocks:
        block_id = block.get("_id", "")
        if not block_id or block_id in seen_ids:
            continue

        # Skip non-committed blocks
        if not _is_committed_status(block.get("Status", "active")):
            continue

        seen_ids.add(block_id)
        if str(block_id).casefold() in replaced_ids or _marked_superseded(block):
            continue
        existing_text = _extract_block_text(block)
        if not existing_text.strip():
            continue

        similarity = _tfidf_cosine_similarity(proposal_text, existing_text)
        changed = changed_fact(proposal_claim, _statement(block, existing_text))
        if similarity < threshold and not (changed and similarity > _CHANGED_FACT_MIN_SIMILARITY):
            continue

        conflict_type = _classify_conflict(proposal_text, existing_text, similarity, changed=changed)
        conflicts.append(
            {
                "block_id": block_id,
                "source_file": block.get("_source_file", "unknown"),
                "similarity": round(similarity, 4),
                "conflict_type": conflict_type,
                "existing_excerpt": existing_text[:300],
                "proposal_excerpt": proposal_text[:300],
            }
        )

    return conflicts, seen_ids


def _bm25_recall(workspace: str, query: str, limit: int) -> list[dict]:
    """Try to use the BM25 recall pipeline. Returns empty list on failure."""
    try:
        from .recall import recall

        results = recall(
            workspace=workspace,
            query=query,
            limit=limit,
            active_only=False,
            graph_boost=False,
            include_pending=False,  # Exclude proposed — we only want committed
        )
        return results
    except Exception as e:
        _log.warning("bm25_recall_failed", error=str(e), hint="falling back to direct comparison")
        return []


# ---------------------------------------------------------------------------
# Integration with approve_apply
# ---------------------------------------------------------------------------


def check_proposal_contradictions(
    workspace: str,
    proposal: dict,
    threshold: float | None = None,
) -> dict:
    """Run contradiction check for a proposal at the governance gate.

    Returns a structured report suitable for inclusion in approve_apply output.

    Args:
        workspace: Workspace root path.
        proposal: Proposal block dict.
        threshold: Similarity threshold (reads from mind-mem.json if not provided).

    Returns:
        {
            "has_contradictions": bool,
            "has_conflicts": bool,  # any conflict type
            "contradiction_count": int,
            "conflicts": [...],  # full conflict list
            "summary": str,  # human-readable summary
        }
    """
    ws = os.path.abspath(workspace)

    # Read threshold from config if not provided
    if threshold is None:
        threshold = _get_config_threshold(ws)

    conflicts = detect_contradictions(ws, proposal, threshold=threshold)

    contradictions = [c for c in conflicts if c["conflict_type"] == "contradiction"]
    duplicates = [c for c in conflicts if c["conflict_type"] == "duplicate"]
    refinements = [c for c in conflicts if c["conflict_type"] == "refinement"]

    # Build human-readable summary
    summary_parts = []
    if contradictions:
        ids = ", ".join(c["block_id"] for c in contradictions)
        summary_parts.append(f"⚠️  {len(contradictions)} potential contradiction(s) with committed memory: {ids}")
    if duplicates:
        ids = ", ".join(c["block_id"] for c in duplicates)
        summary_parts.append(f"🔄 {len(duplicates)} near-duplicate(s) found: {ids}")
    if refinements:
        ids = ", ".join(c["block_id"] for c in refinements)
        summary_parts.append(f"📝 {len(refinements)} related block(s) that may be refined by this proposal: {ids}")
    if not conflicts:
        summary_parts.append("✅ No conflicts detected with committed corpus.")

    return {
        "has_contradictions": len(contradictions) > 0,
        "has_conflicts": len(conflicts) > 0,
        "contradiction_count": len(contradictions),
        "duplicate_count": len(duplicates),
        "refinement_count": len(refinements),
        "total_conflicts": len(conflicts),
        "conflicts": conflicts,
        "summary": "\n".join(summary_parts),
    }


class ContradictionSettingsError(TypeError):
    """``contradiction`` in ``mind-mem.json`` is not an object, so it does not say how the check runs."""


def contradiction_settings(workspace: str) -> dict:
    """The ``contradiction`` object of ``mind-mem.json``, or ``{}`` when it is absent. A value of another type raises."""
    config = json.loads(read_text(os.path.join(workspace, "mind-mem.json")))
    settings = config.get("contradiction", {}) if isinstance(config, dict) else {}
    if not isinstance(settings, dict):
        raise ContradictionSettingsError(f"'contradiction' must be an object, not {type(settings).__name__}")
    return settings


def _get_config_threshold(workspace: str) -> float:
    """Read contradiction threshold from mind-mem.json config."""
    try:
        threshold = config_number(contradiction_settings(workspace), "threshold", DEFAULT_SIMILARITY_THRESHOLD)
        if not (0.0 <= threshold <= 1.0):
            return DEFAULT_SIMILARITY_THRESHOLD
        return threshold
    except (FileNotFoundError, OSError):
        return DEFAULT_SIMILARITY_THRESHOLD
    except ContradictionSettingsError:
        raise
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        _log.warning("config_threshold_parse_error", error=str(exc))
        return DEFAULT_SIMILARITY_THRESHOLD


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="mind-mem Contradiction Detector")
    parser.add_argument("proposal_id", help="Proposal ID to check (e.g., P-20260227-001)")
    parser.add_argument("workspace", nargs="?", default=".", help="Workspace path")
    help_threshold = f"Similarity threshold (default: {DEFAULT_SIMILARITY_THRESHOLD})"
    parser.add_argument("--threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD, help=help_threshold)
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()
    ws = os.path.abspath(args.workspace)
    from .apply_engine import find_proposal
    from .storage.corpus_files import cli_door

    with cli_door(args.workspace):  # a failed encrypted start: ERROR, the cause and the workspace on stderr, exit 1
        proposal, source_file = find_proposal(ws, args.proposal_id)
        if not proposal:
            print(f"Proposal {args.proposal_id} not found.")
            sys.exit(1)

        report = check_proposal_contradictions(ws, proposal, threshold=args.threshold)

        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(f"\n{'=' * 60}")
            print(f"Contradiction Check: {args.proposal_id}")
            print(f"{'=' * 60}")
            print(report["summary"])
            if report["conflicts"]:
                print(f"\nDetails ({len(report['conflicts'])} conflict(s)):")
                for c in report["conflicts"]:
                    print(f"  [{c['conflict_type'].upper()}] {c['block_id']} (similarity: {c['similarity']:.2f}, file: {c['source_file']})")
                    print(f"    Existing: {c['existing_excerpt'][:120]}...")
            print()
