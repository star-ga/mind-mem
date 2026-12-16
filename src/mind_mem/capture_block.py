# Copyright 2026 STARGA, Inc.
"""The governed block form of one captured signal, and what landing signals reports.

Split out of :mod:`mind_mem.capture`, which re-exports every name here.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from typing import Any

from .block_provenance import PROVENANCE_FIELDS, clean_provenance_value
from .derivation_closure import DERIVED_FROM_FIELD, current_derivation
from .enums import INITIAL_STATUS, IngestTier


@dataclass(frozen=True)
class SignalLanding:
    """What one landing call did, so a caller can say so and a retry can be told apart.

    ``landed`` holds the stored blocks (``_id``, ``ContentHash``); ``duplicates``
    holds ``(content_hash, id of the record that already holds it)`` for every
    signal skipped because the same content is already stored; ``digests`` maps
    each landed id to the digest of the record read back from the store.
    """

    landed: tuple[dict[str, Any], ...] = ()
    duplicates: tuple[tuple[str, str], ...] = ()
    digests: tuple[tuple[str, str], ...] = ()


def _signal_status() -> str:
    """The one status a captured signal may carry.

    Read off :data:`~mind_mem.enums.INITIAL_STATUS` rather than spelled as
    a literal, for the same reason ``intel_scan._finding_status`` is: the
    tier table is the only place a status is decided, and
    :func:`~mind_mem.admission.require_admission` refuses an
    ``AUTO_CAPTURE`` receipt carrying anything else — so a literal here
    would be a second definition free to drift, and its only possible
    destination is a refused write.
    """
    status = INITIAL_STATUS[IngestTier.AUTO_CAPTURE]
    if status is None:  # pragma: no cover — pinned by test_capture_governed_signals
        raise RuntimeError("IngestTier.AUTO_CAPTURE has no INITIAL_STATUS row; captured signals cannot be stamped")
    return status.value


def _one_line(value: str) -> str:
    """Flatten a value onto the single line its field occupies.

    ``mcp/tools/governance._recent_statements`` compares a candidate
    proposal against the stored ``Excerpt``, and its docstring pins the
    stored form as "truncated to 500 chars with newlines collapsed" — so
    this collapsing is part of that reader's contract, not cosmetics.
    Escaping a value so it cannot break out of its block is a separate
    job, and belongs to ``block_store._neutralise_value``, which every
    write through the store passes through.
    """
    return value.replace("\n", " ").replace("\r", "")


def _signal_block(sig: dict, sig_id: str, date_str: str) -> dict[str, Any]:
    """The governed block form of one captured signal.

    Built entirely before any scope opens and before any byte lands, so a
    value this refuses — ``clean_provenance_value`` raises on a
    vocabulary-bound field — aborts the batch with nothing written. That
    ordering used to be a separate pre-validation loop above the file
    open; it is now a property of building the blocks first.
    """
    block: dict[str, Any] = {
        "_id": sig_id,
        "Date": date_str,
        # Full UTC instant beside the day. ``Date:`` is day-granular, so a
        # reader can only place the block at 00:00 of its day, which makes
        # it look up to 24h older than it is — the recency window in
        # mcp/tools/governance.py then has an effective retention of
        # (24h - time-of-day of the write) and silently under-fires.
        "Captured": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "Type": f"auto-capture-{sig['type']}",
        "Source": f"memory/{date_str}.md:{sig['line']}",
        "Confidence": sig.get("confidence", "medium"),
        "Priority": sig.get("priority", "P2"),
        "Status": _signal_status(),
        "Excerpt": _one_line(str(sig["text"])[:500]),
    }
    if sig.get("content_hash"):
        block["ContentHash"] = sig["content_hash"]

    structure = sig.get("structure") or {}
    if structure.get("subject"):
        block["Subject"] = _one_line(str(structure["subject"]))
    if structure.get("object"):
        block["Object"] = _one_line(str(structure["object"]))
    if structure.get("tags"):
        block["Tags"] = ", ".join(str(tag) for tag in structure["tags"])
    if structure.get("rationale"):
        block["Rationale"] = _one_line(str(structure["rationale"]))

    # Provenance fields (Group E + T-001 ContentSource) — optional, written
    # only when the caller attached them (e.g. propose_update).
    provenance = sig.get("provenance") or {}
    for prov_param, prov_field in PROVENANCE_FIELDS.items():
        prov_val = provenance.get(prov_param)
        if not prov_val:
            continue
        prov_clean = clean_provenance_value(prov_param, str(prov_val))
        if prov_clean:
            block[prov_field] = prov_clean

    sources = tuple(dict.fromkeys((*current_derivation(), *(str(item) for item in sig.get("derived_from") or ()))))
    if sources:  # a derivation producer is landing this signal: it names every source, in the governed write itself
        block[DERIVED_FROM_FIELD] = ", ".join(sources)

    prefix = "D-" if sig["type"] == "decision" else "T-"
    block["Action"] = f"Review and formalize as {prefix} block if warranted"
    if sig["type"] == "relation":  # a staged graph edge: the proposal sink stamps its proposer
        from .proposal_sink import stamped_signal_block

        return stamped_signal_block(block)
    return block


def landing_reply(landing: SignalLanding) -> dict[str, Any]:
    """Reply fields that name the record: its id and hash, or the earlier record that already holds the content."""
    if landing.landed:
        block = landing.landed[0]
        block_id = str(block["_id"])
        digest = dict(landing.digests).get(block_id, "")
        return {"block_id": block_id, "content_hash": str(block.get("ContentHash", "")), "verified": bool(digest), "record_digest": digest}
    if landing.duplicates:
        content_hash, block_id = landing.duplicates[0]
        reply: dict[str, Any] = {"status": "duplicate", "duplicate": True, "content_hash": content_hash}
        if block_id:
            reply["block_id"] = block_id
        return reply
    return {}
