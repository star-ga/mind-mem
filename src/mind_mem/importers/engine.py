# Copyright 2026 STARGA, Inc.
"""Migration-import engine — foreign dump file to ``IMP-`` corpus blocks.

Design notes
------------
*Idempotency* is structural, not bolted on: a block's id is derived from
``(system, external_id, text)`` via :func:`mind_mem.capture.content_hash`,
so re-importing the same dump resolves to the same ids, the engine sees
them already present, and writes nothing. Nothing new is deduplicated
here — the optional near-duplicate collapse defers to the existing
:mod:`mind_mem.dedup` cosine layer.

*Recall* routing works because ``IMP-`` maps through
``_BLOCK_PREFIX_MAP`` to ``memory/IMPORTED.md``, which is registered in
``CORPUS_FILES`` — the same wiring ``INBOX-`` and ``MSG-`` blocks use.
Routing is not admission, though: every block this engine writes lands
**quarantined**, so recall filters it out until a governance proposal
releases it. See :mod:`mind_mem.importers.quarantine` for why bulk
ingest is one chained, ungated write plus one governed release rather
than one proposal per block.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict
from typing import Any, Iterable

from ..block_create import create_or_none
from ..block_provenance import attach_provenance
from ..capture import content_hash
from ..enums import IngestTier
from ..observability import get_logger
from ..preimage import checked_join
from ..settings_text import one_call
from ..step_owner import mark
from ..storage import _backend_name
from ..storage.corpus_files import start_reader
from ..tree_files import Skipped
from .late_record import batches_in, finish_notes, noted_run
from .okf_source import OKF_SYSTEM
from .quarantine import (
    BATCH_FIELD,
    QUARANTINE_STATUS,
    QUARANTINE_TIER,
    TIER_FIELD,
    batch_id_for,
    record_import_in_chain,
)
from .records import ImporterError, ImportParseError, ImportRecord, ImportResult

_log = get_logger("importers")

__all__ = [
    "DIRECTORY_SYSTEMS",
    "IMPORT_BLOCK_PREFIX",
    "IMPORTED_CORPUS_FILE",
    "IMPORT_BLOCK_TYPE",
    "MAX_DUMP_BYTES",
    "build_import_block",
    "chunk_config_digest",
    "verify_document_anchor",
    "load_dump",
    "load_source",
    "provenance_token",
    "run_import",
]

# Systems whose source is a DIRECTORY of markdown notes rather than a single JSON dump. Everything else goes through :func:`load_dump`.
DIRECTORY_SYSTEMS: frozenset[str] = frozenset({"agentmem", "markdown"})

IMPORT_BLOCK_PREFIX = "IMP"
IMPORTED_CORPUS_FILE = "memory/IMPORTED.md"
IMPORT_BLOCK_TYPE = "ImportedMemory"

# A dump is read fully into memory before parsing, so it is bounded.
# 64 MiB comfortably covers a realistic single-agent export while
# refusing a file that would exhaust a small runner.
MAX_DUMP_BYTES = 64 * 1024 * 1024


def provenance_token(system: str) -> str:
    """Canonical provenance marker every imported block carries."""
    return f"imported:{system}"


_CHUNK_ANCHOR_SCHEMA = "MM_CHUNK_ANCHOR_v1"
_CHUNKER_ID = "mind-mem.smart_chunker"
_CHUNKER_VERSION = "1"


def _document_chunk_config() -> Any:
    """Return the deterministic, non-LLM importer chunk configuration."""
    from ..smart_chunker import SmartChunkerConfig

    return SmartChunkerConfig(
        max_chunk_size=1500,
        soft_max_chunk_size=0,
        soft_max_boundary_score=0.5,
        min_chunk_size=100,
        overlap_sentences=1,
        preserve_code_blocks=True,
        llm_refine=False,
    )


def chunk_config_digest() -> str:
    """Digest the exact importer chunk configuration used for anchors."""
    config = _document_chunk_config()
    encoded = json.dumps(asdict(config), sort_keys=True, separators=(",", ":")).encode("utf-8")
    from hashlib import sha256

    return sha256(encoded).hexdigest()


def verify_document_anchor(block: Mapping[str, Any], source_root: str) -> bool:
    """Verify a chunk's raw-byte hash and decoded-character bounds.

    ``Statement`` is the rendered corpus value and may be normalized by the
    Markdown block format. This check therefore verifies the independent
    source identity and coordinates, rather than pretending the rendered
    value is a lossless copy of the source slice.
    """
    source = block.get("DocumentSource")
    digest = block.get("DocumentHash")
    encoding = block.get("DocumentEncoding")
    if not isinstance(source, str) or not source or not isinstance(digest, str) or len(digest) != 64:
        return False
    if encoding != "utf-8" or any(c not in "0123456789abcdefABCDEF" for c in digest):
        return False
    if block.get("ChunkerId") != _CHUNKER_ID or block.get("ChunkerVersion") != _CHUNKER_VERSION:
        return False
    if block.get("ChunkerConfigDigest") != chunk_config_digest():
        return False
    if not isinstance(source_root, str) or not source_root.strip() or "\x00" in source:
        return False
    normalized = source.replace("\\", "/")
    parts = normalized.split("/")
    if normalized.startswith("/") or any(part in {"", ".", ".."} for part in parts):
        return False
    root = os.path.realpath(source_root)
    path = os.path.abspath(os.path.join(root, *parts))
    if not path.startswith(root + os.sep) or os.path.realpath(path) != path or not os.path.isfile(path):
        return False

    def strict_int(value: Any) -> int | None:
        # BlockParser stores unknown scalar fields as strings on a round trip,
        # so accept only the writer's canonical decimal representation. Do
        # not let bools, floats, whitespace, signs, or arbitrary strings pass
        # through ``int()`` and silently change the anchor contract.
        if type(value) is int:
            return value
        if type(value) is str and re.fullmatch(r"0|[1-9][0-9]*", value):
            return int(value)
        return None

    try:
        if os.path.getsize(path) > MAX_DUMP_BYTES:
            return False
        with open(path, "rb") as handle:
            raw = handle.read(MAX_DUMP_BYTES + 1)
        if len(raw) > MAX_DUMP_BYTES:
            return False
        text = raw.decode("utf-8")
        start = strict_int(block.get("DocumentStartChar"))
        end = strict_int(block.get("DocumentEndChar"))
        index = strict_int(block.get("ChunkIndex"))
        total = strict_int(block.get("ChunkTotal"))
        if start is None or end is None or index is None or total is None:
            return False
        if total < 1 or index < 0 or index >= total:
            return False
        # Chunk offsets are generated from the decoded raw body, not the
        # normalized/rendered block value. Re-run the fixed profile and bind
        # both coordinates and total to that exact source, so an in-bounds
        # offset mutation cannot pass merely because the file hash matches.
        from ..smart_chunker import smart_chunk
        from .fs_source import _raw_offset_for_normalized, parse_front_matter

        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        _front_matter, body = parse_front_matter(normalized)
        body_start = _raw_offset_for_normalized(normalized, text, len(normalized) - len(body))
        chunks = smart_chunk(text[body_start:], config=_document_chunk_config(), source=source)
        expected = chunks[index] if index < len(chunks) else None
        if expected is None or total != len(chunks):
            return False
        if start != body_start + expected.start_char or end != body_start + expected.end_char:
            return False
    except (OSError, UnicodeDecodeError, TypeError, ValueError):
        return False
    return hashlib.sha256(raw).hexdigest() == digest


# ---------------------------------------------------------------------------
# Dump loading (boundary validation)
# ---------------------------------------------------------------------------


def load_dump(path: str) -> Any:
    """Read and JSON-decode the dump at *path*.

    Raises:
        ImportParseError: the path is missing, not a regular file, larger
            than :data:`MAX_DUMP_BYTES`, or not valid UTF-8 JSON.
    """
    if not isinstance(path, str) or not path.strip():
        raise ImportParseError("dump path must be a non-empty string")
    if not os.path.exists(path):
        raise ImportParseError(f"dump file not found: {path}")
    if not os.path.isfile(path):
        raise ImportParseError(f"dump path is not a regular file: {path}")
    size = os.path.getsize(path)
    if size > MAX_DUMP_BYTES:
        raise ImportParseError(f"dump file too large: {size} bytes (max {MAX_DUMP_BYTES})")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except UnicodeDecodeError as exc:
        raise ImportParseError(f"dump file is not valid UTF-8: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ImportParseError(f"dump file is not valid JSON ({exc.msg} at line {exc.lineno}): {path}") from exc
    except RecursionError as exc:
        raise ImportParseError(f"dump file is nested too deeply: {path}") from exc
    except ValueError as exc:  # a number with more digits than the interpreter converts
        raise ImportParseError(f"dump file holds a value that cannot be read ({exc}): {path}") from exc
    except OSError as exc:
        raise ImportParseError(f"cannot read dump file {path}: {exc}") from exc


def load_source(system: str, path: str, *, reject_symlinks: bool = False, skipped: list[Skipped] | None = None) -> Any:
    """Load the import source for *system* — a JSON dump or a note tree.

    One dispatch point so :func:`run_import` stays source-shape agnostic:
    the directory formats get a bounded, deterministic note walk, every
    other format gets the JSON dump reader. *skipped* takes one entry for
    each file of a directory source that was left out.

    Raises:
        ImportParseError: the source is missing, the wrong kind of path,
            oversized, or malformed for its shape.
    """
    if system == OKF_SYSTEM:
        # Not folded into DIRECTORY_SYSTEMS: that frozenset is a public,
        # test-pinned constant naming the note-tree formats, and okf is a
        # FLAG-GATED source (see importers.resolve_system). Widening a
        # published constant would change what a flag-off build reports.
        from .okf_source import load_okf_bundle

        return load_okf_bundle(path, skipped=skipped)
    if system in DIRECTORY_SYSTEMS:
        from .fs_source import load_note_tree

        return load_note_tree(path, reject_symlinks=reject_symlinks, skipped=skipped)
    return load_dump(path)


# ---------------------------------------------------------------------------
# Block construction
# ---------------------------------------------------------------------------


# Every codepoint ``str.splitlines`` treats as a line break, plus CR.
# The corpus is written as text and read back through Python's universal
# newline translation, so a bare CR in a field value becomes a real line
# on the way back in — CR is as dangerous as LF here, and the exotic
# breaks are neutralised for any consumer that splits with ``splitlines``.
_LINE_BREAKS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
_BREAK_RUN_RE = re.compile(f"[{_LINE_BREAKS}]+")


def _as_field_value(text: str) -> str:
    """Render *text* as ONE physical line of a Markdown block.

    A single-line field is emitted verbatim by
    ``block_store._render_block``, which neutralises only ``"\n["``. Any
    other line break in the value therefore lands in the corpus as a
    real, unindented line, and ``block_parser`` reads a line shaped like
    ``Key: value`` back as a *field* — last one wins. Foreign dump
    content reaching such a field could rewrite ``Status`` and walk
    straight out of quarantine, so every break is flattened to a space
    before the value is ever rendered.

    Mirrors ``block_provenance.sanitize_provenance_value``, which already
    does this for the provenance fields, and ``_shared.flatten_metadata``, which already does it for parsed metadata values.
    """
    return " ".join(_BREAK_RUN_RE.sub(" ", text).split())


def _as_block_value(text: str) -> str:
    """Render *text* as a multi-line block value the parser reads back safely.

    ``block_parser`` only re-attaches a continuation line when it is
    indented by two spaces and does not start a list item, so every line
    after the first is indented and a leading ``-`` bullet is rewritten
    to ``*``. Indentation also guarantees no continuation line can be
    read back as a ``Key: value`` field or an ``[ID]`` block header.

    This is deliberately **not** a round trip, and the format is what
    forbids one. Three transforms are lossy and none is reversible:

    * blank lines are dropped — the block format cannot represent one
      inside a value at all (a blank line ends the block);
    * a leading ``-`` becomes ``*`` — a ``-`` would be re-read as a new
      list item rather than a continuation;
    * per-line indentation is stripped on the way in (``.strip()``) and
      again on the way out (``block_parser`` removes the two-space
      continuation prefix), so an indented code block comes back flush
      left.

    So ``parse_file(render(x))`` yields a normalised form of *x*, not
    *x*. Nothing recomputes a digest from the rendered value —
    ``ContentHash`` is :func:`_record_digest` over the *record*
    (system + external_id + text), taken before this function runs — so
    the losses do not break id stability or idempotent re-import; they
    cost the corpus copy its paragraph structure and its code-block
    indentation.
    """
    # Split on every break the round-trip can resurrect, not just "\n".
    lines = _BREAK_RUN_RE.split(text)
    out = [lines[0].strip()]
    for line in lines[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("-"):
            stripped = "*" + stripped[1:]
        out.append("  " + stripped)
    return "\n".join(out)


def _record_digest(record: ImportRecord) -> str:
    """Stable content digest for *record*: the text is last, so a separator in it moves no boundary."""
    return content_hash(checked_join("\x1f", (record.system, record.external_id)) + "\x1f" + record.text)


def block_id_for(record: ImportRecord) -> str:
    """Deterministic ``IMP-<system>-<digest>`` id for *record*."""
    return f"{IMPORT_BLOCK_PREFIX}-{record.system}-{_record_digest(record)}"


def _iso_date(raw: str) -> str:
    """``YYYY-MM-DD`` prefix of an ISO-8601 timestamp, else ``""``."""
    candidate = raw[:10]
    if len(candidate) == 10 and candidate[4] == "-" and candidate[7] == "-":
        if candidate.replace("-", "").isdigit():
            return candidate
    return ""


def build_import_block(record: ImportRecord, *, batch: str = "") -> dict[str, Any]:
    """Build the immutable ``IMP-`` block dict for *record*.

    Every block carries the ``imported:<system>`` provenance token twice:
    as the ``Source`` field (visible to recall + BM25) and as the
    ``ToolId`` provenance field (structured, read back by
    :func:`mind_mem.block_provenance.extract_provenance`).

    It also arrives **quarantined**: ``Status`` is
    :data:`~mind_mem.importers.quarantine.QUARANTINE_STATUS` and
    ``IngestTier`` is the existing ``external-ingest`` provenance class,
    never ``active``. External content is inert until a governance
    proposal releases it — see :mod:`mind_mem.importers.quarantine`.

    Args:
        record: The parsed foreign memory unit.
        batch: Optional import-batch id, stamped as ``ImportBatch`` so a
            block can be traced back to the run — and to that run's
            audit-chain entry — that wrote it. Omitted when empty.
    """
    token = provenance_token(record.system)
    # Every value below that carries dump content is rendered through
    # _as_field_value: these are single-line fields, and an un-flattened
    # break in one of them injects a sibling `Key: value` line that the
    # parser reads back as a real field (last one wins) — including a
    # second `Status:` that would silently lift the quarantine.
    block: dict[str, Any] = {
        "_id": block_id_for(record),
        "Type": IMPORT_BLOCK_TYPE,
        "Statement": _as_block_value(record.text),
        "Status": QUARANTINE_STATUS,
        TIER_FIELD: QUARANTINE_TIER,
        "Source": _as_field_value(token),
        "ExternalId": _as_field_value(record.external_id),
        "ContentHash": _record_digest(record),
    }
    if batch:
        block[BATCH_FIELD] = batch
    date = _iso_date(record.created_at)
    if date:
        block["Date"] = date
    if record.created_at:
        block["Timestamp"] = _as_field_value(record.created_at)
    if record.metadata:
        block["Metadata"] = "; ".join(f"{_as_field_value(str(k))}={_as_field_value(str(v))}" for k, v in sorted(record.metadata.items()))
    if record.links:
        # Link targets are kept as a real, readable field (never dropped
        # on the floor). Rendered bare rather than as `[[name]]` so the
        # block parser cannot mistake the value for an inline list.
        block["Links"] = ", ".join(_as_field_value(str(link)) for link in record.links)
    if record.chunk_index is not None:
        # These fields identify a slice in the decoded source document. The
        # Statement above is the corpus rendering and may be normalized by
        # the block format; it is deliberately not used as the source slice.
        block.update(
            {
                "DocumentHash": _as_field_value(record.document_hash),
                "DocumentSource": _as_field_value(record.document_source),
                "DocumentEncoding": "utf-8",
                "DocumentStartChar": record.document_start_char,
                "DocumentEndChar": record.document_end_char,
                "ChunkIndex": record.chunk_index,
                "ChunkTotal": record.chunk_total,
                "ChunkerId": _as_field_value(record.chunker_id),
                "ChunkerVersion": _as_field_value(record.chunker_version),
                "ChunkerConfigDigest": _as_field_value(record.chunker_config_digest),
            }
        )
    return attach_provenance(
        block,
        actor_id=record.system,
        actor_role="importer",
        tool_id=token,
        purpose="migration-import",
    )


@one_call()
def _write_batch(
    workspace: str,
    plan: list[tuple[str, ImportRecord]],
    *,
    batch: str,
    system: str,
    transform_hash: str,
    store: Any,
    anchor_metadata: Mapping[str, Any] | None = None,
) -> list[str]:
    """Write a planned import batch under one governance admission.

    Bulk ingest cannot be one proposal per block, so it is one *admission*
    per run instead: a single chain entry whose content is the exact id
    set this batch may write. ``store.write_block`` refuses any id the
    entry did not name.
    """
    from ..compliance.text_screen import TextRefused, TextScreen
    from ..governance_gate import get_gate

    planned_ids = [block_id for block_id, _record in plan]
    written: list[str] = []
    metadata: dict[str, Any] = {"system": system, "batch": batch, "blocks": len(planned_ids), "scope_owner": mark()}
    if anchor_metadata:
        metadata.update(anchor_metadata)
    try:  # every record passes before the first one lands: a refusal leaves no half of an import
        screen = TextScreen(workspace)
        blocks = [
            screen.block(build_import_block(record, batch=batch), target=f"import.record {number} of {len(plan)}")
            for number, (_block_id, record) in enumerate(plan, 1)
        ]
    except TextRefused as exc:
        raise ImporterError(str(exc)) from exc
    with get_gate(workspace).admit_batch(
        action="INGEST",
        batch_id=batch,
        block_ids=planned_ids,
        content="\n".join(planned_ids),
        tier=IngestTier.EXTERNAL_INGEST,
        actor=f"importer:{system}",
        target_file=IMPORTED_CORPUS_FILE,
        metadata=metadata,
    ):
        for block in blocks:
            if transform_hash:
                block = {**block, "TransformHash": transform_hash}
            if create_or_none(store, block) is not None:  # an id another record holds is kept, never replaced
                written.append(str(block["_id"]))
    return written


# ---------------------------------------------------------------------------
# Existing-block lookup
# ---------------------------------------------------------------------------


def _existing_import_ids(workspace: str) -> dict[str, str]:
    """Ids already present in ``memory/IMPORTED.md`` (empty when absent) with their batch, read from the file itself.

    On another backend this is empty; the create-only write in ``_write_batch``
    then keeps every record that already holds an id and does not count it as written.
    """
    read = start_reader(workspace)  # the store starts first: a failed encrypted start refuses before any read
    path = os.path.join(workspace, IMPORTED_CORPUS_FILE)
    if not os.path.isfile(path):
        return {}

    try:
        blocks = read(path)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        _log.warning("import_existing_scan_failed", extra={"file": IMPORTED_CORPUS_FILE, "error": str(exc)})
        return {}
    return batches_in(blocks)


def _finish_earlier_runs(workspace: str, existing: dict[str, str]) -> tuple[str, ...]:
    """:func:`finish_notes` with the blocks of the file, or of the database when the store is one."""
    from ..deletion_journal import in_database
    from ..storage import get_block_store

    store = functools.lru_cache(maxsize=1)(lambda: get_block_store(workspace))
    shared = _backend_name(workspace) not in ("markdown", "encrypted")

    def held() -> dict[str, str]:
        return batches_in(store().get_all(active_only=False)) if shared and in_database(store()) else existing

    return finish_notes(workspace, corpus_file=IMPORTED_CORPUS_FILE, held=functools.lru_cache(maxsize=1)(held), shared=shared)


def _collapse_near_duplicates(records: Iterable[ImportRecord], threshold: float) -> tuple[ImportRecord, ...]:
    """Opt-in near-duplicate collapse via the existing dedup cosine layer."""
    from ..dedup import layer_cosine_dedup

    ordered = list(records)
    shaped = [{"content": r.text, "_index": i} for i, r in enumerate(ordered)]
    kept = layer_cosine_dedup(shaped, threshold=threshold)
    keep_indices = {int(item["_index"]) for item in kept}
    return tuple(r for i, r in enumerate(ordered) if i in keep_indices)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def _materialize_link_edges(workspace: str, records: Iterable[ImportRecord]) -> int:
    """Materialize ``[[wikilink]]`` targets as ``cites`` lineage edges.

    Opt-in only (see ``link_edges``). Edges land in the lineage graph,
    never in the corpus, so imported blocks stay byte-identical to a
    flag-off run. Targets that do not resolve inside this batch are
    no-ops rather than dangling edges.
    """
    from .note_parsers import link_aliases

    ordered = list(records)
    # name -> block id. First writer wins, and the batch is already in a
    # deterministic order, so the mapping is a pure function of input.
    by_name: dict[str, str] = {}
    for record in ordered:
        block_id = block_id_for(record)
        for alias in link_aliases(record):
            by_name.setdefault(alias, block_id)
    if not by_name:
        return 0

    from ..block_lineage import add_block_edge

    written = 0
    for record in ordered:
        if not record.links:
            continue
        src = block_id_for(record)
        for target in record.links:
            dst = by_name.get(target)
            if dst is None or dst == src:
                continue
            try:
                add_block_edge(workspace, src, dst, "cites")
            except (ValueError, OSError) as exc:
                _log.warning("import_link_edge_failed", extra={"src": src, "dst": dst, "error": str(exc)})
                continue
            written += 1
    return written


def _chunk_import_records(records: Iterable[ImportRecord]) -> tuple[ImportRecord, ...]:
    """Split markdown records and attach source anchors.

    The chunker is deterministic and explicitly configured without LLM
    refinement. Records from JSON dump importers have no source-note fields
    and pass through unchanged; ``run_import`` rejects that combination
    before this helper is called for non-note systems.
    """
    import unicodedata

    from ..smart_chunker import smart_chunk

    config = _document_chunk_config()
    digest = chunk_config_digest()
    out: list[ImportRecord] = []
    for record in records:
        if not record.document_hash or not record.document_text:
            out.append(record)
            continue
        # The source identity must survive the block format unchanged.
        # Removing invisible characters here would point at another file;
        # copying them unchanged would bypass ingest sanitization. Refuse
        # before the write plan instead of emitting an ambiguous anchor.
        source = record.document_source
        if (
            not source
            or source.startswith("/")
            or "\\" in source
            or any(part in {"", ".", ".."} for part in source.split("/"))
            or _as_field_value(source) != source
            or any(unicodedata.category(char) in {"Cc", "Cf", "Cs"} for char in source)
        ):
            raise ImportParseError("chunk document source cannot be represented as an unambiguous anchor")
        chunks = smart_chunk(record.document_text, config=config, source=record.document_source)
        total = len(chunks)
        for chunk in chunks:
            out.append(
                ImportRecord(
                    system=record.system,
                    external_id=f"{record.external_id}#chunk-{chunk.index}",
                    text=chunk.text,
                    metadata=record.metadata,
                    created_at=record.created_at,
                    links=record.links,
                    document_hash=record.document_hash,
                    document_source=record.document_source,
                    document_text=record.document_text,
                    document_start_char=record.document_start_char + chunk.start_char,
                    document_end_char=record.document_start_char + chunk.end_char,
                    chunk_index=chunk.index,
                    chunk_total=total,
                    chunker_id=_CHUNKER_ID,
                    chunker_version=_CHUNKER_VERSION,
                    chunker_config_digest=digest,
                )
            )
    return tuple(out)


def _chunk_anchor_metadata(records: Iterable[ImportRecord]) -> dict[str, Any]:
    """Seal a canonical anchor-set digest and Merkle root in one existing event.

    Leaves bind the imported block ID to SHA-256 of its canonical anchor
    object. The existing MerkleTree applies its domain-separated SHA3-512
    leaf/node rules; this is independent of the live corpus-index tree.
    """
    from hashlib import sha256

    from ..merkle_tree import MerkleTree

    anchors: list[dict[str, Any]] = [
        {
            "block_id": block_id_for(record),
            "document_hash": record.document_hash,
            "source": record.document_source,
            "start_char": record.document_start_char,
            "end_char": record.document_end_char,
            "chunk_index": record.chunk_index,
            "chunk_total": record.chunk_total,
            "chunker_id": record.chunker_id,
            "chunker_version": record.chunker_version,
            "chunker_config_digest": record.chunker_config_digest,
        }
        for record in records
        if record.chunk_index is not None
    ]
    if not anchors:
        return {}
    anchors.sort(key=lambda item: (str(item["source"]), int(item["chunk_index"]), str(item["block_id"])))
    canonical = json.dumps(anchors, sort_keys=True, separators=(",", ":")).encode("utf-8")
    tree = MerkleTree()
    tree.build(
        [
            (str(anchor["block_id"]), sha256(json.dumps(anchor, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest())
            for anchor in anchors
        ]
    )
    return {
        "chunk_anchor_schema": _CHUNK_ANCHOR_SCHEMA,
        "chunk_anchor_root": sha256(canonical).hexdigest(),
        "chunk_anchor_merkle_root": tree.root_hash,
        "chunk_anchor_merkle_profile": "mind-mem.merkle_tree.sha3-512.v1",
        "chunk_anchor_leaf_digest": "sha256-canonical-json",
        "chunk_anchor_count": len(anchors),
        "chunk_anchor_encoding": "utf-8",
        "chunk_anchor_config_digest": anchors[0]["chunker_config_digest"],
    }


def run_import(
    workspace: str,
    system: str,
    path: str,
    *,
    dedup_near: bool = False,
    dedup_threshold: float = 0.85,
    link_edges: bool = False,
    dry_run: bool = False,
    chunk_documents: bool = False,
    endpoint: str | None = None,
    collection: str | None = None,
    api_key_env: str | None = None,
    qdrant_text_field: str = "text",
    qdrant_page_size: int = 100,
    qdrant_max_pages: int = 1_000,
    qdrant_max_records: int = 100_000,
    qdrant_max_response_bytes: int = 8 * 1024 * 1024,
    qdrant_max_total_response_bytes: int = 64 * 1024 * 1024,
    qdrant_timeout: float = 30.0,
) -> ImportResult:
    """Import the source at *path* into *workspace*, quarantined.

    Every block written lands with ``Status: quarantined`` and is
    therefore invisible to :func:`mind_mem.recall.recall` until a
    release proposal is approved
    (:func:`mind_mem.importers.quarantine.propose_import_release` ->
    ``approve_apply``). The run itself is appended to the tamper-evident
    audit chain before this function returns.

    Args:
        workspace: mind-mem workspace root.
        system: Source system slug; must be locally readable and supported.
        path: Path to the JSON dump, or the root of the note tree for the
            directory formats (``markdown`` / ``agentmem``); ignored for
            explicit Qdrant endpoint mode.
        dedup_near: Opt-in (default OFF) near-duplicate collapse across
            the incoming batch, using ``dedup.layer_cosine_dedup``. With
            the default the import is a pure function of the dump.
        dedup_threshold: Cosine threshold for ``dedup_near``.
        link_edges: Opt-in (default OFF) materialization of
            ``[[wikilink]]`` targets as ``cites`` lineage edges. Link
            names are ALWAYS preserved as the ``Links`` block field; this
            flag only decides whether the lineage graph is also written,
            so flag-off output is byte-identical.
        dry_run: Parse + plan without writing any block.
        chunk_documents: Opt-in deterministic smart chunking for markdown
            and agentmem note trees. Chunks carry UTF-8 source anchors and
            remain quarantined until the normal release workflow.
        endpoint: Qdrant REST endpoint; required for endpoint-backed Qdrant.
        collection: Qdrant collection name; required with ``endpoint``.
        api_key_env: Optional environment variable containing the Qdrant API
            key. The key is never placed in the import receipt.
        qdrant_max_total_response_bytes: Maximum bytes accepted across the
            complete Qdrant scroll. This is a cumulative import bound, not a
            whole-import deadline.

    Raises:
        UnsupportedSystemError: *system* has no file-based importer.
        ImportParseError: the dump is unreadable or malformed.
        ImportQuarantineError: blocks were written but the run could not
            be recorded in the audit chain. The blocks stay quarantined
            and inert, so the corpus is safe; the import is not a
            success and must not be reported as one.
    """
    from . import resolve_system

    qdrant_requested = isinstance(system, str) and system.strip().lower() == "qdrant"
    resolved = "qdrant" if qdrant_requested and endpoint is not None else resolve_system(system)
    if not isinstance(workspace, str) or not workspace.strip():
        raise ImporterError("workspace must be a non-empty path")

    from .parsers import parse_payload, parse_qdrant

    skipped_files: list[Skipped] = []
    if chunk_documents and resolved not in DIRECTORY_SYSTEMS:
        raise ImportParseError("--chunk-documents is supported only for markdown and agentmem note trees")
    if resolved == "qdrant":
        if isinstance(path, str) and path.strip():
            raise ImportParseError("qdrant endpoint imports do not accept a local path")
        if not endpoint or not collection:
            raise ImportParseError("qdrant imports require --endpoint and --collection")
        from .qdrant_source import scroll_qdrant

        points = scroll_qdrant(
            endpoint,
            collection,
            api_key_env=api_key_env,
            page_size=qdrant_page_size,
            max_pages=qdrant_max_pages,
            max_records=qdrant_max_records,
            max_response_bytes=qdrant_max_response_bytes,
            max_total_response_bytes=qdrant_max_total_response_bytes,
            timeout=qdrant_timeout,
        )
        records = parse_qdrant(list(points), text_field=qdrant_text_field, collection=collection)
        source_label = endpoint
    else:
        if not isinstance(path, str) or not path.strip():
            raise ImportParseError("local imports require a non-empty path")
        if endpoint is not None or collection is not None or api_key_env is not None:
            raise ImportParseError("Qdrant endpoint options are only valid with --from qdrant")
        if (
            qdrant_text_field != "text"
            or qdrant_page_size != 100
            or qdrant_max_pages != 1_000
            or qdrant_max_records != 100_000
            or qdrant_max_response_bytes != 8 * 1024 * 1024
            or qdrant_max_total_response_bytes != 64 * 1024 * 1024
            or qdrant_timeout != 30.0
        ):
            raise ImportParseError("Qdrant endpoint options are only valid with --from qdrant")
        source_label = os.path.abspath(path)
        records = tuple(parse_payload(resolved, load_source(resolved, path, reject_symlinks=chunk_documents, skipped=skipped_files)))
    if chunk_documents:
        # Chunk the source representation first. Sanitizing before this step
        # leaves document_text untouched for anchor verification while the
        # chunker still sees stripped invisible codepoints and can reinsert
        # them into the rendered Statement. Final records are sanitized after
        # their raw coordinates have been assigned.
        records = _chunk_import_records(records)
    records = tuple(_sanitized(r, workspace) for r in records)
    parsed = len(records)

    skipped_near = 0
    if dedup_near and records:
        kept = _collapse_near_duplicates(records, dedup_threshold)
        skipped_near = parsed - len(kept)
        records = kept

    existing = _existing_import_ids(workspace)
    not_known: tuple[str, ...] = ()
    if not dry_run:  # an earlier run can have ended before its record
        not_known = _finish_earlier_runs(workspace, existing)
    written: list[str] = []
    skipped_existing = 0

    store = None
    transform_hash = ""
    if not dry_run and records:
        from ..pipeline_hash import current_pipeline_hash
        from ..storage import get_block_store

        store = get_block_store(workspace)
        # Computed once per run (not per block) — the pipeline hash is a
        # property of the workspace config, identical for every block.
        transform_hash = str(current_pipeline_hash(workspace))

    # Plan first, then stamp: the batch id is derived from the ids this
    # run will write, so it cannot be computed per block inside the loop.
    seen: set[str] = set()
    plan: list[tuple[str, ImportRecord]] = []
    for record in records:
        block_id = block_id_for(record)
        if block_id in existing or block_id in seen:
            skipped_existing += 1
            continue
        seen.add(block_id)
        plan.append((block_id, record))

    batch = batch_id_for(resolved, (block_id for block_id, _ in plan))
    anchor_metadata = _chunk_anchor_metadata(record for _block_id, record in plan)

    planned_ids = [block_id for block_id, _record in plan]
    linked = 0
    noted = plan and not dry_run and store is not None
    note = noted_run(workspace, system=resolved, source_path=source_label, batch=batch, ids=planned_ids) if noted else nullcontext()
    with note:  # from the first block to its record
        if dry_run or store is None:
            written.extend(planned_ids)
        else:
            written.extend(
                _write_batch(
                    workspace,
                    plan,
                    batch=batch,
                    system=resolved,
                    transform_hash=transform_hash,
                    store=store,
                    anchor_metadata=anchor_metadata,
                )
            )

        if link_edges and not dry_run and records:
            linked = _materialize_link_edges(workspace, records)

        # Bulk ingest is ungated by design; the audit-chain entry is the half
        # of that bargain that keeps it honest, so it is not best-effort.
        # A dry run writes nothing, so it records nothing.
        if written and not dry_run:
            record_import_in_chain(
                workspace,
                system=resolved,
                source_path=source_label,
                batch=batch,
                block_ids=written,
                corpus_file=IMPORTED_CORPUS_FILE,
            )

    result = ImportResult(
        system=resolved,
        source_path=source_label,
        parsed=parsed,
        imported=len(written),
        skipped_existing=skipped_existing,
        skipped_near_duplicate=skipped_near,
        block_ids=tuple(written),
        dry_run=dry_run,
        linked_edges=linked,
        batch=batch,
        status=QUARANTINE_STATUS,
        skipped_files=tuple(skipped_files),
        records_not_known=not_known,
    )
    _log.info("import_completed", extra=result.as_dict())
    return result


def _text_size(value: Any) -> int:
    """Total characters of every string inside a JSON-shaped value.

    Used only to report how many codepoints sanitization removed, so a
    strip on a non-``text`` field is logged rather than silent.
    """
    if isinstance(value, str):
        return len(value)
    if isinstance(value, Mapping):
        return sum(_text_size(k) + _text_size(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return sum(_text_size(item) for item in value)
    return 0


def _sanitized(record: ImportRecord, workspace: str) -> ImportRecord:
    """Strip invisible codepoints from every untrusted field of *record*.

    Config-gated + default ON via ``ingest.sanitize_codepoints``. Returns
    a NEW record; the input is never mutated.

    ``text`` is not the whole untrusted surface. :mod:`mind_mem.inbox`
    sanitizes a whole file body because that body *is* everything it
    ingests; an ``ImportRecord`` splits the same foreign dump across five
    fields, and ``metadata`` / ``links`` / ``external_id`` /
    ``created_at`` are rendered into the block's ``Metadata`` / ``Links``
    / ``ExternalId`` / ``Timestamp`` fields. ``_as_field_value`` only
    collapses whitespace there, and Cf codepoints — zero-width spaces,
    bidi overrides, Unicode tag characters — are not whitespace, so they
    reached the corpus verbatim while the ``Statement`` beside them was
    clean. :func:`~mind_mem.codepoint_sanitize.sanitize_structure` (the
    same call ``ingestion_pipeline`` already makes) covers the nested
    shapes.
    """
    from ..codepoint_sanitize import (
        sanitize_enabled_for_workspace,
        sanitize_structure,
        sanitize_text_for_ingest,
    )

    if not sanitize_enabled_for_workspace(workspace):
        return record

    source = f"import:{record.system}:{record.external_id}"
    clean_text = sanitize_text_for_ingest(record.text, workspace, source=source)
    original_fields: dict[str, Any] = {
        "external_id": record.external_id,
        "created_at": record.created_at,
        "metadata": dict(record.metadata),
        "links": list(record.links),
    }
    clean_fields: dict[str, Any] = sanitize_structure(original_fields)

    # sanitize_text_for_ingest already logged the ``text`` strip; report
    # the other fields separately so neither channel goes unrecorded.
    removed = _text_size(original_fields) - _text_size(clean_fields)
    if removed:
        _log.warning(
            "invisible_codepoints_stripped",
            extra={"removed": removed, "source": f"{source}:fields"},
        )

    if clean_text == record.text and not removed and clean_fields == original_fields:
        return record
    return ImportRecord(
        system=record.system,
        external_id=str(clean_fields["external_id"]),
        text=clean_text,
        metadata=clean_fields["metadata"],
        created_at=str(clean_fields["created_at"]),
        links=tuple(clean_fields["links"]),
        document_hash=record.document_hash,
        document_source=record.document_source,
        document_text=record.document_text,
        document_start_char=record.document_start_char,
        document_end_char=record.document_end_char,
        chunk_index=record.chunk_index,
        chunk_total=record.chunk_total,
        chunker_id=record.chunker_id,
        chunker_version=record.chunker_version,
        chunker_config_digest=record.chunker_config_digest,
    )
