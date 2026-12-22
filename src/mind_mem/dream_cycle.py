#!/usr/bin/env python3
"""mind-mem Dream Cycle — autonomous memory enrichment. Zero external deps.

Five enrichment passes run periodically (nightly/cron) to improve memory
quality without human intervention:

    1. Entity Discovery      — find untracked entities in recent logs
    2. Citation Repair       — detect broken internal references
    3. Stale Block Detection — flag blocks untouched for >30 days
    4. Consolidation         — identify facts repeated across daily logs
    5. Integrity Summary     — write a report of all findings

Usage:
    python3 -m mind_mem.dream_cycle workspace/
    python3 -m mind_mem.dream_cycle workspace/ --dry-run
    python3 -m mind_mem.dream_cycle workspace/ --pass entity_discovery
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from .enums import INITIAL_STATUS, IngestTier
from .observability import get_logger, metrics, timed
from .path_redact import public_cause
from .recompaction import RecompactionConfig
from .storage import corpus_store

_log = get_logger("dream_cycle")

if TYPE_CHECKING:
    from .content_lifecycle import ContentLifecyclePolicy


def _utc_now() -> datetime:
    """Return an aware UTC instant for durable promotion timestamps."""
    return datetime.now(timezone.utc)


def _utc_stamp(now: datetime | None = None) -> str:
    """Format an injected or current instant as a UTC promotion timestamp."""
    moment = _utc_now() if now is None else now
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    else:
        moment = moment.astimezone(timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%S+00:00")


# --- Backend-aware block enumeration (audit bug 11) ---
#
# The block-oriented passes (citation repair, stale detection, tracked-entity
# loading) historically scanned the local Markdown corpus directly via
# ``parse_file`` / ``os.walk``. On a non-Markdown backend (e.g. Postgres) the
# on-disk corpus files are empty init templates, so every pass returned 0 and
# the enrichment/repair feature silently did nothing. These helpers route the
# block set through the shared :func:`mind_mem.storage.iter_active_blocks`
# primitive so the configured store's blocks of record are visible, while
# leaving the default Markdown / SQLite path byte-for-byte unchanged.


def _is_markdown_backend(workspace: str) -> bool:
    """Return True when *workspace*'s blocks of record live on the Markdown corpus.

    Defaults to the Markdown corpus (the zero-config SQLite default) when no
    config / no ``block_store`` section is present. Never raises — a malformed
    config degrades to the markdown path so the default experience is
    unchanged. :func:`mind_mem.storage.iter_active_blocks` owns the single
    source of truth for the same backend classification.
    """
    # Lazy import: avoids an import cycle (storage -> block_store -> ...) at
    # module-import time and matches the lazy ``from .storage import`` convention used elsewhere in the package.
    from .storage import _MARKDOWN_BACKENDS, _backend_name

    return _backend_name(workspace) in _MARKDOWN_BACKENDS


def _block_scan_text(block: dict[str, Any]) -> str:
    """Reconstruct a scannable plain-text blob from a store block dict.

    The citation / entity regexes were written against raw Markdown text.
    Store backends return a structured block dict (``_id`` + named fields +
    list fields) rather than the original lines, so this joins the block's
    public field values back into a single text blob the same regexes can
    scan. Private ``_``-prefixed keys (``_id``, ``_source_file``, …) are
    excluded — the block header (``_id``) is handled separately as a
    *definition*, not a *reference*.
    """
    parts: list[str] = []
    for key, value in block.items():
        if key.startswith("_"):
            continue
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, (list, tuple)):
            parts.extend(str(item) for item in value if isinstance(item, (str, int, float)))
        elif isinstance(value, (int, float)):
            parts.append(str(value))
    return "\n".join(parts)


def _block_embedded_date(block: dict[str, Any]) -> str | None:
    """Return the YYYY-MM-DD date of a store block (ID date, else ``Date`` field).

    Mirrors the Markdown stale pass: prefer the date embedded in the block ID
    (``D-20260213-001`` -> ``2026-02-13``), falling back to a ``Date`` field
    on the block dict when the ID carries no date component.
    """
    from_id = _parse_date_from_id(str(block.get("_id", "")))
    if from_id:
        return from_id
    raw_date = block.get("Date")
    if isinstance(raw_date, str):
        m = re.match(r"(\d{4})-(\d{2})-(\d{2})", raw_date.strip())
        if m:
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None


# --- Data classes (immutable results) ---


@dataclass(frozen=True)
class EntityProposal:
    """A proposed new entity discovered during Pass 1."""

    entity_type: str  # "project", "tool", "person"
    slug: str
    source_pattern: str
    excerpt: str
    source_file: str


@dataclass(frozen=True)
class BrokenCitation:
    """A broken internal reference found during Pass 2."""

    source_file: str
    cited_id: str
    line_number: int
    context: str


@dataclass(frozen=True)
class StaleBlock:
    """A block that has not been updated recently (Pass 3)."""

    block_id: str
    source_file: str
    last_modified_date: str  # ISO date string or "unknown"
    days_stale: int


@dataclass(frozen=True)
class ConsolidationCandidate:
    """A fact appearing in multiple daily logs (Pass 4)."""

    fact_text: str
    occurrences: int
    source_files: tuple[str, ...]


@dataclass(frozen=True)
class DreamCycleReport:
    """Complete report from a dream cycle run. Immutable."""

    timestamp: str
    workspace: str
    entity_proposals: tuple[EntityProposal, ...] = ()
    broken_citations: tuple[BrokenCitation, ...] = ()
    stale_blocks: tuple[StaleBlock, ...] = ()
    consolidation_candidates: tuple[ConsolidationCandidate, ...] = ()
    # Proposal-only H1 sleep pass.  The payloads carry source digests and are
    # deliberately excluded from ``total_findings``: a proposed rewrite is a review action, not a detected defect.
    recompaction_proposals: tuple[dict[str, Any], ...] = ()
    repair_actions: tuple = ()  # tuple[RepairAction, ...]
    errors: tuple[str, ...] = ()

    @property
    def total_findings(self) -> int:
        return len(self.entity_proposals) + len(self.broken_citations) + len(self.stale_blocks) + len(self.consolidation_candidates)

    @property
    def total_repairs(self) -> int:
        return len(self.repair_actions)


# --- Entity extraction patterns (mirrors entity_ingest.py) ---

_PROJECT_PATTERNS = [
    (re.compile(r"https?://github\.com/([\w-]+)/([\w.-]+)"), "github_repo"),
    (re.compile(r"/home/\w+/([\w.-]+)(?:/|$)"), "local_project"),
    (re.compile(r"\bPRJ-([\w-]+)\b"), "prj_ref"),
]

_TOOL_PATTERNS = [
    (re.compile(r"\bmcp[_-](?:server[_-])?([\w-]+)\b", re.I), "mcp_server"),
    (
        re.compile(
            r"\b(codex|gemini|claude|docker|kubectl|npm|pip|cargo|rustc|gcc|make)\b",
            re.I,
        ),
        "cli_tool",
    ),
    (re.compile(r"\bTOOL-([\w-]+)\b"), "tool_ref"),
]

_PEOPLE_PATTERNS = [
    (re.compile(r"@([\w-]{2,30})\b"), "at_mention"),
    (re.compile(r"\bPER-([\w-]+)\b"), "per_ref"),
]

_IGNORE_DIRS = frozenset(
    {
        "bin",
        "lib",
        "etc",
        "var",
        "tmp",
        "usr",
        "opt",
        "dev",
        "proc",
        "sys",
        "snap",
        "cache",
        "config",
        "local",
        "share",
        "node_modules",
        ".git",
        ".cache",
        ".local",
        ".config",
        ".openclaw",
        ".claude",
        ".ssh",
        ".gnupg",
        ".npm",
        ".cargo",
        ".rustup",
        "documents",
        "downloads",
        "desktop",
    }
)

_TOOL_IGNORE = frozenset({"server", "make", "cargo", "rustc", "gcc"})

_PERSON_IGNORE = frozenset(
    {
        "mention",
        "handle",
        "user",
        "admin",
        "bot",
        "system",
        "star",
        "here",
        "everyone",
        "channel",
        "all",
    }
)

# Block ID patterns for citation checking
_BLOCK_ID_RE = re.compile(r"\b(D-\d{8}-\d{3}|T-\d{8}-\d{3}|INC-\d{8}-[a-z0-9-]+" r"|C-\d{8}-\d{3}|DREF-\d{8}-\d{3}|I-\d{8}-\d{3})\b")

# Block header pattern (lines starting with [ID])
_BLOCK_HEADER_RE = re.compile(r"^\[([\w-]+(?:-\d{8}-\d{3})?)\]", re.MULTILINE)

# Date pattern in file names
_DATE_FILE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.md$")


# --- Admission over raw Markdown text ---


def _admitted_text_lines(workspace: str, rel_path: str, text: str) -> list[str]:
    """*text*'s lines with every WITHHELD block's lines blanked.

    The Markdown passes mine raw file text, and a daily log or corpus file
    can hold a quarantined / pending block beside admitted prose. Mining the
    raw text surfaced that block's content (an entity excerpt, a promoted
    fact) through a USER-scope tool. Admission is the shared filter's call
    (:func:`mind_mem.admissibility.admit_workspace_blocks`), never a status
    check here.

    A block's lines run from its header to the line before the next header
    (or end of file) — the block parser's own extent, so text the parser
    would attribute to a withheld block is withheld with it. Prose before
    the first header belongs to no block and is kept. Lines are blanked,
    not removed, so reported line numbers stay true to the file.
    """
    from .admissibility import admit_workspace_blocks
    from .block_parser import parse_blocks

    lines = text.split("\n")
    blocks = parse_blocks(text)
    if not blocks:
        return lines
    for block in blocks:
        block["_source_file"] = rel_path
    admitted_starts = {int(b["_line"]) for b in admit_workspace_blocks(blocks, workspace=workspace)}
    starts = [int(b["_line"]) for b in blocks]
    masked = list(lines)
    for index, start in enumerate(starts):
        if start in admitted_starts:
            continue
        end = starts[index + 1] - 1 if index + 1 < len(starts) else len(lines)
        for lineno in range(start, end + 1):
            masked[lineno - 1] = ""
    return masked


# --- Pass 1: Entity Discovery ---


def _extract_slug(m: re.Match, source: str) -> str | None:
    """Extract and validate a slug from a regex match."""
    if source == "github_repo":
        return str(m.group(2)).lower().rstrip(".")
    slug = str(m.group(1)).lower() if m.lastindex else str(m.group(0)).lower()
    if source == "local_project" and (slug in _IGNORE_DIRS or len(slug) < 3):
        return None
    return slug


# Entity type -> (patterns, ignore set, min_len)
_ENTITY_GROUPS: list[tuple[str, list[tuple[re.Pattern, str]], frozenset[str], int]] = [
    ("project", _PROJECT_PATTERNS, frozenset(), 1),
    ("tool", _TOOL_PATTERNS, _TOOL_IGNORE, 2),
    ("person", _PEOPLE_PATTERNS, _PERSON_IGNORE, 2),
]


def _extract_raw_entities(text: str) -> list[dict[str, str]]:
    """Extract entity references from text. Returns list of entity dicts."""
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    for etype, patterns, ignore, min_len in _ENTITY_GROUPS:
        for pattern, source in patterns:
            for m in pattern.finditer(text):
                slug = _extract_slug(m, source)
                if not slug or slug in ignore or slug in seen or len(slug) < min_len:
                    continue
                seen.add(slug)
                start = max(0, m.start() - 30)
                end = min(len(text), m.end() + 50)
                found.append(
                    {
                        "entity_type": etype,
                        "slug": slug,
                        "source_pattern": source,
                        "excerpt": text[start:end].strip(),
                    }
                )
    return found


_TRACKED_ENTITY_RE = re.compile(r"\[?(PRJ|TOOL|PER)-([\w-]+)\]?")


def _load_tracked_slugs(workspace: str) -> set[str]:
    """Load all entity slugs already tracked in the workspace.

    Backend-aware (audit bug 11): for the Markdown backend the tracked
    entities live in ``entities/*.md`` (scanned for ``[PRJ|TOOL|PER-slug]``
    headers/references). For a non-Markdown backend (e.g. Postgres) the
    entity records are blocks of record in the store, so their slugs are
    derived from the active block IDs via
    :func:`mind_mem.storage.iter_active_blocks`.
    """
    corpus_store(workspace)  # the store starts first: a failed encrypted start refuses before any read
    tracked: set[str] = set()

    if not _is_markdown_backend(workspace):
        from .storage import iter_active_blocks

        for block in iter_active_blocks(workspace):
            m = _TRACKED_ENTITY_RE.match(str(block.get("_id", "")))
            if m:
                tracked.add(m.group(2).lower())
        return tracked

    entities_dir = os.path.join(workspace, "entities")
    if not os.path.isdir(entities_dir):
        return tracked

    for fname in os.listdir(entities_dir):
        if not fname.endswith(".md"):
            continue
        fpath = os.path.join(entities_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read()
        except OSError:
            continue
        for m in re.finditer(r"\[(PRJ|TOOL|PER)-([\w-]+)\]", content):
            tracked.add(m.group(2).lower())
    return tracked


def _pass_entity_discovery_store(workspace: str, tracked: set[str]) -> list[EntityProposal]:
    """Entity discovery over a non-Markdown store's active blocks (bug 11).

    On a store backend there are no ``memory/*.md`` daily logs — the blocks of
    record live in the store. Scan each active block's reconstructed text for
    untracked entity references, attributing the proposal to the block's
    ``_source_file`` (falling back to its ``_id``).
    """
    from .storage import iter_active_blocks

    proposals: list[EntityProposal] = []
    seen_global: set[str] = set()

    for block in iter_active_blocks(workspace):
        text = _block_scan_text(block)
        if not text:
            continue
        source = str(block.get("_source_file") or block.get("_id") or "store")
        for ent in _extract_raw_entities(text):
            slug = ent["slug"]
            if slug in tracked or slug in seen_global:
                continue
            seen_global.add(slug)
            proposals.append(
                EntityProposal(
                    entity_type=ent["entity_type"],
                    slug=slug,
                    source_pattern=ent["source_pattern"],
                    excerpt=ent["excerpt"][:120],
                    source_file=source,
                )
            )

    _log.info("entity_discovery_complete", found=len(proposals), source="block_store")
    metrics.inc("dream_entities_found", len(proposals))
    return proposals


def pass_entity_discovery(
    workspace: str,
    lookback_days: int = 7,
) -> list[EntityProposal]:
    """Scan recent daily logs (or, on a store backend, active blocks) for untracked entities."""
    tracked = _load_tracked_slugs(workspace)

    # Backend-aware (audit bug 11): a non-Markdown store has no daily-log
    # corpus, so discover entities from the store's active blocks instead.
    if not _is_markdown_backend(workspace):
        return _pass_entity_discovery_store(workspace, tracked)

    memory_dir = os.path.join(workspace, "memory")
    if not os.path.isdir(memory_dir):
        _log.info("entity_discovery_skip", reason="no memory/ dir")
        return []

    cutoff = datetime.now() - timedelta(days=lookback_days)
    cutoff_str = cutoff.strftime("%Y-%m-%d")

    proposals: list[EntityProposal] = []
    seen_global: set[str] = set()

    for fname in sorted(os.listdir(memory_dir)):
        match = _DATE_FILE_RE.match(fname)
        if not match:
            continue
        date_str = match.group(1)
        if date_str < cutoff_str:
            continue

        fpath = os.path.join(memory_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read()
        except OSError:
            continue

        content = "\n".join(_admitted_text_lines(workspace, f"memory/{fname}", content))
        entities = _extract_raw_entities(content)
        for ent in entities:
            slug = ent["slug"]
            if slug in tracked or slug in seen_global:
                continue
            seen_global.add(slug)
            proposals.append(
                EntityProposal(
                    entity_type=ent["entity_type"],
                    slug=slug,
                    source_pattern=ent["source_pattern"],
                    excerpt=ent["excerpt"][:120],
                    source_file=fname,
                )
            )

    _log.info("entity_discovery_complete", found=len(proposals))
    metrics.inc("dream_entities_found", len(proposals))
    return proposals


# --- Pass 2: Citation Repair ---


def _scan_workspace_md_files(workspace: str) -> list[str]:
    """Collect all scannable .md files (decisions, tasks, entities)."""
    files: list[str] = []
    for rel in ("decisions/DECISIONS.md", "tasks/TASKS.md"):
        fpath = os.path.join(workspace, rel)
        if os.path.isfile(fpath):
            files.append(fpath)
    entities_dir = os.path.join(workspace, "entities")
    if os.path.isdir(entities_dir):
        for fname in os.listdir(entities_dir):
            if fname.endswith(".md"):
                files.append(os.path.join(entities_dir, fname))
    return files


def _collect_defined_ids(workspace: str) -> set[str]:
    """Collect all block IDs defined in the workspace.

    Backend-aware (audit bug 11): for the Markdown backend the defined IDs are
    the ``[ID]`` headers across decisions/tasks/entities files. For a
    non-Markdown backend (e.g. Postgres) the defined IDs are the active block
    IDs in the store, read via :func:`mind_mem.storage.iter_active_blocks`.
    """
    corpus_store(workspace)  # the store starts first: a failed encrypted start refuses before any read
    if not _is_markdown_backend(workspace):
        from .storage import iter_active_blocks

        return {str(b.get("_id", "")) for b in iter_active_blocks(workspace) if b.get("_id")}

    defined: set[str] = set()
    for fpath in _scan_workspace_md_files(workspace):
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read()
        except OSError:
            continue
        for m in _BLOCK_HEADER_RE.finditer(content):
            defined.add(m.group(1))
    return defined


def _pass_citation_repair_store(workspace: str, defined_ids: set[str]) -> list[BrokenCitation]:
    """Citation repair over a non-Markdown store's active blocks (bug 11).

    Scans each active block's reconstructed text (not the empty on-disk
    template files) for references to block IDs that are not defined in the
    store. ``line_number`` is the 1-based line within the block's text blob.
    """
    from .storage import iter_active_blocks

    broken: list[BrokenCitation] = []
    for block in iter_active_blocks(workspace):
        bid = str(block.get("_id", ""))
        source = str(block.get("_source_file") or bid or "store")
        text = _block_scan_text(block)
        for line_num, line in enumerate(text.split("\n"), start=1):
            for m in _BLOCK_ID_RE.finditer(line):
                cited_id = m.group(1)
                # A block referencing its own ID is a definition, not a dangling citation.
                if cited_id == bid or cited_id in defined_ids:
                    continue
                broken.append(
                    BrokenCitation(
                        source_file=source,
                        cited_id=cited_id,
                        line_number=line_num,
                        context=line.strip()[:120],
                    )
                )

    _log.info("citation_repair_complete", broken=len(broken), source="block_store")
    metrics.inc("dream_broken_citations", len(broken))
    return broken


def pass_citation_repair(workspace: str) -> list[BrokenCitation]:
    """Find broken internal references (IDs citing nonexistent blocks)."""
    defined_ids = _collect_defined_ids(workspace)

    # Backend-aware (audit bug 11): on a non-Markdown store the corpus files are empty templates, so scan the store's active blocks instead.
    if not _is_markdown_backend(workspace):
        return _pass_citation_repair_store(workspace, defined_ids)

    broken: list[BrokenCitation] = []

    for fpath in _scan_workspace_md_files(workspace):
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read()
        except OSError:
            continue

        rel_path = os.path.relpath(fpath, workspace)
        lines = _admitted_text_lines(workspace, rel_path.replace(os.sep, "/"), content)
        for line_num, line in enumerate(lines, start=1):
            # Skip block header lines (definitions, not references)
            if line.startswith("[") and _BLOCK_HEADER_RE.match(line):
                continue
            for m in _BLOCK_ID_RE.finditer(line):
                cited_id = m.group(1)
                if cited_id not in defined_ids:
                    context = line.strip()[:120]
                    broken.append(
                        BrokenCitation(
                            source_file=rel_path,
                            cited_id=cited_id,
                            line_number=line_num,
                            context=context,
                        )
                    )

    _log.info("citation_repair_complete", broken=len(broken))
    metrics.inc("dream_broken_citations", len(broken))
    return broken


# --- Pass 3: Stale Block Detection ---


def _parse_date_from_id(block_id: str) -> str | None:
    """Extract YYYY-MM-DD from a block ID like D-20260213-001."""
    m = re.match(r"[A-Z]+-(\d{4})(\d{2})(\d{2})-\d{3}", block_id)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None


def _block_last_modified_date(block: dict[str, Any]) -> str | None:
    """Staleness date for a store block: embedded ID/``Date`` first, ``_updated_at`` last.

    This mirrors the Markdown stale pass, which ages a block by the date
    embedded in its ID (``D-20260213-001`` -> ``2026-02-13``). That embedded
    date is the block's *semantic* age and is therefore the primary signal —
    using the store's ``_updated_at`` (set to write-time on every persist)
    would mask genuinely old blocks the moment they are imported into the
    store. ``_updated_at`` is only the fallback for a block whose ID and
    ``Date`` carry no date. Returns YYYY-MM-DD or ``None`` when no date exists.
    """
    embedded = _block_embedded_date(block)
    if embedded:
        return embedded
    updated = block.get("_updated_at")
    if isinstance(updated, str):
        m = re.match(r"(\d{4})-(\d{2})-(\d{2})", updated.strip())
        if m:
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None


def _pass_stale_detection_store(workspace: str, stale_days: int) -> list[StaleBlock]:
    """Stale detection over a non-Markdown store's active blocks (bug 11).

    A store backend has no file mtime, so staleness is decided purely from the
    block's last-modified date (``_updated_at`` when available, else the date
    embedded in the ID / ``Date`` field). A block with no derivable date cannot
    be aged and is skipped (matching the Markdown path, which only flags
    dateless blocks when their *file* is old — a signal that does not exist for
    a store row).
    """
    from .storage import iter_active_blocks

    cutoff = datetime.now() - timedelta(days=stale_days)
    cutoff_str = cutoff.strftime("%Y-%m-%d")

    stale: list[StaleBlock] = []
    for block in iter_active_blocks(workspace):
        block_id = str(block.get("_id", ""))
        if not block_id:
            continue
        mod_date = _block_last_modified_date(block)
        if not mod_date or mod_date >= cutoff_str:
            continue
        try:
            days = (datetime.now() - datetime.strptime(mod_date, "%Y-%m-%d")).days
        except ValueError:
            continue
        stale.append(
            StaleBlock(
                block_id=block_id,
                source_file=str(block.get("_source_file") or block_id or "store"),
                last_modified_date=mod_date,
                days_stale=days,
            )
        )

    _log.info("stale_detection_complete", stale=len(stale), source="block_store")
    metrics.inc("dream_stale_blocks", len(stale))
    return stale


def pass_stale_detection(
    workspace: str,
    stale_days: int = 30,
    *,
    as_of: date | None = None,
) -> list[StaleBlock]:
    """Find blocks not updated in >stale_days (file mtime + embedded date)."""
    from .content_lifecycle import workspace_policy

    corpus_store(workspace)  # the store starts first: a failed encrypted start refuses before any read

    content_policy = workspace_policy(workspace)
    if content_policy is not None:
        return _pass_content_stale_detection(workspace, content_policy, stale_days, as_of=as_of)
    # Backend-aware (audit bug 11): a non-Markdown store has no file mtime, so age blocks by their last-modified/embedded date instead.
    if not _is_markdown_backend(workspace):
        return _pass_stale_detection_store(workspace, stale_days)

    cutoff = datetime.now() - timedelta(days=stale_days)
    cutoff_str = cutoff.strftime("%Y-%m-%d")
    cutoff_ts = cutoff.timestamp()

    stale: list[StaleBlock] = []
    scan_files = {
        "decisions/DECISIONS.md": os.path.join(workspace, "decisions", "DECISIONS.md"),
        "tasks/TASKS.md": os.path.join(workspace, "tasks", "TASKS.md"),
    }

    for rel_path, fpath in scan_files.items():
        if not os.path.isfile(fpath):
            continue

        file_mtime = os.path.getmtime(fpath)
        file_is_old = file_mtime < cutoff_ts

        try:
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read()
        except OSError:
            continue

        for m in _BLOCK_HEADER_RE.finditer(content):
            block_id = m.group(1)
            embedded_date = _parse_date_from_id(block_id)

            # Determine staleness
            if embedded_date and embedded_date < cutoff_str:
                # Block date is old — check if file was also not touched recently
                if file_is_old:
                    days = (datetime.now() - datetime.strptime(embedded_date, "%Y-%m-%d")).days
                    stale.append(
                        StaleBlock(
                            block_id=block_id,
                            source_file=rel_path,
                            last_modified_date=embedded_date,
                            days_stale=days,
                        )
                    )
            elif not embedded_date and file_is_old:
                # No date in ID, but file is old
                days = int((datetime.now().timestamp() - file_mtime) / 86400)
                last_mod = datetime.fromtimestamp(file_mtime).strftime("%Y-%m-%d")
                stale.append(
                    StaleBlock(
                        block_id=block_id,
                        source_file=rel_path,
                        last_modified_date=last_mod,
                        days_stale=days,
                    )
                )

    _log.info("stale_detection_complete", stale=len(stale))
    metrics.inc("dream_stale_blocks", len(stale))
    return stale


def _pass_content_stale_detection(
    workspace: str, policy: ContentLifecyclePolicy, stale_days: int, *, as_of: date | None = None
) -> list[StaleBlock]:
    """Report semantic expiration without rewriting or evicting the corpus."""
    from .content_lifecycle import live_content_blocks
    from .scoring_instant import resolve_scoring_instant

    today = resolve_scoring_instant(as_of)
    stale: list[StaleBlock] = []
    for _identity, block in live_content_blocks(workspace, active_only=True).items():
        block_id = str(block.get("_id") or "")
        lifetime = policy.evaluate(block, as_of=today)
        if lifetime is not None:
            if not lifetime.needs_review:
                continue
            stamp = lifetime.valid_from or "unknown"
            days = max(0, lifetime.age_days or 0)
        else:
            # Unclassified legacy facts retain the default stale interval.
            stamp = _block_last_modified_date(block) or ""
            try:
                days = (today - date.fromisoformat(stamp or "")).days
            except ValueError:
                continue
            if days <= stale_days:
                continue
        stale.append(StaleBlock(block_id, str(block.get("_source_file") or block_id), stamp, days))
    _log.info("stale_detection_complete", stale=len(stale), source="content_categories")
    metrics.inc("dream_stale_blocks", len(stale))
    return stale


# --- Pass 4: Consolidation ---


def _normalize_line(line: str) -> str:
    """Normalize a line for duplicate detection.

    Strips whitespace, lowercases, removes markdown formatting and dates.
    """
    text = line.strip().lower()
    # Remove markdown headers
    text = re.sub(r"^#+\s*", "", text)
    # Remove inline formatting
    text = re.sub(r"[*_`~]", "", text)
    # Remove date prefixes like "2026-03-15:"
    text = re.sub(r"^\d{4}-\d{2}-\d{2}[:\s]*", "", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def pass_consolidation(
    workspace: str,
    lookback_days: int = 30,
    min_occurrences: int = 3,
) -> list[ConsolidationCandidate]:
    """Find facts repeated in min_occurrences+ daily logs (promotion candidates)."""
    memory_dir = os.path.join(workspace, "memory")
    if not os.path.isdir(memory_dir):
        _log.info("consolidation_skip", reason="no memory/ dir")
        return []

    cutoff = datetime.now() - timedelta(days=lookback_days)
    cutoff_str = cutoff.strftime("%Y-%m-%d")

    # Map: normalized_line -> set of source files
    line_sources: dict[str, set[str]] = {}
    # Map: normalized_line -> original (first seen) text
    line_originals: dict[str, str] = {}

    # Minimum line length to avoid matching trivial lines
    min_line_len = 20

    for fname in sorted(os.listdir(memory_dir)):
        match = _DATE_FILE_RE.match(fname)
        if not match:
            continue
        date_str = match.group(1)
        if date_str < cutoff_str:
            continue

        fpath = os.path.join(memory_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read()
        except OSError:
            continue

        lines = _admitted_text_lines(workspace, f"memory/{fname}", content)
        seen_in_file: set[str] = set()
        for line in lines:
            normalized = _normalize_line(line)
            if len(normalized) < min_line_len:
                continue
            if normalized in seen_in_file:
                continue
            seen_in_file.add(normalized)

            if normalized not in line_sources:
                line_sources[normalized] = set()
                line_originals[normalized] = line.strip()
            line_sources[normalized].add(fname)

    # Filter to those appearing in >= min_occurrences files
    candidates: list[ConsolidationCandidate] = []
    for normalized, sources in line_sources.items():
        if len(sources) >= min_occurrences:
            candidates.append(
                ConsolidationCandidate(
                    fact_text=line_originals[normalized],
                    occurrences=len(sources),
                    source_files=tuple(sorted(sources)),
                )
            )

    # Sort by occurrence count descending
    candidates.sort(key=lambda c: c.occurrences, reverse=True)

    _log.info("consolidation_complete", candidates=len(candidates))
    metrics.inc("dream_consolidation_candidates", len(candidates))
    return candidates


def pass_recompaction(
    workspace: str,
    block_ids: list[str],
    *,
    compressor: Callable[[str, list[dict[str, Any]]], str] | None = None,
    max_iterations: int = 6,
    min_retention_ratio: float = 0.25,
    limit: int = 5,
    stage: bool = False,
) -> list[dict[str, Any]]:
    """Build optional H1 sleep proposals for explicitly selected blocks.

    Selection is explicit because a nightly scheduler must not send a model
    over the whole corpus by accident.  Similarity, active-body reload,
    fixed-point bounds and proposal staging are delegated to the same helpers
    used by ``mm recompact``.  ``stage`` stages proposals for operator review;
    it never calls ``approve_apply``.
    """
    from .recompact_cli import compressor_for, make_recompact_proposal, stage_recompact_proposal

    selected_compressor = compressor or compressor_for("echo")
    proposals: list[dict[str, Any]] = []
    for block_id in block_ids:
        try:
            payload = make_recompact_proposal(
                workspace,
                block_id,
                compressor=selected_compressor,
                config=RecompactionConfig(max_iterations=max_iterations, min_retention_ratio=min_retention_ratio),
                limit=limit,
                dream=True,
            )
            proposals.append(stage_recompact_proposal(workspace, payload) if stage else payload)
        except (OSError, ValueError) as exc:
            proposals.append({"status": "refused", "block_id": block_id, "error": public_cause(exc), "write": "not_written"})
    metrics.inc("dream_recompaction_proposals", len(proposals))
    return proposals


# --- Pass 5: Integrity Summary ---


def _format_report_markdown(report: DreamCycleReport) -> str:
    """Format a DreamCycleReport as markdown for writing to disk."""
    lines: list[str] = [
        f"# Dream Cycle Report — {report.timestamp}",
        "",
        f"Workspace: `{report.workspace}`",
        f"Total findings: {report.total_findings}",
        "",
    ]

    _prefix_map = {"project": "PRJ", "tool": "TOOL", "person": "PER"}

    # Pass 1
    lines += ["## Pass 1: Entity Discovery", ""]
    if report.entity_proposals:
        for ep in report.entity_proposals:
            p = _prefix_map.get(ep.entity_type, "UNK")
            lines.append(f"- **{p}-{ep.slug}** ({ep.source_pattern}) in `{ep.source_file}`")
    else:
        lines.append("No untracked entities found.")
    lines.append("")

    # Pass 2
    lines += ["## Pass 2: Citation Repair", ""]
    if report.broken_citations:
        for bc in report.broken_citations:
            lines.append(f"- `{bc.cited_id}` in `{bc.source_file}` (line {bc.line_number})")
    else:
        lines.append("All citations are valid.")
    lines.append("")

    # Pass 3
    lines += ["## Pass 3: Stale Block Detection", ""]
    if report.stale_blocks:
        for sb in report.stale_blocks:
            lines.append(f"- `{sb.block_id}` in `{sb.source_file}` ({sb.days_stale}d stale)")
    else:
        lines.append("No stale blocks found.")
    lines.append("")

    # Pass 4
    lines += ["## Pass 4: Consolidation", ""]
    if report.consolidation_candidates:
        for cc in report.consolidation_candidates:
            files = ", ".join(f"`{f}`" for f in cc.source_files[:5])
            lines.append(f'- "{cc.fact_text}" ({cc.occurrences}x in {files})')
    else:
        lines.append("No consolidation candidates found.")
    lines.append("")

    # Optional H1 sleep proposals. They are intentionally described as proposals rather than findings or verified summaries.
    if report.recompaction_proposals:
        lines += ["## H1: Recompaction Proposals", ""]
        for proposal in report.recompaction_proposals:
            lines.append(
                f"- `{proposal.get('status', 'unknown')}` for {len(proposal.get('source_ids', ()))} source blocks; "
                f"input `{proposal.get('input_digest', '')}`; semantic verification not established"
            )
        lines.append("")

    # Pass 6: Auto-Repair Actions
    if report.repair_actions:
        lines += ["## Pass 6: Auto-Repair Actions", ""]
        for action in report.repair_actions:
            lines.append(f"- **[{action.action_type}]** `{action.target}`: {action.detail}")
        lines.append("")
    elif hasattr(report, "repair_actions"):
        lines += ["## Pass 6: Auto-Repair Actions", ""]
        lines.append("No auto-repair actions taken.")
        lines.append("")

    if report.errors:
        lines += ["## Errors", ""]
        lines += [f"- {err}" for err in report.errors]
        lines.append("")

    lines += ["---", f"*Generated by mind-mem dream cycle at {report.timestamp}*", ""]
    return "\n".join(lines)


def pass_integrity_summary(
    workspace: str,
    report: DreamCycleReport,
    dry_run: bool = False,
) -> str:
    """Write dream cycle summary to memory/dream-cycle-YYYY-MM-DD.md."""
    content = _format_report_markdown(report)

    if not dry_run:
        memory_dir = os.path.join(workspace, "memory")
        os.makedirs(memory_dir, exist_ok=True)
        today = datetime.now().strftime("%Y-%m-%d")
        report_path = os.path.join(memory_dir, f"dream-cycle-{today}.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(content)
        _log.info("integrity_summary_written", path=report_path)

    return content


# --- Auto-Repair (Pass 6) ---


@dataclass(frozen=True)
class RepairAction:
    """A repair action taken during auto-repair."""

    action_type: str  # "entity_created", "citation_closest_match", "truth_promoted"
    target: str
    detail: str


#: Entity type -> block-id prefix. Every value must be a prefix
#: ``corpus_registry.CORPUS_TABLE`` routes, or the block this module mints
#: cannot be written at all — see :func:`_assert_entity_prefixes_route`.
_ENTITY_PREFIX_MAP = {"project": "PRJ", "tool": "TOOL", "person": "PER"}


def _assert_entity_prefixes_route() -> None:
    """Fail at import if an entity type maps to a prefix nothing routes.

    The old code read this table with ``.get(entity_type, "UNK")`` and
    wrote ``entities/UNK-<slug>.md`` by hand, so an entity type nobody had
    given a prefix produced a file on disk and no error. Now the write goes
    through ``BlockStore.write_block``, which raises for an id it cannot
    route — and a repair pass that raises halfway through is worse than one
    that never starts. So the check runs once, here, against the registry
    that decides routing, rather than per-call against a literal.

    ``_ENTITY_GROUPS`` is the only producer of ``EntityProposal.
    entity_type``, so both directions are pinned: a group with no prefix
    row, and a prefix row the corpus table cannot route.
    """
    from .corpus_registry import BLOCK_PREFIX_MAP

    missing_group = sorted({etype for etype, _p, _i, _m in _ENTITY_GROUPS} - set(_ENTITY_PREFIX_MAP))
    if missing_group:  # pragma: no cover - import-time invariant
        raise RuntimeError(f"entity types {missing_group} have no _ENTITY_PREFIX_MAP row; the dream cycle could not write their blocks")
    unroutable = sorted(p for p in _ENTITY_PREFIX_MAP.values() if p not in BLOCK_PREFIX_MAP)
    if unroutable:  # pragma: no cover - import-time invariant
        # NOT an ``assert``: ``python -O`` strips those, and an invariant that disappears under an optimisation flag is not an invariant.
        raise RuntimeError(
            f"entity prefixes {unroutable} are not in corpus_registry.CORPUS_TABLE; write_block would refuse every block they name"
        )


_assert_entity_prefixes_route()


#: The status an auto-created entity block declares, READ OFF the one
#: table that decides it rather than spelled as a literal. AUTO_CAPTURE is
#: what the dream cycle is: text mined out of the corpus that nobody
#: reviewed. Its row is ``PENDING``, which recall withholds until a
#: governance release admits it.
_ENTITY_TIER = IngestTier.AUTO_CAPTURE
_ENTITY_STATUS_OR_NONE = INITIAL_STATUS[_ENTITY_TIER]
if _ENTITY_STATUS_OR_NONE is None:  # pragma: no cover - import-time invariant
    # An UNSTATED status is SERVABLE, so a ``None`` here would publish
    # every auto-discovered entity instead of withholding it.
    raise RuntimeError(
        f"auto-created entities are written under tier {_ENTITY_TIER!r}, which mints no "
        "initial status; an unstated status is SERVABLE, so this would publish them"
    )
ENTITY_STATUS = _ENTITY_STATUS_OR_NONE


def _create_entity_block(workspace: str, proposal: EntityProposal) -> str | None:
    """Auto-create a stub entity BLOCK from a discovery proposal.

    Returns the block id if created, ``None`` if a record already holds the
    id (also one landed after the probe: the write is create-only).

    This used to write ``entities/<PREFIX>-<slug>.md`` with a bare
    ``open(..., "w")``: a file no reader could resolve (``get_by_id``
    answered ``None``) that still inflated ``memory_count``, with no entry
    in either chain, while the ``RepairAction`` reported ``entity_created``.

    It is now one governed ``write_block`` under an ``admit_block`` scope,
    so the id the ``RepairAction`` names is the id ``get_by_id`` returns,
    the write appears in both ledgers, and the block lands ``pending`` —
    withheld from recall until a governance release admits it, which is the
    right default for text a pattern-matcher scraped out of a log.
    """
    from .block_create import create_or_none
    from .governance_gate import get_gate
    from .storage import get_block_store

    prefix = _ENTITY_PREFIX_MAP[proposal.entity_type]
    entity_id = f"{prefix}-{proposal.slug}"

    store = get_block_store(workspace)
    if store.get_by_id(entity_id) is not None:
        return None

    today = datetime.now().strftime("%Y-%m-%d")
    block = {
        "_id": entity_id,
        "Statement": f"{proposal.entity_type.capitalize()} {proposal.slug} — auto-discovered by the dream cycle; review and enrich.",
        "Date": today,
        "Status": ENTITY_STATUS.value,
        "Type": proposal.entity_type,
        "Source": f"{proposal.source_file} ({proposal.source_pattern})",
        "Excerpt": proposal.excerpt,
    }

    # Admit BEFORE the bytes land, and let a refusal propagate. There is no
    # "gate unreachable -> write anyway" fallback, for the same reason
    # session_summarizer has none: a door that writes when it cannot reach
    # the gate is a door with no gate.
    with get_gate(workspace).admit_block(
        action="WRITE",
        block_id=entity_id,
        content=str(block["Statement"]),
        tier=_ENTITY_TIER,
        actor="dream_cycle",
        target_file=os.path.join("entities", f"{proposal.entity_type}s.md"),
        metadata={"pass": "auto_repair", "entity_type": proposal.entity_type, "source_pattern": proposal.source_pattern},
    ):
        if create_or_none(store, block) is None:
            _log.warning("entity_id_taken", entity_id=entity_id)  # another writer's record keeps the id
            return None
    _log.info("entity_auto_created", entity_id=entity_id, status=ENTITY_STATUS.value)
    return entity_id


def _find_closest_block_id(cited_id: str, defined_ids: set[str]) -> str | None:
    """Find the closest defined block ID to a broken citation.

    Uses prefix matching and date proximity heuristics.
    """
    if not defined_ids:
        return None

    # Try exact prefix match (same type)
    prefix_match = re.match(r"^([A-Z]+-)", cited_id)
    if not prefix_match:
        return None
    prefix = prefix_match.group(1)
    same_type = [d for d in defined_ids if d.startswith(prefix)]
    if not same_type:
        return None

    # Try date proximity
    date_match = re.match(r"[A-Z]+-(\d{8})-", cited_id)
    if date_match:
        cited_date = date_match.group(1)
        # Find IDs with closest date
        scored: list[tuple[int, str]] = []
        for did in same_type:
            dm = re.match(r"[A-Z]+-(\d{8})-", did)
            if dm:
                diff = abs(int(cited_date) - int(dm.group(1)))
                scored.append((diff, did))
        if scored:
            scored.sort()
            return scored[0][1]

    # Fall back to alphabetically closest
    same_type.sort()
    return same_type[-1]  # most recent by convention


def _promote_to_compiled_truth(
    workspace: str,
    candidate: ConsolidationCandidate,
) -> str | None:
    """Auto-promote a consolidation candidate to a compiled truth page.

    Returns the entity_id if promoted, None if skipped.
    """
    try:
        from .compiled_truth import (
            CompiledTruthPage,
            EvidenceEntry,
            add_evidence,
            load_truth_page,
            recompile_truth,
            save_truth_page,
        )
    except ImportError:
        return None

    # Derive entity_id from the fact text (first 3 significant words)
    words = re.findall(r"[a-z0-9]+", candidate.fact_text.lower())
    significant = [w for w in words if len(w) > 2][:3]
    if not significant:
        return None
    entity_id = f"TOPIC-{'-'.join(significant)}"

    existing = load_truth_page(workspace, entity_id)
    now_iso = _utc_stamp()

    if existing is None:
        page = CompiledTruthPage(
            entity_id=entity_id,
            entity_type="topic",
            compiled_section=candidate.fact_text,
            evidence_entries=[],
            last_compiled=now_iso,
            version=1,
        )
    else:
        page = existing

    entry = EvidenceEntry(
        timestamp=now_iso,
        source=", ".join(candidate.source_files[:5]),
        observation=f"Repeated {candidate.occurrences}x: {candidate.fact_text}",
        confidence="high" if candidate.occurrences >= 5 else "medium",
        superseded=False,
    )
    page = add_evidence(page, entry)
    page = recompile_truth(page)
    save_truth_page(workspace, page)

    _log.info(
        "fact_promoted_to_truth",
        entity_id=entity_id,
        occurrences=candidate.occurrences,
    )
    return entity_id


def pass_auto_repair(
    workspace: str,
    report: DreamCycleReport,
    max_entity_creates: int = 10,
    max_promotions: int = 5,
) -> list[RepairAction]:
    """Auto-repair pass: create entities, suggest citation fixes, promote facts.

    This is the key GBrain-inspired enhancement: instead of just reporting
    findings, take action on the safe subset.

    Args:
        workspace: Root workspace directory.
        report: Dream cycle report with findings from passes 1-5.
        max_entity_creates: Max entity files to auto-create per run.
        max_promotions: Max facts to auto-promote to compiled truth per run.

    Returns:
        List of repair actions taken.
    """
    from .block_create import stored_digest

    actions: list[RepairAction] = []
    created = 0  # entity blocks auto-created for discovered entities
    for proposal in report.entity_proposals:
        if created >= max_entity_creates:
            break
        entity_id = _create_entity_block(workspace, proposal)
        if entity_id:
            actions.append(
                RepairAction(
                    action_type="entity_created",
                    target=entity_id,
                    detail=f"Created governed block {entity_id} (status {ENTITY_STATUS.value}; withheld until released;"
                    f" read back, record digest {stored_digest(workspace, entity_id)})",
                )
            )
            created += 1

    # Suggest closest match for broken citations (logged, not auto-fixed)
    if report.broken_citations:
        defined_ids = _collect_defined_ids(workspace)
        for bc in report.broken_citations:
            closest = _find_closest_block_id(bc.cited_id, defined_ids)
            if closest:
                actions.append(
                    RepairAction(
                        action_type="citation_closest_match",
                        target=bc.cited_id,
                        detail=f"In {bc.source_file}:{bc.line_number} — closest match: {closest}",
                    )
                )

    # Auto-promote consolidated facts to compiled truth pages
    promoted = 0
    for candidate in report.consolidation_candidates:
        if promoted >= max_promotions:
            break
        promoted_entity_id = _promote_to_compiled_truth(workspace, candidate)
        if promoted_entity_id:
            entity_id = promoted_entity_id
            actions.append(
                RepairAction(
                    action_type="truth_promoted",
                    target=entity_id,
                    detail=f"Promoted '{candidate.fact_text[:60]}...' ({candidate.occurrences}x)",
                )
            )
            promoted += 1

    _log.info(
        "auto_repair_complete",
        entities_created=created,
        citation_suggestions=sum(1 for a in actions if a.action_type == "citation_closest_match"),
        facts_promoted=promoted,
        total_actions=len(actions),
    )
    metrics.inc("dream_auto_repairs", len(actions))
    return actions


# --- Main entry point ---


def _online_training_enabled() -> bool:
    """Quiet probe for ``v4.online_training``.

    Delegates to ``online_trainer.is_online_training_enabled``'s resolver
    without importing that module: with the flag off the harvest module is
    never imported at all, so an OFF build is not merely inert, it is absent.
    """
    try:
        from .v4.feature_flags import is_enabled_quiet

        return is_enabled_quiet("online_training")
    except Exception:
        return False


def _read_report_instant() -> datetime:
    """THE clock read for a cycle report.

    A named module-level accessor rather than an inline ``datetime.now()``,
    for the reason :func:`mind_mem.scoring_instant._read_utc_today` gives:
    a test can break it and prove nothing else stamps a report behind its
    back.
    """
    return datetime.now()


def _pass_failed(name: str, exc: Exception) -> str:
    """Log *exc*; return the line of the report, which reaches tool callers, so it holds no host path."""
    _log.error(f"{name} failed: {exc}")
    return f"{name} failed: {public_cause(exc)}"


def run_dream_cycle(
    workspace: str,
    dry_run: bool = False,
    auto_repair: bool = False,
    lookback_days: int = 7,
    stale_days: int = 30,
    consolidation_lookback: int = 30,
    min_occurrences: int = 3,
    instant: datetime | None = None,
    recompact_ids: list[str] | None = None,
    recompact_compressor: Callable[[str, list[dict[str, Any]]], str] | None = None,
    recompact_stage: bool = False,
) -> DreamCycleReport:
    """Run all 5 enrichment passes. Errors in one pass do not block others.

    *instant* is the report's wall-clock stamp (see :mod:`mind_mem.scoring_instant`):
    omitted, exactly one clock read happens here, before any pass; supplied, the
    summary is a pure function of (workspace, instant), comparable byte for byte.
    The store starts first, so a failed encrypted start raises ``BlockStoreError``.
    """
    ws = os.path.abspath(workspace)
    corpus_store(ws)  # before any pass: a failed encrypted start refuses with no corpus file opened
    timestamp = (instant if instant is not None else _read_report_instant()).strftime("%Y-%m-%dT%H:%M:%S")
    errors: list[str] = []

    _log.info("dream_cycle_start", workspace=ws, dry_run=dry_run)

    # Pass 1: Entity Discovery
    entity_proposals: list[EntityProposal] = []
    with timed("dream_pass_entity_discovery", _log):
        try:
            entity_proposals = pass_entity_discovery(ws, lookback_days=lookback_days)
        except Exception as exc:
            msg = _pass_failed("Pass 1 (entity discovery)", exc)
            errors.append(msg)

    # Pass 2: Citation Repair
    broken_citations: list[BrokenCitation] = []
    with timed("dream_pass_citation_repair", _log):
        try:
            broken_citations = pass_citation_repair(ws)
        except Exception as exc:
            msg = _pass_failed("Pass 2 (citation repair)", exc)
            errors.append(msg)

    # Pass 3: Stale Block Detection
    stale_blocks: list[StaleBlock] = []
    with timed("dream_pass_stale_detection", _log):
        try:
            stale_blocks = pass_stale_detection(ws, stale_days=stale_days)
        except Exception as exc:
            msg = _pass_failed("Pass 3 (stale detection)", exc)
            errors.append(msg)

    # Pass 4: Consolidation
    consolidation_candidates: list[ConsolidationCandidate] = []
    with timed("dream_pass_consolidation", _log):
        try:
            consolidation_candidates = pass_consolidation(
                ws,
                lookback_days=consolidation_lookback,
                min_occurrences=min_occurrences,
            )
        except Exception as exc:
            msg = _pass_failed("Pass 4 (consolidation)", exc)
            errors.append(msg)

    # Pass 4b: online-training signal harvest (v4.online_training, OFF by
    # default). The dream cycle is where the daemon already runs periodic
    # maintenance, and draining the append-only interaction-signal ledger
    # into training tuples is maintenance of exactly that shape: bounded,
    # idempotent, resumable from a persisted cursor.
    #
    # Three things keep this honest with the flag OFF: the probe is
    # ``is_enabled_quiet`` (the loud resolver logs on a malformed config,
    # which would make the OFF build observably different), ``online_trainer``
    # is not even imported, and DreamCycleReport is untouched — no field, no
    # new line in the integrity summary, no metric. ``dry_run`` suppresses it
    # for the same reason it suppresses the summary write: the harvest
    # appends to the queue and advances the cursor.
    if not dry_run and _online_training_enabled():
        with timed("dream_pass_signal_harvest", _log):
            try:
                from .online_trainer import run_harvest_job

                harvest = run_harvest_job(ws)
                _log.info("dream_pass_signal_harvest", **{k: v for k, v in harvest.items() if k != "signal_stats"})
            except Exception as exc:
                msg = _pass_failed("Pass 4b (signal harvest)", exc)
                errors.append(msg)

    report = DreamCycleReport(
        timestamp=timestamp,
        workspace=ws,
        entity_proposals=tuple(entity_proposals),
        broken_citations=tuple(broken_citations),
        stale_blocks=tuple(stale_blocks),
        consolidation_candidates=tuple(consolidation_candidates),
        errors=tuple(errors),
    )

    # Optional H1 pass: callers name seed blocks explicitly. This keeps the
    # ordinary scheduler unchanged and prevents an accidental corpus-wide
    # model run merely because dream maintenance is enabled.
    if recompact_ids:
        with timed("dream_pass_recompaction", _log):
            proposals = pass_recompaction(
                ws,
                recompact_ids,
                compressor=recompact_compressor,
                stage=recompact_stage and not dry_run,
            )
        report = DreamCycleReport(
            timestamp=report.timestamp,
            workspace=report.workspace,
            entity_proposals=report.entity_proposals,
            broken_citations=report.broken_citations,
            stale_blocks=report.stale_blocks,
            consolidation_candidates=report.consolidation_candidates,
            recompaction_proposals=tuple(proposals),
            errors=report.errors,
        )

    # Pass 5: Integrity Summary
    with timed("dream_pass_integrity_summary", _log):
        try:
            pass_integrity_summary(ws, report, dry_run=dry_run)
        except Exception as exc:
            msg = _pass_failed("Pass 5 (integrity summary)", exc)
            errors = list(report.errors) + [msg]
            report = DreamCycleReport(
                timestamp=report.timestamp,
                workspace=report.workspace,
                entity_proposals=report.entity_proposals,
                broken_citations=report.broken_citations,
                stale_blocks=report.stale_blocks,
                consolidation_candidates=report.consolidation_candidates,
                recompaction_proposals=report.recompaction_proposals,
                errors=tuple(errors),
            )

    # Pass 6: Auto-Repair (optional)
    repair_actions: list[RepairAction] = []
    if auto_repair and not dry_run:
        with timed("dream_pass_auto_repair", _log):
            try:
                repair_actions = pass_auto_repair(ws, report)
                report = DreamCycleReport(
                    timestamp=report.timestamp,
                    workspace=report.workspace,
                    entity_proposals=report.entity_proposals,
                    broken_citations=report.broken_citations,
                    stale_blocks=report.stale_blocks,
                    consolidation_candidates=report.consolidation_candidates,
                    recompaction_proposals=report.recompaction_proposals,
                    repair_actions=tuple(repair_actions),
                    errors=report.errors,
                )
            except Exception as exc:
                msg = _pass_failed("Pass 6 (auto-repair)", exc)
                errors = list(report.errors) + [msg]
                report = DreamCycleReport(
                    timestamp=report.timestamp,
                    workspace=report.workspace,
                    entity_proposals=report.entity_proposals,
                    broken_citations=report.broken_citations,
                    stale_blocks=report.stale_blocks,
                    consolidation_candidates=report.consolidation_candidates,
                    recompaction_proposals=report.recompaction_proposals,
                    repair_actions=tuple(repair_actions),
                    errors=tuple(errors),
                )

    _log.info(
        "dream_cycle_complete",
        entities=len(entity_proposals),
        citations=len(broken_citations),
        stale=len(stale_blocks),
        consolidation=len(consolidation_candidates),
        repairs=len(repair_actions),
        errors=len(report.errors),
        total=report.total_findings,
    )
    metrics.inc("dream_cycle_runs")
    metrics.inc("dream_total_findings", report.total_findings)

    return report


# --- CLI ---


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="mind-mem Dream Cycle")
    parser.add_argument("workspace", nargs="?", default=".")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--auto-repair", action="store_true", help="Auto-create entity files, suggest citation fixes, promote facts")
    parser.add_argument(
        "--pass",
        dest="single_pass",
        default=None,
        choices=["entity_discovery", "citation_repair", "stale_detection", "consolidation"],
    )
    parser.add_argument("--lookback-days", type=int, default=7)
    parser.add_argument("--stale-days", type=int, default=30)
    parser.add_argument("--consolidation-lookback", type=int, default=30)
    parser.add_argument("--min-occurrences", type=int, default=3)
    parser.add_argument(
        "--recompact",
        action="append",
        default=[],
        metavar="BLOCK_ID",
        help="Opt-in H1 proposal pass for an active block (repeatable; never auto-applies).",
    )
    parser.add_argument(
        "--recompact-stage",
        action="store_true",
        help="Stage H1 proposals through propose_update; requires a non-dry run and still never applies.",
    )
    args = parser.parse_args()

    ws = os.path.abspath(args.workspace)
    from .storage.corpus_files import cli_door

    with cli_door(ws):  # a failed encrypted start: ERROR, the cause and the workspace on stderr, exit 1
        print(f"mind-mem dream cycle: {ws}")
        if args.dry_run:
            print("  (dry-run mode)")
        print()

        if args.single_pass:
            dispatch: dict[str, Callable[[], list[Any]]] = {
                "entity_discovery": lambda: pass_entity_discovery(ws, lookback_days=args.lookback_days),
                "citation_repair": lambda: pass_citation_repair(ws),
                "stale_detection": lambda: pass_stale_detection(ws, stale_days=args.stale_days),
                "consolidation": lambda: pass_consolidation(
                    ws,
                    lookback_days=args.consolidation_lookback,
                    min_occurrences=args.min_occurrences,
                ),
            }
            results = dispatch[args.single_pass]()
            print(f"{args.single_pass}: {len(results)} result(s)")
            for r in results:
                print(f"  {r}")
            return

        report = run_dream_cycle(
            ws,
            dry_run=args.dry_run,
            auto_repair=args.auto_repair,
            lookback_days=args.lookback_days,
            stale_days=args.stale_days,
            consolidation_lookback=args.consolidation_lookback,
            min_occurrences=args.min_occurrences,
            recompact_ids=args.recompact,
            recompact_stage=args.recompact_stage,
        )
        labels = [
            ("Entity Discovery", len(report.entity_proposals)),
            ("Citation Repair", len(report.broken_citations)),
            ("Stale Detection", len(report.stale_blocks)),
            ("Consolidation", len(report.consolidation_candidates)),
        ]
        for label, count in labels:
            print(f"  {label}: {count}")
        if report.repair_actions:
            print(f"  Auto-Repairs: {len(report.repair_actions)}")
            for action in report.repair_actions:
                print(f"    [{action.action_type}] {action.target}: {action.detail}")
        if report.recompaction_proposals:
            print(f"  Recompaction proposals: {len(report.recompaction_proposals)} (review required; never auto-applied)")
        print(f"  Summary: {'written' if not args.dry_run else 'dry-run'}")
        print(f"\nTotal findings: {report.total_findings}")
        if report.errors:
            for err in report.errors:
                print(f"  ERROR: {err}")


if __name__ == "__main__":
    main()
