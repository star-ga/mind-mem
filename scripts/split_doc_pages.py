# Copyright 2026 STARGA, Inc.
"""Plan the split of a large reference document into pages of a folder.

A ``## `` section in ``keep`` stays in the document. Each other ``## `` section
goes to the page that the literal table names; a heading with no row fails
closed. Every heading that moves stays in the document with one line that links
to it on its page, so a link to the old place still finds it. A page over the
line limit is continued in ``<page>-2.md``, cut only at a heading.

A row may name a heading that the document does not have (yet): it is not used.
"""

from __future__ import annotations

from dataclasses import dataclass

from doc_md import MAX_LINES, headings, target_from


@dataclass(frozen=True)
class Layout:
    source: str  # the document that stays as the index
    folder: str  # the folder of the pages
    title: str  # the name of the index in the back link
    keep: tuple[str, ...]  # headings that stay in the document
    pages: dict[str, tuple[str, ...]]  # page name -> its headings


LAYOUTS: tuple[Layout, ...] = (
    Layout(
        source="docs/cli-reference.md",
        folder="docs/cli",
        title="CLI reference",
        keep=("## Command index", "## Global options"),
        pages={
            "receipts": ("## Local retrieval receipts",),
            "core": ("## Core commands",),
            "signing": ("## Model checkpoint signing",),
            "debug": ("## Debug visualization commands (v3.2.0)",),
            "subcommands": (
                "## Evidence-chain subcommands (5.0.2)",
                "## Block-kind subcommands (5.0.1)",
                "## Vault subcommands",
                "## Skill subcommands",
                "## MIC/MAP subcommands (v3.8.11)",
            ),
            "bootstrap": ("## `mind-mem-bootstrap` — one-shot corpus backfill (5.0.1)",),
            "graph": ("## mm graph-resolve", "## mm graph-shapes"),
            "bench": ("## Parity corpus", "## `mind-mem-bench-ab` baseline and non-inferiority"),
        },
    ),
    Layout(
        source="docs/configuration.md",
        folder="docs/configuration",
        title="configuration reference",
        keep=("## Full Configuration",),
        pages={
            "auth-and-block-store": ("## Auth Settings (v3.2.0)", "## Block Store Settings (v3.2.0)"),
            "general-and-recall": ("## General Settings", "## Recall Settings", "## Categories", "## Prompts"),
            "extraction-and-ingest": (
                "## Extraction (LLM Backend)",
                "## Entity resolution",
                "## Proposal Budget",
                "## Compaction",
                "## Auto-Ingest",
                "## Streaming Ingest Rate Limit",
                "## Limits",
                "## Quality gate",
            ),
            "storage-backend": (
                "## Block Store (Storage Backend)",
                "## Environment Variables",
                "## Bench baseline",
                "## MIND Kernel Configuration",
            ),
            "examples": ("## Example Configurations",),
            "cache-and-data-policy": (
                "## Distributed Recall Cache (v3.2.0+)",
                "## Redaction Detectors (`v4.redaction`)",
                "## Compliance export (`v4.compliance_export`)",
                "## Provenance policy (`v4.provenance`)",
                "## Session lineage (`v4.session_lineage`)",
                "## Producer Backpressure (`v4.backpressure`)",
                "## Structure-Aware Chunk Scoring (`retrieval.smart_chunking`)",
            ),
            "ingest-ledger-observability": (
                "## Multimodal Inbox Drops (`v4.multi_modal`)",
                "## Local media reader (`media_reader`)",
                "## Tier-Aware Retrieval Scoring — removed (RA.0)",
                "## Tier ladder",
                "## Served-Set Ledger (RA.1)",
                "## Observability Settings",
                "## Served-run outcome attribution",
            ),
            "abstention-reliability-webhook": (
                "## Computed abstention (`recall.abstention`)",
                "## LLM Reliability Profile (`v4.llm_noise_profile`)",
                "## Model Reliability Score (`mrs`)",
                "## Webhook Ingest Door (`v4.ingest_serve`)",
            ),
            "recall-and-models": (
                "## Structure-First Recall (`retrieval.structure_first`)",
                "## Recall Replay Sample (`recall.replay_sample`)",
                "## Discovery Document (`discovery.public_keys`)",
                "## Model Audit Shape Checks (`MIND_MEM_SHAPE_CHECKS`)",
            ),
            "other-flags": ("## Other v4 flags", "## code owed"),
        },
    ),
)


@dataclass(frozen=True)
class Chunk:
    """One heading with its text, up to the next heading of any level."""

    start: int
    body_end: int  # after its last line that is not blank
    end: int  # after its trailing blank lines
    anchor: str  # in the document
    page: str  # "" when the chunk stays


def chunks(layout: Layout, lines: list[str]) -> list[Chunk]:
    table = {heading: page for page, rows in layout.pages.items() for heading in rows}
    found = headings(lines)
    missing = [h.line for h in found if h.level == 2 and h.line not in layout.keep and h.line not in table]
    if missing:
        rows = "; ".join(repr(h) for h in missing)
        raise SystemExit(
            f"{layout.source}: no page for {rows}. Add each to a page (or to 'keep') in scripts/split_doc_pages.py, then run again."
        )
    out, page = [], ""
    for n, head in enumerate(found):
        end = found[n + 1].index if n + 1 < len(found) else len(lines)
        if head.level <= 2:
            page = table.get(head.line, "") if head.level == 2 else ""
        body_end = end
        while body_end > head.index + 1 and not lines[body_end - 1].strip():
            body_end -= 1
        out.append(Chunk(head.index, body_end, end, head.anchor, page))
    return out


def _back_link(layout: Layout, path: str) -> str:
    return f"[Back to the {layout.title}]({target_from(path, layout.source, '')})\n"


def _sections(found: list[Chunk], lines: list[str]) -> list[list[Chunk]]:
    """The chunks of one page, grouped by their ``## `` section."""
    groups: list[list[Chunk]] = []
    for chunk in found:
        if lines[chunk.start].startswith("## ") or not groups:
            groups.append([])
        groups[-1].append(chunk)
    return groups


def _page_files(layout: Layout, name: str, found: list[Chunk], lines: list[str]) -> list[tuple[str, list[Chunk]]]:
    """Pack the chunks of one page into files of at most ``MAX_LINES`` lines."""
    room = MAX_LINES - 1  # the back link; each chunk pays for the blank line before it
    cost = lambda part: sum(c.body_end - c.start + 1 for c in part)  # noqa: E731
    files: list[list[Chunk]] = [[]]
    for section in _sections(found, lines):
        for unit in [section] if cost(section) <= room else [[c] for c in section]:
            if cost(unit) > room:
                raise SystemExit(f"{layout.source}:{unit[0].start + 1}: this block is over {MAX_LINES} lines; add a heading in it")
            if files[-1] and cost(files[-1]) + cost(unit) > room:
                files.append([])
            files[-1].extend(unit)
    stem = f"{layout.folder}/{name}"
    return [(f"{stem}.md" if n == 1 else f"{stem}-{n}.md", part) for n, part in enumerate(files, 1)]


def plan(layout: Layout, lines: list[str]) -> dict[str, list]:
    """``{path: parts}``: added text (``str``) and moved text (``(start, end)`` of source lines)."""
    found = chunks(layout, lines)
    if not any(c.page for c in found):
        raise SystemExit(f"{layout.source}: no section moves")
    out: dict[str, list] = {}
    for name in layout.pages:
        mine = [c for c in found if c.page == name]
        if not mine:
            continue
        for path, part in _page_files(layout, name, mine, lines):
            parts: list = [_back_link(layout, path)]
            for chunk in part:
                parts += ["\n", (chunk.start, chunk.body_end)]
            out[path] = parts
    where = {part[0]: path for path, parts in out.items() for part in parts if isinstance(part, tuple)}
    index: list = [(0, found[0].start)]
    for chunk in found:
        if chunk.page:
            path = where[chunk.start]
            index += [(chunk.start, chunk.start + 1), ("stub", chunk.start, path), (chunk.body_end, chunk.end)]
        else:
            index.append((chunk.start, chunk.end))
    out[layout.source] = index
    return out
