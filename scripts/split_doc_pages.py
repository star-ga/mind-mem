#!/usr/bin/env python3
# Copyright 2026 STARGA, Inc.
"""Move the ``##`` sections of a large reference document to pages of a folder.

Each moved section goes whole and byte-equal to the page that the literal
table below names. The source file keeps its path, its intro and the sections
in ``KEEP``, and gets a table of pages. A heading with no row fails closed, a
row with no heading fails closed, and the sections of one page must be
consecutive. Only relative link targets change, so that each one still points
at the same file from the deeper folder; links from other documents to an
anchor of a moved section are pointed at the page.

Usage::

    python3 scripts/split_doc_pages.py cli
    python3 scripts/split_doc_pages.py configuration
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_PAGE_LINES = 300


@dataclass(frozen=True)
class Layout:
    source: str  # the document that becomes the index
    folder: str  # the folder of the pages
    title: str  # the name of the index in the back link
    keep: tuple[str, ...]  # headings that stay in the index
    pages: dict[str, str]  # heading -> page file name


LAYOUTS: dict[str, Layout] = {
    "cli": Layout(
        source="docs/cli-reference.md",
        folder="docs/cli",
        title="CLI reference",
        keep=("## Command index", "## Global options"),
        pages={
            "## Local retrieval receipts": "receipts.md",
            "## Core commands": "core.md",
            "## Debug visualization commands (v3.2.0)": "debug.md",
            "## Evidence-chain subcommands (5.0.2)": "subcommands.md",
            "## Block-kind subcommands (5.0.1)": "subcommands.md",
            "## Vault subcommands": "subcommands.md",
            "## Skill subcommands": "subcommands.md",
            "## MIC/MAP subcommands (v3.8.11)": "subcommands.md",
            "## `mind-mem-bootstrap` — one-shot corpus backfill (5.0.1)": "bootstrap.md",
        },
    ),
    "configuration": Layout(
        source="docs/configuration.md",
        folder="docs/configuration",
        title="configuration reference",
        keep=("## Full Configuration",),
        pages={
            "## Auth Settings (v3.2.0)": "auth-and-block-store.md",
            "## Block Store Settings (v3.2.0)": "auth-and-block-store.md",
            "## General Settings": "general-and-recall.md",
            "## Recall Settings": "general-and-recall.md",
            "## Categories": "general-and-recall.md",
            "## Prompts": "general-and-recall.md",
            "## Extraction (LLM Backend)": "extraction-and-ingest.md",
            "## Proposal Budget": "extraction-and-ingest.md",
            "## Compaction": "extraction-and-ingest.md",
            "## Auto-Ingest": "extraction-and-ingest.md",
            "## Streaming Ingest Rate Limit": "extraction-and-ingest.md",
            "## Limits": "extraction-and-ingest.md",
            "## Block Store (Storage Backend)": "storage-backend.md",
            "## Environment Variables": "storage-backend.md",
            "## MIND Kernel Configuration": "storage-backend.md",
            "## Example Configurations": "examples.md",
            "## Distributed Recall Cache (v3.2.0+)": "cache-and-data-policy.md",
            "## Redaction Detectors (`v4.redaction`)": "cache-and-data-policy.md",
            "## Compliance export (`v4.compliance_export`)": "cache-and-data-policy.md",
            "## Provenance policy (`v4.provenance`)": "cache-and-data-policy.md",
            "## Producer Backpressure (`v4.backpressure`)": "cache-and-data-policy.md",
            "## Structure-Aware Chunk Scoring (`retrieval.smart_chunking`)": "cache-and-data-policy.md",
            "## Multimodal Inbox Drops (`v4.multi_modal`)": "ingest-ledger-observability.md",
            "## Tier-Aware Retrieval Scoring — removed (RA.0)": "ingest-ledger-observability.md",
            "## Served-Set Ledger (RA.1)": "ingest-ledger-observability.md",
            "## Observability Settings": "ingest-ledger-observability.md",
            "## Served-run outcome attribution": "ingest-ledger-observability.md",
            "## Computed abstention (`recall.abstention`)": "abstention-reliability-webhook.md",
            "## LLM Reliability Profile (`v4.llm_noise_profile`)": "abstention-reliability-webhook.md",
            "## Model Reliability Score (`mrs`)": "abstention-reliability-webhook.md",
            "## Webhook Ingest Door (`v4.ingest_serve`)": "abstention-reliability-webhook.md",
        },
    ),
}

_LINK_RE = re.compile(r"(\]\()([^)\s]+)(\))")


def sections(lines: list[str]) -> list[tuple[str, int, int]]:
    """``(heading, start, end)`` of each ``## `` section outside a code fence; index 0 is the intro."""
    starts, fenced = [], False
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and line.startswith("## "):
            starts.append(i)
    bounds = [0, *starts, len(lines)]
    return [(lines[a].rstrip("\n") if a in starts else "", a, b) for a, b in zip(bounds, bounds[1:])]


def anchor(heading: str) -> str:
    """The anchor that GitHub gives a heading."""
    text = heading.lstrip("#").strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def relink(line: str, old_dir: str, new_dir: str) -> str:
    """Point each relative link target of ``line`` at the same file from ``new_dir``."""

    def fix(match: re.Match[str]) -> str:
        target = match.group(2)
        if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
            return match.group(0)
        path, sep, frag = target.partition("#")
        moved = os.path.relpath(os.path.normpath(os.path.join(old_dir, path)), new_dir)
        return match.group(1) + moved + sep + frag + match.group(3)

    return _LINK_RE.sub(fix, line)


def plan(layout: Layout, lines: list[str]) -> tuple[list[tuple[str, int, int]], dict[str, list[tuple[str, int, int]]]]:
    """Split the sections into kept ones and pages; fail closed on any mismatch with the table."""
    found = sections(lines)[1:]
    headings = [h for h, _, _ in found]
    missing = [h for h in headings if h not in layout.keep and h not in layout.pages]
    stale = [h for h in [*layout.keep, *layout.pages] if h not in headings]
    if missing or stale:
        raise SystemExit(f"{layout.source}: headings with no row {missing}; rows with no heading {stale}")
    kept = [s for s in found if s[0] in layout.keep]
    if kept != found[: len(kept)]:
        raise SystemExit(f"{layout.source}: a kept section comes after a moved one")
    pages: dict[str, list[tuple[str, int, int]]] = {}
    order: list[str] = []
    for section in found[len(kept) :]:
        page = layout.pages[section[0]]
        if page in pages and order[-1] != page:
            raise SystemExit(f"{page}: its sections are not consecutive in {layout.source}")
        if page not in pages:
            order.append(page)
        pages.setdefault(page, []).append(section)
    return kept, pages


def split(name: str) -> None:
    layout = LAYOUTS[name]
    source = ROOT / layout.source
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    kept, pages = plan(layout, lines)
    folder = ROOT / layout.folder
    if folder.exists():
        raise SystemExit(f"{layout.folder} exists; refusing to split twice")
    folder.mkdir(parents=True)
    old_dir = os.path.dirname(layout.source)
    back = os.path.relpath(layout.source, layout.folder)
    rows = []
    for page, secs in pages.items():
        body = [relink(line, old_dir, layout.folder) for _, a, b in secs for line in lines[a:b]]
        text = f"[Back to the {layout.title}]({back})\n\n" + "".join(body)
        if len(text.splitlines()) > MAX_PAGE_LINES:
            raise SystemExit(f"{layout.folder}/{page}: over {MAX_PAGE_LINES} lines at the split")
        (folder / page).write_text(text, encoding="utf-8", newline="")
        titles = "; ".join(h.removeprefix("## ") for h, _, _ in secs)
        rows.append(f"| [{page}]({os.path.basename(layout.folder)}/{page}) | {titles.replace('|', '/')} |\n")
    end = kept[-1][2] if kept else sections(lines)[0][2]
    head = "".join(lines[:end])
    table = ["## Pages\n", "\n", "| Page | Sections |\n", "| --- | --- |\n", *rows]
    source.write_text(head + "".join(table), encoding="utf-8", newline="")
    _relink_inbound(layout, pages)
    print(f"{layout.source}: {len(pages)} pages in {layout.folder}/")


def _relink_inbound(layout: Layout, pages: dict[str, list[tuple[str, int, int]]]) -> None:
    """Point links from other tracked documents to an anchor of a moved section at its page."""
    where = {anchor(h): page for page, secs in pages.items() for h, _, _ in secs}
    name = os.path.basename(layout.source)
    files = subprocess.run(
        ["git", "ls-files", "*.md"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout.split()
    for rel in files:
        if rel.startswith("changelog/") or rel in ("ROADMAP.md", "ANATOMY.md", layout.source):
            continue
        path = ROOT / rel
        text = path.read_text(encoding="utf-8")

        def fix(match: re.Match[str], rel: str = rel) -> str:
            target = match.group(2)
            base, sep, frag = target.partition("#")
            resolved = os.path.normpath(os.path.join(os.path.dirname(rel), base))
            if not sep or os.path.basename(base) != name or resolved != layout.source or frag not in where:
                return match.group(0)
            page = os.path.join(layout.folder, where[frag])
            return match.group(1) + os.path.relpath(page, os.path.dirname(rel) or ".") + "#" + frag + match.group(3)

        new = _LINK_RE.sub(fix, text)
        if new != text:
            path.write_text(new, encoding="utf-8", newline="")
            print(f"  relinked {rel}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("document", choices=sorted(LAYOUTS))
    split(ap.parse_args(argv).document)
    return 0


if __name__ == "__main__":
    sys.exit(main())
