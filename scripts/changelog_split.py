# Copyright 2026 STARGA, Inc.
"""Plan the split of a single-file ``CHANGELOG.md`` into the layout of ``changelog_layout``.

Each tagged section moves whole to ``changelog/v<version>.md`` (a section over
the line limit goes to ``changelog/v<version>/part-<n>.md``, cut only at a
``### `` line, or at a top-level list item when one ``### `` block is over the
limit). Consecutive sections of one version share one file. The pre-fork section
goes to ``changelog/pre-fork.md``. Each top-level list item of ``[Unreleased]``
becomes one fragment under ``changelog/unreleased/``. Nothing is written here:
``scripts/split_docs.py`` checks the plan and writes it.
"""

from __future__ import annotations

import re

import changelog_layout as layout
from doc_md import MAX_LINES, headings, prose
from public_text_rules import ASSISTANT_NAME

_VERSION_RE = re.compile(r"^## \[?v?(\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?)[\] ]")
_CUT_RE = re.compile(r"[.,;:](?=\s|$)")

#: A planned file: a list of added text (``str``) and moved text (``(start, end)`` of source lines).
Parts = list["str | tuple[int, int]"]


def title_of(item: str) -> str:
    """The first clause of a list item: up to ``. , ; :`` outside brackets and code."""
    text = " ".join(item.split()).removeprefix("- ").replace("**", "")
    depth, code = 0, False
    for i, ch in enumerate(text):
        if ch == "`":
            code = not code
        elif not code and ch in "([":
            depth += 1
        elif not code and ch in ")]":
            depth = max(0, depth - 1)
        elif not code and depth == 0 and _CUT_RE.match(text, i):
            return text[:i]
    return text.rstrip(".")


def slug_of(title: str) -> str:
    """Plain words of a title: text in round brackets is dropped, at most eight words.

    A word that the public-text gate refuses in a file name is left out.
    """
    plain = re.sub(r"\([^)]*\)", " ", title)
    words = [w for w in re.findall(r"[a-z0-9]+", plain.lower()) if not ASSISTANT_NAME.search(w)]
    return "-".join(words[:8]) or "entry"


def unreleased_items(lines: list[str], start: int, end: int) -> list[tuple[str, int, int, bool]]:
    """``(category, first, end, titled)`` of each entry of ``[Unreleased]``.

    Under a plain ``### <Category>`` each top-level list item is one entry (an
    "Upgrade note" item joins the one before). A ``### <Category> — <title>``
    heading is one entry with its heading and all of its text.
    """
    marks: list[tuple[int, str, bool]] = []  # the first line of each entry, and of each plain heading
    ends: list[int] = []
    category, titled = "", False
    for i in range(start + 1, end):
        line = lines[i]
        if line.startswith("### "):
            category, dash, _ = line[4:].strip().partition(" — ")
            titled = bool(dash)
            ends.append(i)
        elif titled or (line.startswith("- Upgrade note") and marks):
            continue
        elif not line.startswith("- "):
            if line.strip() and not (marks and line.startswith(("  ", "\t"))):
                raise SystemExit(
                    f"CHANGELOG.md:{i + 1}: text of [Unreleased] outside an entry: put it under a "
                    "'### <Category> — <title>' heading, or into the section of a release"
                )
            continue
        if not (titled and line.startswith("### ")) and not line.startswith("- "):
            continue
        if category not in layout.CATEGORIES:
            raise SystemExit(f"CHANGELOG.md:{i + 1}: category {category!r} is not in the closed list")
        marks.append((i, category, titled))
        ends.append(i)
    items = []
    for first, category, titled in marks:
        stop = min((e for e in ends if e > first), default=end)
        while stop > first + 1 and not lines[stop - 1].strip():
            stop -= 1
        items.append((category, first, stop, titled))
    return items


def _fragments(lines: list[str], start: int, end: int) -> dict[str, Parts]:
    out: dict[str, Parts] = {}
    for category, first, stop, titled in unreleased_items(lines, start, end):
        title = lines[first].strip().partition(" — ")[2] if titled else title_of("".join(lines[first:stop]))
        base = f"{layout.UNRELEASED_DIR}/{category.lower()}-{slug_of(title)}"
        path, n = f"{base}.md", 1
        while path in out:
            n += 1
            path = f"{base}-{n}.md"
        out[path] = [(first, stop)] if titled else [f"### {category} — {title}\n\n", (first, stop)]
    return out


def _name(heading: str) -> str:
    if heading.startswith("## Pre-fork"):
        return "pre-fork"
    match = _VERSION_RE.match(heading)
    if match is None:
        raise SystemExit(f"CHANGELOG.md: no version in heading {heading.strip()!r}: add a rule before splitting")
    return "v" + match.group(1)


def _cuts(lines: list[str], start: int, end: int) -> list[tuple[int, int]]:
    """Cut a release at ``### `` lines; cut a block over the limit at list items."""
    open_lines = {i for i, _ in prose(lines)}
    marks = [i for i in range(start + 1, end) if i in open_lines and lines[i].startswith("### ")]
    edges = [start, *marks, end]
    out: list[tuple[int, int]] = []
    for a, b in zip(edges, edges[1:]):
        if b - a <= MAX_LINES:
            out.append((a, b))
            continue
        items = [a, *(i for i in range(a + 1, b) if i in open_lines and lines[i].startswith("- ")), b]
        out.extend(zip(items, items[1:]))
    if any(b - a > MAX_LINES for a, b in out):
        raise SystemExit(f"CHANGELOG.md:{start + 1}: one block of this release is over {MAX_LINES} lines and has no cut point")
    return out


def _pack(blocks: list[tuple[int, int]]) -> list[tuple[int, int]]:
    parts: list[tuple[int, int]] = []
    for a, b in blocks:
        if parts and b - parts[-1][0] <= MAX_LINES:
            parts[-1] = (parts[-1][0], b)
        else:
            parts.append((a, b))
    return parts


def open_section(lines: list[str]) -> tuple[int, int]:
    """``(first, end)`` of ``[Unreleased]``; empty when the first section is a release, as in the tree of a release."""
    starts = [h.index for h in headings(lines) if h.level == 2]
    if not starts:
        raise SystemExit("CHANGELOG.md has no '## ' section")
    if lines[starts[0]].strip() != "## [Unreleased]":
        return starts[0], starts[0]
    return starts[0], starts[1] if len(starts) > 1 else len(lines)


def plan(lines: list[str]) -> dict[str, Parts]:
    """``{path: parts}`` of every file that takes text of ``CHANGELOG.md`` (lines with their ends)."""
    first, released = open_section(lines)
    if "".join(lines[:first]) != layout.SOURCE_HEADER:
        raise SystemExit("CHANGELOG.md: the text above the first section changed; put it in changelog_layout.SOURCE_HEADER")
    edges = [*(h.index for h in headings(lines) if h.level == 2 and h.index >= released), len(lines)]
    out = _fragments(lines, first, released)
    groups: list[tuple[str, int, int]] = []
    for start, end in zip(edges, edges[1:]):
        name = _name(lines[start])
        if groups and groups[-1][0] == name:
            groups[-1] = (name, groups[-1][1], end)
        elif any(g[0] == name for g in groups):
            raise SystemExit(f"CHANGELOG.md: {name} has two sections that are not consecutive")
        else:
            groups.append((name, start, end))
    order = [name for name, _, _ in groups]
    if order != sorted(order, key=layout.sort_key, reverse=True):
        raise SystemExit("CHANGELOG.md: the releases are not newest first, so the index would change their order")
    for name, start, end in groups:
        base = f"{layout.CHANGELOG_DIR}/{name}"
        if end - start <= MAX_LINES:
            out[f"{base}.md"] = [(start, end)]
            continue
        for n, span in enumerate(_pack(_cuts(lines, start, end)), 1):
            out[f"{base}/part-{n}.md"] = [span]
    return out
