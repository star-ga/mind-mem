#!/usr/bin/env python3
# Copyright 2026 STARGA, Inc.
"""Split a single-file ``CHANGELOG.md`` into the layout of ``changelog_layout``.

Each tagged section moves byte for byte to ``changelog/v<version>.md`` (a
section over the line limit goes to ``changelog/v<version>/part-<n>.md``, cut
only at a ``### `` line, or at a top-level list item when one ``### `` block is
over the limit). Consecutive sections of one version share one file. The
pre-fork section goes to ``changelog/pre-fork.md``. Each top-level list item of
``[Unreleased]`` becomes one fragment under ``changelog/unreleased/``. Then the
index is written. The script refuses to run when ``changelog/`` already holds a
release, so it cannot split twice.

Usage::

    python3 scripts/changelog_split.py [--map MAP.tsv]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import changelog_layout as layout  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_VERSION_RE = re.compile(r"^## \[?v?(\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?)[\] ]")
_CUT_RE = re.compile(r"[.,;:](?=\s|$)")
UNRELEASED_README = """# Unreleased changes

Each file in this folder is one change for the next release. Line 1 is
`### <Category> — <title>`; the rule is in
[docs/changelog-format.md](../../docs/changelog-format.md).
"""

Row = tuple[str, int, int, str, int, int]


def _sections(lines: list[str]) -> list[tuple[int, int]]:
    """``(start, end)`` line indexes of the header and of every ``## `` section."""
    starts = [i for i, line in enumerate(lines) if line.startswith("## ")]
    bounds = [0, *starts, len(lines)]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def _name(heading: str) -> str:
    if heading.startswith("## Pre-fork"):
        return "pre-fork"
    match = _VERSION_RE.match(heading)
    if match is None:
        raise SystemExit(f"no version in heading {heading.strip()!r}: add a rule before splitting")
    return "v" + match.group(1)


def _cut_points(lines: list[str], start: int, end: int, prefix: str) -> list[int]:
    return [i for i in range(start + 1, end) if lines[i].startswith(prefix)]


def _blocks(lines: list[str], start: int, end: int) -> list[tuple[int, int]]:
    """Cut a release into blocks at ``### `` lines; cut an oversized block at list items."""
    cuts = [start, *_cut_points(lines, start, end, "### "), end]
    out: list[tuple[int, int]] = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a <= layout.MAX_LINES:
            out.append((a, b))
            continue
        items = [a, *_cut_points(lines, a, b, "- "), b]
        out.extend(zip(items, items[1:]))
    if any(b - a > layout.MAX_LINES for a, b in out):
        raise SystemExit(f"lines {start + 1}-{end}: a block over {layout.MAX_LINES} lines has no cut point")
    return out


def _pack(blocks: list[tuple[int, int]]) -> list[tuple[int, int]]:
    parts: list[tuple[int, int]] = []
    for a, b in blocks:
        if parts and b - parts[-1][0] <= layout.MAX_LINES:
            parts[-1] = (parts[-1][0], b)
        else:
            parts.append((a, b))
    return parts


def _write(path: Path, lines: list[str], start: int, end: int, rows: list[Row], root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines[start:end]), encoding="utf-8", newline="")
    rows.append(("CHANGELOG.md", start + 1, end, path.relative_to(root).as_posix(), 1, end - start))


def _split_history(lines: list[str], sections: list[tuple[int, int]], root: Path, rows: list[Row]) -> None:
    groups: list[tuple[str, int, int]] = []
    for start, end in sections:
        name = _name(lines[start])
        if groups and groups[-1][0] == name:
            groups[-1] = (name, groups[-1][1], end)
        elif any(g[0] == name for g in groups):
            raise SystemExit(f"{name}: two sections that are not consecutive")
        else:
            groups.append((name, start, end))
    base = root / layout.CHANGELOG_DIR
    for name, start, end in groups:
        if end - start <= layout.MAX_LINES:
            _write(base / f"{name}.md", lines, start, end, rows, root)
            continue
        for n, (a, b) in enumerate(_pack(_blocks(lines, start, end)), 1):
            _write(base / name / f"part-{n}.md", lines, a, b, rows, root)


def title_of(item: str) -> str:
    """The first clause of a list item: up to ``. , ; :`` outside brackets and code."""
    text = " ".join(item.split()).removeprefix("- ")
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
    """Plain words of a title: text in round brackets is dropped, at most eight words."""
    plain = re.sub(r"\([^)]*\)", " ", title)
    words = re.findall(r"[a-z0-9]+", plain.lower())
    return "-".join(words[:8]) or "entry"


def _items(lines: list[str], start: int, end: int) -> list[tuple[str, int, int]]:
    """``(category, first, end)`` of every top-level list item; an "Upgrade note" item joins the one before."""
    out: list[tuple[str, int, int]] = []
    category = ""
    for i in range(start + 1, end):
        line = lines[i]
        if line.startswith("### "):
            category = line[4:].strip()
        elif line.startswith("- ") and out and line.startswith("- Upgrade note"):
            continue
        elif line.startswith("- "):
            if category not in layout.CATEGORIES:
                raise SystemExit(f"line {i + 1}: category {category!r} is not in the closed list")
            out.append((category, i, i))
        elif line.strip() and not line.startswith(("  ", "\t")):
            raise SystemExit(f"line {i + 1}: text outside a list item in [Unreleased]")
    ends = [it[1] for it in out[1:]] + [end]
    trimmed = []
    for (category, first, _), stop in zip(out, ends):
        while stop > first + 1 and (not lines[stop - 1].strip() or lines[stop - 1].startswith("### ")):
            stop -= 1
        trimmed.append((category, first, stop))
    return trimmed


def _split_unreleased(lines: list[str], start: int, end: int, root: Path, rows: list[Row]) -> None:
    folder = root / layout.UNRELEASED_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "README.md").write_text(UNRELEASED_README, encoding="utf-8")
    for category, first, stop in _items(lines, start, end):
        title = title_of("".join(lines[first:stop]))
        path = folder / f"{category.lower()}-{slug_of(title)}.md"
        if path.exists():
            raise SystemExit(f"{path.name}: two changes have the same slug")
        path.write_text(f"### {category} — {title}\n\n" + "".join(lines[first:stop]), encoding="utf-8", newline="")
        rows.append(("CHANGELOG.md", first + 1, stop, path.relative_to(root).as_posix(), 3, stop - first + 2))


def split(root: Path) -> list[Row]:
    source = root / "CHANGELOG.md"
    base = root / layout.CHANGELOG_DIR
    if base.is_dir() and any(p.name != "unreleased" for p in base.iterdir()):
        raise SystemExit(f"{base} already holds the split layout; refusing to split twice")
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    sections = _sections(lines)[1:]
    if not sections or lines[sections[0][0]].strip() != "## [Unreleased]":
        raise SystemExit("CHANGELOG.md has no '## [Unreleased]' section first")
    rows: list[Row] = []
    _split_unreleased(lines, *sections[0], root, rows)
    _split_history(lines, sections[1:], root, rows)
    source.write_text(layout.render_index(root), encoding="utf-8")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--map", type=Path, help="write the old-to-new line map to this TSV file")
    args = ap.parse_args(argv)
    rows = split(ROOT)
    if args.map:
        args.map.write_text("".join("\t".join(str(c) for c in row) + "\n" for row in rows), encoding="utf-8")
    print(f"split CHANGELOG.md into {len(rows)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
