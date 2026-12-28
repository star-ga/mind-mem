#!/usr/bin/env python3
# Copyright 2026 STARGA, Inc.
"""Write ``CHANGELOG.md`` and the list of unreleased entries, or cut a release.

Usage::

    python3 scripts/changelog_index.py                 # rewrite both lists
    python3 scripts/changelog_index.py --check         # exit 1 when one is stale
    python3 scripts/changelog_index.py --release 5.1.0 --date 2026-12-31

``--release`` moves each fragment of ``changelog/unreleased/`` with ``git mv``
to ``changelog/v<version>/``, writes ``README.md`` there (the release heading
and one link for each fragment, by category), and rewrites both lists.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import changelog_layout as layout  # noqa: E402
from doc_md import Tree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_RELEASE_RE = re.compile(r"^\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def rendered(tree: Tree) -> dict[str, str]:
    """``{path: text}`` of the two generated lists."""
    return {layout.CHANGELOG: layout.render_index(tree), layout.UNRELEASED_README: layout.render_unreleased(tree)}


def stale(tree: Tree) -> list[str]:
    return [p for p, text in rendered(tree).items() if not tree.is_file(p) or tree.read(p) != text]


def _write(root: Path) -> None:
    for rel, text in rendered(Tree(root)).items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(text.encode("utf-8"))


def release_readme(version: str, date: str, moved: list[Path]) -> str:
    """The README of a release folder: the heading and one linked line for each fragment."""
    by_category: dict[str, list[tuple[str, str]]] = {}
    for path in moved:
        match = layout.FRAGMENT_RE.match(path.read_text(encoding="utf-8").split("\n", 1)[0])
        if match is None:
            raise SystemExit(f"{path.name}: line 1 is not '### <Category> — <title>'")
        by_category.setdefault(match.group(1), []).append((match.group(2), path.name))
    lines = [f"## [{version}] - {date}", ""]
    for category in layout.CATEGORIES:
        if category in by_category:
            lines += [f"### {category}", ""]
            lines += [f"- [{title}]({name})" for title, name in by_category[category]]
            lines.append("")
    return "\n".join(lines)


def cut_release(root: Path, version: str, date: str) -> list[Path]:
    """Move every fragment into ``changelog/v<version>/`` and write its README."""
    if not _RELEASE_RE.match(version) or not _DATE_RE.match(date):
        raise SystemExit(f"bad release {version!r} or date {date!r}")
    folder = root / layout.CHANGELOG_DIR / f"v{version}"
    if folder.exists() or (folder.parent / f"v{version}.md").exists():
        raise SystemExit(f"{folder.relative_to(root)} exists: a tagged release is never edited")
    tree = Tree(root)
    pending = layout.fragments(tree)
    if not pending:
        raise SystemExit("changelog/unreleased/ holds no fragment to release")
    problems = [p for f in pending for p in layout.fragment_problems(tree, f)]
    if problems:
        raise SystemExit("\n".join(problems))
    folder.mkdir(parents=True)
    moved = []
    for fragment in pending:
        target = folder / fragment.rsplit("/", 1)[-1]
        subprocess.run(["git", "mv", fragment, str(target)], cwd=root, check=True)
        moved.append(target)
    (folder / "README.md").write_bytes(release_readme(version, date, moved).encode("utf-8"))
    return moved


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 when a generated list is stale")
    ap.add_argument("--release", metavar="VERSION", help="move the fragments into a release folder first")
    ap.add_argument("--date", help="release date YYYY-MM-DD (with --release)")
    args = ap.parse_args(argv)
    if not layout.is_split(Tree(ROOT)):
        raise SystemExit("changelog/ is not there: run python3 scripts/split_docs.py first")
    if args.check:
        behind = stale(Tree(ROOT))
        if behind:
            print(f"stale: {', '.join(behind)}. Run: python3 scripts/changelog_index.py", file=sys.stderr)
            return 1
        print("the changelog lists are up to date")
        return 0
    if args.release:
        if not args.date:
            ap.error("--release needs --date")
        moved = cut_release(ROOT, args.release, args.date)
        print(f"moved {len(moved)} fragment(s) to changelog/v{args.release}/")
    _write(ROOT)
    print(f"wrote {layout.CHANGELOG} and {layout.UNRELEASED_README}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
