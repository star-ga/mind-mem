#!/usr/bin/env python3
# Copyright 2026 STARGA, Inc.
"""Make every split of the large documents from the documents as they are.

One command, from the repository root, on a tree where they are one file each::

    python3 scripts/split_docs.py            # split, check, write
    python3 scripts/split_docs.py --dry-run  # split and check, write nothing
    python3 scripts/split_docs.py --verify HEAD~1   # after: nothing of that revision is lost

It splits ``CHANGELOG.md``, ``docs/cli-reference.md``, ``docs/configuration.md``
and ``skills/mind-mem/references/cli.md``. The changelog may start with
``## [Unreleased]`` or, in the tree of a release, with that release. The whole result is made and checked
in memory first: the pages joined again give the source apart from link
targets, each heading keeps its anchor in its old file, no link leads nowhere,
and no file is over the line limit. On the first problem nothing is written.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import changelog_index  # noqa: E402
import changelog_layout as layout  # noqa: E402
import changelog_split  # noqa: E402
import doc_join  # noqa: E402
import split_doc_pages as pages  # noqa: E402
from doc_md import MAX_LINES, Tree, dead_links, headings, masked, rebase  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLI_INDEX = doc_join.CLI_REFERENCE.source


def _sources(tree: Tree) -> dict[str, list[str]]:
    out = {}
    for rel in (layout.CHANGELOG, *(spec.source for spec in pages.LAYOUTS)):
        text = tree.read(rel)
        if "\r" in text or not text.endswith("\n"):
            raise SystemExit(f"{rel}: it must end with a line end and hold no carriage return")
        out[rel] = text.splitlines(keepends=True)
    return out


def _moved(plans: dict[str, dict[str, list]], sources: dict[str, list[str]]) -> dict[tuple[str, str], tuple[str, str]]:
    """``(document, anchor) -> (file, anchor)`` of every heading whose text goes to another file."""
    moved = {}
    for doc, files in plans.items():
        source = {h.index: h for h in headings(sources[doc])}
        for path, parts in files.items():
            if path == doc:
                continue
            text, origin = [], []
            for part in parts:
                chunk = [part] if isinstance(part, str) else sources[doc][part[0] : part[1]]
                lines = "".join(chunk).splitlines(keepends=True)
                origin += [None] * len(lines) if isinstance(part, str) else range(*part)
                text += lines
            for head in headings(text):
                old = source.get(origin[head.index]) if origin[head.index] is not None else None
                # A release heading stays in the changelog index, which links every part.
                if old is not None and not (doc == layout.CHANGELOG and old.level == 2):
                    moved[(doc, old.anchor)] = (path, head.anchor)
    return moved


def _render(doc: str, path: str, parts: list, lines: list[str], moved: dict) -> str:
    out = []
    for part in parts:
        if isinstance(part, str):
            out.append(part)
        elif part[0] == "stub":
            _, at, page = part
            anchor = next(h.anchor for h in headings(lines) if h.index == at)
            out.append(doc_join.stub(doc, page, moved[(doc, anchor)][1]))
        else:
            text = "".join(lines[part[0] : part[1]])
            out.append(text if path == doc else rebase(text, doc, path, moved))
    return "".join(out)


def _cli_reference(tree: Tree) -> dict[str, str]:
    """The pages of the generated command reference of the skill."""
    sys.path.insert(0, str(tree.root / "src"))
    import gen_skill_cli_reference as gen

    single = gen.render(paged=False)[gen.INDEX]
    if tree.read(gen.INDEX) != single:
        raise SystemExit(f"{gen.INDEX} differs from the parser: run python3 scripts/gen_skill_cli_reference.py first")
    return gen.render(paged=True)


def build(root: Path) -> dict[str, str]:
    """``{path: text}`` of every file that the split writes. Fails closed."""
    tree = Tree(root)
    done = [d for d in (layout.CHANGELOG_DIR, *(s.folder for s in pages.LAYOUTS)) if tree.exists(d)]
    if done:
        raise SystemExit(f"already split ({', '.join(done)}): run this on the documents as one file each")
    sources = _sources(tree)
    plans = {layout.CHANGELOG: changelog_split.plan(sources[layout.CHANGELOG])}
    plans.update({spec.source: pages.plan(spec, sources[spec.source]) for spec in pages.LAYOUTS})
    moved = _moved(plans, sources)
    out = {}
    for doc, files in plans.items():
        for path, parts in files.items():
            out[path] = _render(doc, path, parts, sources[doc], moved)
    out.update(changelog_index.rendered(Tree(root, out)))
    out.update(_cli_reference(tree))
    return out


def _entry_lines(text: list[str]) -> Counter:
    """``(category, line)`` of the entries of the next release, without blank lines and plain category headings."""
    out: Counter = Counter()
    category = ""
    for line in text:
        if line.startswith("### "):
            category, dash, _ = line[4:].strip().partition(" — ")
            if not dash:
                continue
        if line.strip():
            out[(category, masked(line.rstrip("\n")))] += 1
    return out


def _lost_changelog(lines: list[str], planned: Tree) -> list[str]:
    """What the files of ``planned`` lack of the single-file changelog ``lines``."""
    first, released = changelog_split.open_section(lines)
    problems = []
    joined = "".join(r.text(planned) for r in layout.releases(planned))
    if masked(joined) != masked("".join(lines[released:])):
        problems.append("CHANGELOG.md: the release files joined differ from the released sections")
    want = _entry_lines(lines[first + 1 : released])
    have: Counter = Counter()
    for path in layout.fragments(planned):
        text = planned.read(path).splitlines()
        title = _entry_lines(text[:1])
        # A heading that the split added is not a line of the source.
        have.update(_entry_lines(text) if title <= want else _entry_lines(text) - title)
    if want != have:
        problems.append("CHANGELOG.md: the fragments differ from the entries of [Unreleased]")
    return problems


def _lost(root: Path, planned: Tree, old) -> list[str]:
    """What ``planned`` lacks of the documents, each read with ``old(path)`` as one file."""
    problems = _lost_changelog(old(layout.CHANGELOG).splitlines(keepends=True), planned)
    for spec in pages.LAYOUTS:
        if masked(doc_join.document_text(planned, spec.source)) != masked(old(spec.source)):
            problems.append(f"{spec.source}: its pages joined again differ from it")
    words = lambda text: [x for x in masked(text).splitlines() if x.strip()]  # noqa: E731
    if words(doc_join.document_text(planned, CLI_INDEX)) != words(old(CLI_INDEX)):
        problems.append(f"{CLI_INDEX}: its pages joined again differ from it")
    return problems


def verify(root: Path, revision: str) -> list[str]:
    """What this split tree lacks of the documents as they are in ``revision``."""

    def old(rel: str) -> str:
        run = subprocess.run(["git", "show", f"{revision}:{rel}"], cwd=root, capture_output=True, check=True)
        return run.stdout.decode("utf-8")

    return _lost(root, Tree(root), old)


def _tracked_markdown(root: Path) -> list[str]:
    run = subprocess.run(["git", "ls-files", "-z", "*.md"], cwd=root, capture_output=True, check=True)
    return [p for p in run.stdout.decode("utf-8").split("\0") if p and (root / p).is_file()]


def check(root: Path, out: dict[str, str], markdown: list[str]) -> list[str]:
    """Why the planned files must not be written; an empty list means they may."""
    tree, planned = Tree(root), Tree(root, out)
    problems = _lost(root, planned, tree.read)
    index_of = {layout.CHANGELOG: 2, **{spec.source: 6 for spec in pages.LAYOUTS}, CLI_INDEX: 6}
    for rel, deepest in index_of.items():
        kept = planned.anchors(rel)
        lost = [h.anchor for h in headings(tree.read(rel).splitlines()) if h.level <= deepest and h.anchor not in kept]
        problems += [f"{rel}: the anchor #{a} is gone" for a in lost]
    problems += [f"{p}: {n} lines, over {MAX_LINES}" for p, t in out.items() if (n := len(t.splitlines())) > MAX_LINES]
    before = set(dead_links(tree, markdown))
    problems += [d for d in dead_links(planned, sorted({*markdown, *out})) if d not in before]
    return problems


def write(root: Path, out: dict[str, str]) -> None:
    for rel, text in out.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="split and check, write nothing")
    ap.add_argument("--verify", metavar="REVISION", help="on a split tree: is every line of REVISION's documents here?")
    ap.add_argument("--root", type=Path, default=ROOT, help="the repository to split (default: this one)")
    args = ap.parse_args(argv)
    root = args.root.resolve()
    if args.verify:
        try:
            problems = verify(root, args.verify)
        except ValueError as exc:  # a link under a heading names a page that no longer holds it
            problems = [str(exc)]
        print(*(problems or [f"every line of the documents of {args.verify} is in the split files"]), sep="\n")
        return 1 if problems else 0
    out = build(root)
    problems = check(root, out, _tracked_markdown(root))
    if problems:
        print("nothing written:", *problems, sep="\n  ", file=sys.stderr)
        return 1
    if not args.dry_run:
        write(root, out)
    counts = Counter(p.rsplit("/", 1)[0] if "/" in p else "." for p in out)
    print(f"{'checked' if args.dry_run else 'wrote'} {len(out)} files: " + ", ".join(f"{n} in {d}" for d, n in sorted(counts.items())))
    print("pages joined again = source (apart from link targets), every heading keeps its anchor, no new dead link")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
