# Copyright 2026 STARGA, Inc.
"""Read a split document as one text again.

Every reader of ``CHANGELOG.md``, ``docs/cli-reference.md`` or
``docs/configuration.md`` that wants the words uses :func:`document_text` (the
command reference of the skill reads the same way, without its blank lines
between blocks). It gives the file as it is while the document is one file. In a joined text each
relative link reads from the place of the document again. A heading of a page that the
document does not link raises: a reader must not pass over its text in silence.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import changelog_layout as layout  # noqa: E402
import split_doc_pages as pages  # noqa: E402
from doc_md import Tree, headings, rebase, resolve, target_from  # noqa: E402

#: The generated command reference of the skill: its pages are made by gen_skill_cli_reference.py.
CLI_REFERENCE = pages.Layout("skills/mind-mem/references/cli.md", "skills/mind-mem/references/cli", "command index", (), {})

#: The one line that stands under a heading whose text moved to a page.
STUB_RE = re.compile(r"^See \[[^\]]*\]\(([^)\s]+)\)\.$")


def stub(index: str, page: str, anchor: str) -> str:
    """The line that links a heading of ``index`` to its place on ``page``."""
    target = target_from(index, page, anchor)
    return f"See [{target.partition('#')[0]}]({target}).\n"


def _page_chunks(tree: Tree, rel: str) -> dict[str, str]:
    """``{anchor: text of the heading and what follows it}`` of one page, without trailing blank lines."""
    lines = tree.read(rel).splitlines(keepends=True)
    found = headings(lines)
    out = {}
    for n, head in enumerate(found):
        end = found[n + 1].index if n + 1 < len(found) else len(lines)
        out[head.anchor] = "".join(lines[head.index : end]).rstrip("\n") + "\n"
    return out


def _stubs(tree: Tree, spec: pages.Layout, lines: list[str]) -> dict[int, tuple[str, str]]:
    """``{line of a moved heading: (page, anchor)}`` of one split document."""
    out = {}
    for head in headings(lines):
        after = head.index + 1
        match = STUB_RE.match(lines[after].rstrip("\n")) if after < len(lines) else None
        path, anchor = resolve(spec.source, match.group(1)) if match else ("", "")
        if path.startswith(spec.folder + "/"):
            out[head.index] = (path, anchor)
    return out


def _back(tree: Tree) -> dict[tuple[str, str], tuple[str, str]]:
    """``(page, anchor) -> (document, anchor)`` of every heading that a split document links."""
    back = {}
    for spec in pages.LAYOUTS:
        if tree.exists(spec.folder):
            lines = tree.read(spec.source).splitlines(keepends=True)
            anchors = {h.index: h.anchor for h in headings(lines)}
            back.update({to: (spec.source, anchors[at]) for at, to in _stubs(tree, spec, lines).items()})
    return back


def _joined_pages(tree: Tree, spec: pages.Layout) -> str:
    lines = tree.read(spec.source).splitlines(keepends=True)
    stubs, back = _stubs(tree, spec, lines), _back(tree)
    cache: dict[str, dict[str, str]] = {}
    out: list[str] = []
    skip = -1
    for i, line in enumerate(lines):
        if i == skip:
            continue
        if i not in stubs:
            out.append(line)
            continue
        path, anchor = stubs[i]
        if path not in cache:
            cache[path] = _page_chunks(tree, path)
        chunk = cache[path].get(anchor)
        if chunk is None or chunk.split("\n", 1)[0] != line.rstrip("\n"):
            raise ValueError(f"{spec.source}:{i + 2}: {path}#{anchor} does not hold the heading above the link")
        out.append(rebase(chunk, path, spec.source, back))
        skip = i + 1
    linked = set(stubs.values())
    for path in (f"{spec.folder}/{name}" for name in tree.names(spec.folder) if name.endswith(".md")):
        unread = [a for a, text in _page_chunks(tree, path).items() if not text.startswith("# ") and (path, a) not in linked]
        if unread:
            raise ValueError(f"{spec.source}: no heading with a link to {path}#{unread[0]}, so its text would not be read")
    return "".join(out)


def _joined_changelog(tree: Tree) -> str:
    back = _back(tree)
    read = lambda path: rebase(tree.read(path), path, layout.CHANGELOG, back)  # noqa: E731
    out = [layout.SOURCE_HEADER, "## [Unreleased]\n\n"]
    out += [read(path) + "\n" for path in layout.fragments(tree)]
    out += [read(path) for release in layout.releases(tree) for path in release.files]
    return "".join(out)


def document_text(root: Path | Tree, rel: str) -> str:
    """The whole text of one document, split or not."""
    tree = root if isinstance(root, Tree) else Tree(root)
    if rel == layout.CHANGELOG:
        return _joined_changelog(tree) if layout.is_split(tree) else tree.read(rel)
    for spec in (*pages.LAYOUTS, CLI_REFERENCE):
        if spec.source == rel:
            return _joined_pages(tree, spec) if tree.exists(spec.folder) else tree.read(rel)
    return tree.read(rel)
