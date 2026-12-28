# Copyright 2026 STARGA, Inc.
"""The layout of the changelog: one place for the order and the text of each release.

``CHANGELOG.md`` is an index. It keeps the ``## `` heading of every release, so a
link to a release still finds its place, and under it one link for each file of
that release. The text lives under ``changelog/``:

* ``changelog/unreleased/<category>-<slug>.md`` -- one file for each change that
  is not released yet. Line 1 is ``### <Category> — <title>``.
* ``changelog/unreleased/README.md`` -- the list of those files (generated).
* ``changelog/v<version>.md`` -- a tagged release.
* ``changelog/v<version>/part-<n>.md`` -- a tagged release that is too long for
  one file.
* ``changelog/v<version>/README.md`` plus fragments -- a release made in this
  layout: the README holds the heading and one link for each fragment.
* ``changelog/pre-fork.md`` -- the history from before the fork.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from doc_md import Tree, headings

CHANGELOG = "CHANGELOG.md"
CHANGELOG_DIR = "changelog"
UNRELEASED_DIR = "changelog/unreleased"
UNRELEASED_README = f"{UNRELEASED_DIR}/README.md"
PRE_FORK = "pre-fork.md"

#: The closed list of categories of a fragment: the six of
#: ``docs/changelog-format.md`` first, then every other one-word category that a
#: ``### <Category>`` or ``### <Category> — <title>`` heading of the history uses.
CATEGORIES: tuple[str, ...] = tuple(
    "Added Changed Deprecated Removed Fixed Security "
    "Architecture Benchmark Benchmarks CI Compatibility Deferred Docs Documentation Green-gate "
    "Improved Infra Internals Migration Notes Operations Performance Released Renamed Restored "
    "Result Roadmap Testing Tests Verification Verified Why Wired".split()
)

#: The text of the source above its first ``## `` line.
SOURCE_HEADER = "# Changelog\n\nAll notable changes to MIND-Mem are documented in this file.\n\n"

INDEX_NOTE = """This file is an index that `scripts/changelog_index.py` writes. Add an entry as
[docs/changelog-format.md](docs/changelog-format.md) describes.

"""

_NAME_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?$")
_PRE_RANK = {"a": 0, "b": 1, "rc": 2}
_PART_RE = re.compile(r"^part-(\d+)\.md$")
FRAGMENT_RE = re.compile(r"^### (\S+) — (\S.*)$")


@dataclass(frozen=True)
class Release:
    """One release of the history, as the layout stores it."""

    name: str  # "v5.0.4" or "pre-fork"
    files: tuple[str, ...]  # the files whose text is the release, in order
    links: tuple[str, ...]  # the files that the index links

    def text(self, tree: Tree) -> str:
        return "".join(tree.read(p) for p in self.files)

    def headings(self, tree: Tree) -> list[str]:
        """Every ``## `` heading of the release, in order."""
        return [h.line for h in headings(self.text(tree).split("\n")) if h.level == 2]


def is_split(tree: Tree) -> bool:
    return tree.exists(CHANGELOG_DIR)


def sort_key(name: str) -> tuple[int, ...]:
    """Order key of one release name; the newest release has the largest key."""
    if name == "pre-fork":
        return (-1,)
    match = _NAME_RE.match(name)
    if match is None:
        raise ValueError(f"changelog/{name}: not a release name (v<major>.<minor>.<patch>[a|b|rc<n>])")
    major, minor, patch, pre, num = match.groups()
    rank = (_PRE_RANK[pre], int(num)) if pre else (3, 0)
    return (int(major), int(minor), int(patch), *rank)


def _release_of(tree: Tree, entry: str) -> Release:
    path = f"{CHANGELOG_DIR}/{entry}"
    if tree.is_file(path):
        if not entry.endswith(".md"):
            raise ValueError(f"{path}: only Markdown files belong in {CHANGELOG_DIR}/")
        name = "pre-fork" if entry == PRE_FORK else entry.removesuffix(".md")
        return Release(name, (path,), (path,))
    names = tree.names(path)
    if "README.md" in names:
        rest = [f"{path}/{n}" for n in names if n.endswith(".md") and n != "README.md"]
        return Release(entry, (f"{path}/README.md", *rest), (f"{path}/README.md",))
    parts = sorted((int(m.group(1)), n) for n in names if (m := _PART_RE.match(n)))
    if not parts or len(parts) != len(names):
        raise ValueError(f"{path}: a release folder holds README.md and fragments, or only part-<n>.md files")
    files = tuple(f"{path}/{n}" for _, n in parts)
    return Release(entry, files, files)


def releases(tree: Tree) -> list[Release]:
    """Every release under ``changelog/``, newest first. Fails closed on an unknown name."""
    found = [_release_of(tree, e) for e in tree.names(CHANGELOG_DIR) if e != "unreleased"]
    for release in found:
        sort_key(release.name)  # raises on an unknown name
    names = [r.name for r in found]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"release stored twice (file and folder): {duplicates}")
    return sorted(found, key=lambda r: sort_key(r.name), reverse=True)


def release_text(tree: Tree, version: str) -> str:
    """The text of one release, for example ``release_text(tree, "5.0.4")``."""
    name = version if version == "pre-fork" else f"v{version.removeprefix('v')}"
    for release in releases(tree):
        if release.name == name:
            return release.text(tree)
    raise KeyError(f"no release {version} under {CHANGELOG_DIR}/")


def fragments(tree: Tree) -> list[str]:
    """The fragment files of the next release, in name order."""
    return [f"{UNRELEASED_DIR}/{n}" for n in tree.names(UNRELEASED_DIR) if n.endswith(".md") and n != "README.md"]


def fragment_problems(tree: Tree, path: str) -> list[str]:
    """Why one fragment is malformed; an empty list means it is well formed."""
    name = path.rsplit("/", 1)[-1]
    lines = tree.read(path).split("\n")
    match = FRAGMENT_RE.match(lines[0])
    if match is None:
        return [f"{name}: line 1 must be '### <Category> — <title>'"]
    problems = []
    category = match.group(1)
    if category not in CATEGORIES:
        problems.append(f"{name}: category {category!r} is not in changelog_layout.CATEGORIES")
    if not name.startswith(category.lower() + "-"):
        problems.append(f"{name}: the file name must start with '{category.lower()}-'")
    if not any(line.strip() for line in lines[1:]):
        problems.append(f"{name}: the fragment has no body")
    return problems


def _link_text(text: str) -> str:
    return text.replace("`", "").replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


def render_unreleased(tree: Tree) -> str:
    """The list of the entries for the next release."""
    lines = [
        "# Unreleased changes",
        "",
        "This list is written by `scripts/changelog_index.py`. How to add an entry is in",
        "[docs/changelog-format.md](../../docs/changelog-format.md).",
        "",
    ]
    by_category: dict[str, list[str]] = {}
    for path in fragments(tree):
        match = FRAGMENT_RE.match(tree.read(path).split("\n", 1)[0])
        if match is None or match.group(1) not in CATEGORIES:
            raise ValueError("\n".join(fragment_problems(tree, path)))
        name = path.rsplit("/", 1)[-1]
        by_category.setdefault(match.group(1), []).append(f"- [{_link_text(match.group(2))}]({name})")
    for category in CATEGORIES:
        if category in by_category:
            lines += [f"**{category}**", "", *by_category[category], ""]
    if not by_category:
        lines += ["No entry yet.", ""]
    return "\n".join(lines).rstrip() + "\n"


def _release_links(release: Release) -> str:
    if len(release.links) == 1:
        return f"[Release notes]({release.links[0]})"
    parts = ", ".join(f"[part {n}]({p})" for n, p in enumerate(release.links, 1))
    return f"Release notes: {parts}"


def render_index(tree: Tree) -> str:
    """The full text of ``CHANGELOG.md``."""
    history = releases(tree)
    if not history:
        raise ValueError(f"no release under {CHANGELOG_DIR}/")
    out = [SOURCE_HEADER, INDEX_NOTE, "## [Unreleased]\n"]
    out.append(f"[Entries for the next release]({UNRELEASED_README})\n")
    for release in history:
        for heading in release.headings(tree):
            out.append(f"{heading}\n{_release_links(release)}\n")
    return "".join(out)
