# Copyright 2026 STARGA, Inc.
"""The layout of the changelog: one place for the order and the text of each release.

``CHANGELOG.md`` is an index. The text lives under ``changelog/``:

* ``changelog/unreleased/<category>-<slug>.md`` -- one file for each change
  that is not released yet. Line 1 is ``### <Category> — <title>``.
* ``changelog/v<version>.md`` -- a tagged release, moved byte for byte.
* ``changelog/v<version>/part-<n>.md`` -- a tagged release that is too long
  for one file, cut at ``### `` lines.
* ``changelog/v<version>/README.md`` plus fragments -- a release made in this
  layout: the README holds the heading and one link for each fragment.
* ``changelog/pre-fork.md`` -- the history from before the fork.

Each reader of release text (the index script, the corpus builder, tests that
pin a sentence) goes through this module, so the order rule exists once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

#: The most lines that any file of the changelog may have.
MAX_LINES = 400

CHANGELOG_DIR = "changelog"
UNRELEASED_DIR = "changelog/unreleased"
PRE_FORK = "pre-fork.md"

#: The closed list of categories of a fragment: the six of
#: ``docs/changelog-format.md`` first, then every other one-word category
#: that a ``### <Category>`` or ``### <Category> — <title>`` heading of the
#: history uses.
CATEGORIES: tuple[str, ...] = (
    "Added",
    "Changed",
    "Deprecated",
    "Removed",
    "Fixed",
    "Security",
    "Architecture",
    "Benchmark",
    "Benchmarks",
    "CI",
    "Compatibility",
    "Deferred",
    "Docs",
    "Documentation",
    "Green-gate",
    "Improved",
    "Infra",
    "Internals",
    "Migration",
    "Notes",
    "Operations",
    "Performance",
    "Released",
    "Renamed",
    "Restored",
    "Result",
    "Roadmap",
    "Testing",
    "Tests",
    "Verification",
    "Verified",
    "Why",
    "Wired",
)

INDEX_HEADER = """# Changelog

All notable changes to MIND-Mem are documented in this file.

This file is an index, written by `scripts/changelog_index.py`. Do not edit it
by hand: each change is one new file under
[`changelog/unreleased/`](changelog/unreleased/README.md), as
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
    files: tuple[Path, ...]  # the files whose text is the release, in order
    link: Path  # the file that the index links

    def text(self) -> str:
        return "".join(p.read_text(encoding="utf-8") for p in self.files)

    def headings(self) -> list[str]:
        """Every ``## `` heading of the release, in order."""
        return [line for line in self.text().split("\n") if line.startswith("## ")]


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


def _parts(folder: Path) -> tuple[Path, ...]:
    parts = sorted(
        (p for p in folder.iterdir() if _PART_RE.match(p.name)),
        key=lambda p: int(_PART_RE.match(p.name).group(1)),  # type: ignore[union-attr]
    )
    return tuple(parts)


def _release_of(entry: Path) -> Release:
    if entry.is_file():
        name = "pre-fork" if entry.name == PRE_FORK else entry.name[: -len(".md")]
        return Release(name, (entry,), entry)
    readme = entry / "README.md"
    if readme.is_file():
        files = (readme, *sorted(p for p in entry.glob("*.md") if p.name != "README.md"))
        return Release(entry.name, files, readme)
    parts = _parts(entry)
    if not parts:
        raise ValueError(f"{entry}: a release folder needs README.md or part-<n>.md files")
    return Release(entry.name, parts, parts[0])


def releases(root: Path) -> list[Release]:
    """Every release under ``changelog/``, newest first. Fails closed on an unknown name."""
    base = root / CHANGELOG_DIR
    found: list[Release] = []
    for entry in base.iterdir():
        if entry.name in ("unreleased", "README.md"):
            continue
        if entry.is_file() and not entry.name.endswith(".md"):
            raise ValueError(f"{entry}: only Markdown files belong in {CHANGELOG_DIR}/")
        release = _release_of(entry)
        sort_key(release.name)  # raises on an unknown name
        found.append(release)
    names = [r.name for r in found]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"release stored twice (file and folder): {duplicates}")
    return sorted(found, key=lambda r: sort_key(r.name), reverse=True)


def release_text(root: Path, version: str) -> str:
    """The text of one release, for example ``release_text(root, "5.0.4")``."""
    name = version if version == "pre-fork" else f"v{version.removeprefix('v')}"
    for release in releases(root):
        if release.name == name:
            return release.text()
    raise KeyError(f"no release {version} under {CHANGELOG_DIR}/")


def history_text(root: Path) -> str:
    """All release text in index order: the history part of the single-file changelog."""
    return "".join(r.text() for r in releases(root))


def fragments(root: Path) -> list[Path]:
    """The fragment files of the next release, in name order."""
    folder = root / UNRELEASED_DIR
    return sorted(p for p in folder.glob("*.md") if p.name != "README.md")


def fragment_problems(path: Path) -> list[str]:
    """Why one fragment is malformed; an empty list means it is well formed."""
    lines = path.read_text(encoding="utf-8").split("\n")
    match = FRAGMENT_RE.match(lines[0])
    if match is None:
        return [f"{path.name}: line 1 must be '### <Category> — <title>'"]
    problems = []
    category = match.group(1)
    if category not in CATEGORIES:
        problems.append(f"{path.name}: category {category!r} is not in changelog_layout.CATEGORIES")
    if not path.name.startswith(category.lower() + "-"):
        problems.append(f"{path.name}: the file name must start with '{category.lower()}-'")
    if not any(line.strip() for line in lines[1:]):
        problems.append(f"{path.name}: the fragment has no body")
    return problems


def _link_text(heading: str) -> str:
    text = heading.removeprefix("## ")
    return text.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]").replace("|", "\\|")


def render_index(root: Path) -> str:
    """The full text of ``CHANGELOG.md``."""
    history = releases(root)
    if not history:
        raise ValueError(f"no release under {CHANGELOG_DIR}/")
    newest, older = history[0], history[1:]
    newest_heading = newest.headings()[0]
    lines = [
        INDEX_HEADER,
        "## [Unreleased]",
        "",
        f"Entries for the next release: [{UNRELEASED_DIR}/]({UNRELEASED_DIR}/README.md).",
        "",
        newest_heading,
        "",
        f"Release notes: [{newest.link.relative_to(root).as_posix()}]({newest.link.relative_to(root).as_posix()}).",
        "",
        "## Older releases",
        "",
        "| Release |",
        "| --- |",
    ]
    for release in older:
        target = release.link.relative_to(root).as_posix()
        for heading in release.headings() or [f"## {release.name}"]:
            lines.append(f"| [{_link_text(heading)}]({target}) |")
    return "\n".join(lines) + "\n"


def oversized(root: Path) -> list[str]:
    """Every changelog file over :data:`MAX_LINES` lines."""
    files = [root / "CHANGELOG.md", *sorted((root / CHANGELOG_DIR).rglob("*.md"))]
    return [
        f"{p.relative_to(root).as_posix()}: {n} lines"
        for p in files
        if p.is_file() and (n := len(p.read_text(encoding="utf-8").splitlines())) > MAX_LINES
    ]
