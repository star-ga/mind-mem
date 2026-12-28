# Copyright 2026 STARGA, Inc.
"""Markdown facts that the document split needs: headings, anchors, links, a tree.

A :class:`Tree` reads the repository with planned files laid over it, so a split
is checked in full before the first byte is written.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

#: The most lines that any file of a split document may have.
MAX_LINES = 400

_HEADING_RE = re.compile(r"^(#{1,6}) +(.*?)\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_LINK_RE = re.compile(r"(\]\()([^)\s]+)(\))")
_CODE_RE = re.compile(r"((?<!`)(`+)(?!`).*?(?<!`)\2(?!`))")
_ID_RE = re.compile(r"<a\s+(?:id|name)=\"([^\"]+)\"")
_SCHEME_RE = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|//)", re.IGNORECASE)


@dataclass(frozen=True)
class Heading:
    index: int  # line index, from 0
    level: int
    line: str  # the heading line, without its line end
    anchor: str  # the anchor that GitHub gives it in this file


def prose(lines: list[str]) -> Iterator[tuple[int, str]]:
    """``(index, line)`` of every line outside a code fence."""
    fence = ""
    for i, line in enumerate(lines):
        match = _FENCE_RE.match(line)
        if fence:
            if match and match.group(1).startswith(fence) and not line.strip()[len(match.group(1)) :]:
                fence = ""
        elif match:
            fence = match.group(1)
        else:
            yield i, line


def slug(text: str) -> str:
    plain = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text).strip().lower()
    return re.sub(r"[^\w\- ]", "", plain).replace(" ", "-")


def headings(lines: list[str]) -> list[Heading]:
    seen: dict[str, int] = {}
    found = []
    for i, line in prose(lines):
        match = _HEADING_RE.match(line.rstrip("\r\n"))
        if match is None:
            continue
        base = slug(match.group(2))
        count = seen.get(base, 0)
        seen[base] = count + 1
        found.append(Heading(i, len(match.group(1)), line.rstrip("\r\n"), f"{base}-{count}" if count else base))
    return found


def map_links(text: str, change) -> str:
    """``text`` with ``change(target)`` in place of each link target outside code."""
    lines = text.splitlines(keepends=True)
    for i, line in prose(lines):
        parts = _CODE_RE.split(line)
        # split() gives text, code span, its backticks, text, ...: only the text holds links.
        for k in range(0, len(parts), 3):
            parts[k] = _LINK_RE.sub(lambda m: m.group(1) + change(m.group(2)) + m.group(3), parts[k])
        lines[i] = "".join(p for k, p in enumerate(parts) if k % 3 != 2)
    return "".join(lines)


def links(text: str) -> list[str]:
    found: list[str] = []
    map_links(text, lambda target: found.append(target) or target)
    return found


def masked(text: str) -> str:
    """``text`` with every relative link target taken out: what a move may change."""
    return map_links(text, lambda t: t if _SCHEME_RE.match(t) else "")


def is_relative(target: str) -> bool:
    return not _SCHEME_RE.match(target) and not target.startswith("<")


def resolve(doc: str, target: str) -> tuple[str, str]:
    """``(path from the root, anchor)`` that ``target`` written in ``doc`` names."""
    path, _, anchor = target.partition("#")
    if not path:
        return doc, anchor
    return os.path.normpath(os.path.join(os.path.dirname(doc), path)).replace(os.sep, "/"), anchor


def target_from(doc: str, path: str, anchor: str, *, slash: bool = False) -> str:
    """The link target that names ``path`` and ``anchor`` when it is written in ``doc``."""
    rel = "" if path == doc and anchor else os.path.relpath(path, os.path.dirname(doc) or ".").replace(os.sep, "/")
    if slash and rel:
        rel += "/"
    return f"{rel}#{anchor}" if anchor else rel


def rebase(text: str, old: str, new: str, moved: Mapping[tuple[str, str], tuple[str, str]]) -> str:
    """``text`` of file ``old`` as it must read in file ``new``.

    ``moved`` says where a heading went: ``(file, anchor) -> (file, anchor)``.
    A target that already names the right place from ``new`` stays as written.
    """

    def change(target: str) -> str:
        if not is_relative(target):
            return target
        want = resolve(old, target)
        want = moved.get(want, want)
        if resolve(new, target) == want:
            return target
        return target_from(new, *want, slash=target.partition("#")[0].endswith("/"))

    return map_links(text, change)


class Tree:
    """The files under ``root``, with ``planned`` files (path from root -> text) over them."""

    def __init__(self, root: Path, planned: Mapping[str, str] | None = None) -> None:
        self.root = Path(root)
        self.planned = dict(planned or {})

    def read(self, rel: str) -> str:
        if rel in self.planned:
            return self.planned[rel]
        return (self.root / rel).read_text(encoding="utf-8")

    def exists(self, rel: str) -> bool:
        return rel in self.planned or any(p.startswith(rel + "/") for p in self.planned) or (self.root / rel).exists()

    def is_file(self, rel: str) -> bool:
        return rel in self.planned or (self.root / rel).is_file()

    def names(self, folder: str) -> list[str]:
        """The names of the direct children of ``folder``, in name order."""
        disk = self.root / folder
        found = {p.name for p in disk.iterdir()} if disk.is_dir() else set()
        found.update(p[len(folder) + 1 :].split("/", 1)[0] for p in self.planned if p.startswith(folder + "/"))
        return sorted(found)

    def anchors(self, rel: str) -> set[str]:
        lines = self.read(rel).splitlines()
        found = {h.anchor for h in headings(lines)}
        for _, line in prose(lines):
            found.update(_ID_RE.findall(line))
        return found


def dead_links(tree: Tree, files: list[str]) -> list[str]:
    """Every relative link of ``files`` that leads to no file or to no anchor."""
    cache: dict[str, set[str]] = {}
    dead = []
    for rel in files:
        for target in links(tree.read(rel)):
            if not is_relative(target):
                continue
            path, anchor = resolve(rel, target)
            if not tree.exists(path):
                dead.append(f"{rel}: {target} (no file)")
            elif anchor and path.endswith(".md"):
                if path not in cache:
                    cache[path] = tree.anchors(path)
                if anchor not in cache[path]:
                    dead.append(f"{rel}: {target} (no anchor)")
    return dead
