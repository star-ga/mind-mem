# Copyright 2026 STARGA, Inc.
"""Note-tree source loading — a directory of markdown notes to records.

The merged importers all took a single JSON dump. The formats agent
memory actually lives in on disk are *directories* of markdown, so this
module is the second source shape: walk a tree, split front matter from
body, and hand the parsers a deterministic tuple of :class:`SourceNote`.

Determinism
-----------
Notes come back sorted by POSIX-normalized relative path and carry **no
filesystem timestamps** — mtime is checkout state, not content, and an
import must be a pure function of the tree. Two clones of the same vault
therefore import to byte-identical blocks.

Boundaries
----------
The walk is bounded three ways (file count, per-note bytes, total bytes)
so a hostile or accidentally enormous tree cannot exhaust a small
runner. Oversized single notes, pipes, devices and links that lead out of
the tree are skipped and named in the receipt rather than
failing the whole import; blowing the file-count or total-byte ceiling
is an explicit :class:`ImportParseError`.
"""

from __future__ import annotations

import hashlib
import os
import posixpath
import re
from dataclasses import dataclass
from typing import Iterable, Mapping

from .. import tree_files
from ..observability import get_logger
from .records import ImportParseError

_log = get_logger("importers.fs_source")

__all__ = [
    "DEFAULT_EXCLUDED_DIRS",
    "MAX_NOTE_BYTES",
    "MAX_TREE_BYTES",
    "MAX_TREE_FILES",
    "NOTE_EXTENSIONS",
    "SourceNote",
    "load_note_tree",
    "markdown_link_targets",
    "parse_front_matter",
    "wikilink_targets",
]

#: Extensions treated as notes. Everything else in the tree is ignored.
NOTE_EXTENSIONS: tuple[str, ...] = (".md", ".markdown")

#: Directories never descended into — editor state, trash, templates and
#: version-control metadata are not memory.
DEFAULT_EXCLUDED_DIRS: frozenset[str] = frozenset({".git", ".obsidian", ".trash", ".venv", "node_modules", "templates"})

MAX_NOTE_BYTES = 1024 * 1024
MAX_TREE_FILES = 5000
MAX_TREE_BYTES = 64 * 1024 * 1024

# ``[[target]]`` / ``[[target|alias]]`` / ``[[target#heading]]``. The
# target is bounded so a pathological line cannot produce a giant key.
_WIKILINK_RE = re.compile(r"\[\[([^\[\]|#\n]{1,128})(?:[|#][^\[\]\n]{0,256})?\]\]")

# ``[label](some/note.md)`` — the shape an index file uses when it links
# siblings by path instead of by wikilink.
_MD_LINK_RE = re.compile(r"\]\(\s*([^)\s#]{1,256}\.(?:md|markdown))\s*(?:#[^)\s]{0,128})?\)")

_FRONT_MATTER_RE = re.compile(r"^---[ \t]*\n(.*?)\n---[ \t]*\n?", re.DOTALL)

# Front matter is bounded the same way metadata is: this is a header,
# not a payload.
_MAX_FRONT_MATTER_KEYS = 32
_MAX_FRONT_MATTER_VALUE = 512


@dataclass(frozen=True)
class SourceNote:
    """One markdown note lifted off disk.

    Attributes:
        relative_path: POSIX-normalized path relative to the tree root.
            Stable across machines, which is what makes the derived
            block id stable.
        front_matter: Flat ``str -> str`` header fields. Nested blocks
            are flattened to dotted keys (``metadata.type``) so a
            nested value is still addressable and is never dropped.
        body: Note text with the front-matter header removed.
    """

    relative_path: str
    front_matter: Mapping[str, str]
    body: str
    raw_sha256: str = ""
    raw_body: str = ""
    raw_body_start_char: int = 0

    @property
    def stem(self) -> str:
        """Filename without directories or extension."""
        name = self.relative_path.rsplit("/", 1)[-1]
        for suffix in NOTE_EXTENSIONS:
            if name.endswith(suffix):
                return name[: -len(suffix)]
        return name

    @property
    def folder(self) -> str:
        """Parent directory relative to the root (``""`` at the root)."""
        head, sep, _ = self.relative_path.rpartition("/")
        return head if sep else ""


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Split a ``---`` front-matter header from *text*.

    One level of nesting is flattened to dotted keys and ``- item``
    sequences are joined with commas, which covers the flat-ish headers
    notes actually carry.

    deferred: a full YAML parse (anchors, multi-line scalars, deep
    nesting) is out of scope — the dependency-free posture of the rest
    of the corpus tooling is worth more than the long tail.
    upgrade path: swap this function for a real YAML load behind an
    opt-in config flag, keeping this as the default.
    """
    match = _FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text
    body = text[match.end() :]
    out: dict[str, str] = {}
    # (indent of the parent key, parent key) for every open nesting level,
    # outermost first. Returning to a shallower indent pops the levels it
    # closed and no more: clearing the whole prefix instead would write a
    # depth-1 sibling as a bare top-level key and silently overwrite the
    # real top-level field of that name.
    open_keys: list[tuple[int, str]] = []
    pending_list_key = ""
    for line in match.group(1).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if stripped.startswith("- "):
            if pending_list_key:
                # The key cap applies here too — a `k:` / `- item` pair
                # mints a key just as a scalar line does.
                if pending_list_key not in out and len(out) >= _MAX_FRONT_MATTER_KEYS:
                    continue
                item = stripped[2:].strip().strip('"').strip("'")
                existing = out.get(pending_list_key, "")
                joined = f"{existing},{item}" if existing else item
                out[pending_list_key] = joined[:_MAX_FRONT_MATTER_VALUE]
            continue
        if ":" not in stripped:
            continue
        raw_key, raw_value = stripped.split(":", 1)
        key = raw_key.strip()
        value = raw_value.strip().strip('"').strip("'")
        while open_keys and indent <= open_keys[-1][0]:
            open_keys.pop()
        prefix = "".join(f"{parent}." for _, parent in open_keys)
        if not value:
            open_keys.append((indent, key))
            pending_list_key = f"{prefix}{key}"
            continue
        pending_list_key = ""
        if len(out) >= _MAX_FRONT_MATTER_KEYS:
            continue
        out[f"{prefix}{key}"] = value[:_MAX_FRONT_MATTER_VALUE]
    return out, body


def wikilink_targets(text: str) -> tuple[str, ...]:
    """Ordered, de-duplicated ``[[target]]`` names in *text*."""
    return _ordered_unique(match.group(1).strip() for match in _WIKILINK_RE.finditer(text))


def markdown_link_targets(text: str) -> tuple[str, ...]:
    """Ordered, de-duplicated note *stems* linked as ``[label](note.md)``."""
    stems = []
    for match in _MD_LINK_RE.finditer(text):
        target = match.group(1).strip().rsplit("/", 1)[-1]
        for suffix in NOTE_EXTENSIONS:
            if target.endswith(suffix):
                target = target[: -len(suffix)]
                break
        stems.append(target)
    return _ordered_unique(stems)


def linked_notes(text: str, folder: str, known: frozenset[str]) -> tuple[str, ...]:
    """What *text*, a note in *folder*, links as ``[label](path.md)``: the path of a note that is in *known*, else its stem."""
    links: list[str] = []
    for match in _MD_LINK_RE.finditer(text):
        path = posixpath.normpath(posixpath.join(folder, match.group(1).strip()))
        links.extend((path,) if path in known else markdown_link_targets(match.group(0)))
    return _ordered_unique(links)


def _ordered_unique(values: Iterable[str]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for value in values:
        if value and value not in seen:
            seen[value] = None
    return tuple(seen)


def _validate_root(path: str) -> str:
    if not isinstance(path, str) or not path.strip():
        raise ImportParseError("note tree path must be a non-empty string")
    if not os.path.exists(path):
        raise ImportParseError(f"note directory not found: {path}")
    if not os.path.isdir(path):
        raise ImportParseError(f"note tree path is not a directory: {path} (this importer reads a directory of notes)")
    return os.path.realpath(path)


def load_note_tree(
    path: str,
    *,
    excludes: frozenset[str] = DEFAULT_EXCLUDED_DIRS,
    reject_symlinks: bool = False,
    skipped: list[tree_files.Skipped] | None = None,
) -> tuple[SourceNote, ...]:
    """Walk the note tree at *path* and return its notes, sorted by path.

    A link is followed only to a place inside of the tree. *skipped* takes one
    entry for each note or folder link that was left out, with the reason.

    Raises:
        ImportParseError: the path is missing, is not a directory, holds
            more than :data:`MAX_TREE_FILES` notes, exceeds
            :data:`MAX_TREE_BYTES` in total, contains a note that is not
            valid UTF-8, or contains a symlink when ``reject_symlinks`` is
            true.
    """
    root = _validate_root(path)
    left_out: list[tree_files.Skipped] = [] if skipped is None else skipped
    collected: list[SourceNote] = []
    total_bytes = 0

    for full in tree_files.walk(root, NOTE_EXTENSIONS, left_out, excluded=excludes, hidden=False):
        relative = tree_files.relative(root, full)
        if reject_symlinks and os.path.islink(full):
            raise ImportParseError(f"symlinked note is not supported for anchored chunk import: {relative}")
        try:
            raw_bytes, _state = tree_files.read_inside(root, full, MAX_NOTE_BYTES)
        except tree_files.EntryRefused as exc:
            left_out.append(tree_files.Skipped(relative, exc.reason))
            continue
        except FileNotFoundError:  # a link to nothing, or a file that went away during the walk
            left_out.append(tree_files.Skipped(relative, tree_files.UNREADABLE))
            continue
        except OSError as exc:
            raise ImportParseError(f"cannot read note {relative}: {exc}") from exc
        if len(collected) >= MAX_TREE_FILES:
            raise ImportParseError(f"note tree has more than {MAX_TREE_FILES} notes: {path}")
        total_bytes += len(raw_bytes)
        if total_bytes > MAX_TREE_BYTES:
            raise ImportParseError(f"note tree too large: over {MAX_TREE_BYTES} bytes of notes under {path}")
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ImportParseError(f"note is not valid UTF-8: {relative}") from exc
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        front_matter, body = parse_front_matter(normalized)
        normalized_body_start = len(normalized) - len(body)
        raw_body_start = _raw_offset_for_normalized(normalized, text, normalized_body_start)
        collected.append(
            SourceNote(
                relative_path=relative,
                front_matter=front_matter,
                body=body,
                raw_sha256=hashlib.sha256(raw_bytes).hexdigest(),
                raw_body=text[raw_body_start:],
                raw_body_start_char=raw_body_start,
            )
        )

    for entry in left_out:
        _log.warning("import_note_skipped", extra={"file": entry.path, "reason": entry.reason, "max_bytes": MAX_NOTE_BYTES})
    if not collected:
        named = f"; left out: {tree_files.named(left_out)}" if left_out else ""
        raise ImportParseError(f"no markdown notes found under {path} (looked for {', '.join(NOTE_EXTENSIONS)}){named}")
    return tuple(sorted(collected, key=lambda note: note.relative_path))


def _raw_offset_for_normalized(normalized: str, raw: str, offset: int) -> int:
    """Map an LF-normalized character offset back to decoded raw text."""
    if offset <= 0:
        return 0
    normalized_index = 0
    raw_index = 0
    while normalized_index < offset and raw_index < len(raw):
        if raw.startswith("\r\n", raw_index):
            raw_index += 2
        else:
            raw_index += 1
        normalized_index += 1
    return raw_index
