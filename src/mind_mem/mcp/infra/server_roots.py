# Copyright 2026 STARGA, Inc.
"""The folders of this server, and the rewrite that keeps them out of a diagnostic text.

The roots are the workspace (:data:`WORKSPACE_LABEL`) and the folders of the
server itself (:data:`SERVER_LABEL`): the package or repository, the
interpreter prefix, the home folder, the temp folder and, for the arch tool of
``ARCH_MIND_BIN`` or of ``PATH``, its folder and the folder above it. Each counts in its given and its resolved
spelling, with ``/`` or ``\\`` (also doubled, as in a JSON text or a ``repr``).
The longest root wins, and a root matches only at a path boundary: ``/a/ws``
is not found in ``/a/ws-other`` or in ``/b/a/ws``.

A path that the caller passed in the arguments of the call comes back in the
caller's spelling: the caller knows it, and the reply has to name it.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Iterator
from functools import lru_cache
from itertools import islice
from typing import Any, NamedTuple
from urllib.parse import quote

__all__ = ["SERVER_LABEL", "WORKSPACE_LABEL", "ServerRoots"]

WORKSPACE_LABEL = "<workspace>"
SERVER_LABEL = "<server>"

_SEP = r"[\\/]+"
#: The character before a path may be the end of an escape (``\n``, ``\u2014``) of a JSON text inside the text.
_AFTER_ESCAPE = r"(?<=\\[bfnrtv])|(?<=\\u[0-9a-fA-F]{4})"
_BEFORE_SLASH = rf"(?:(?<![\w.~\\/-])|{_AFTER_ESCAPE})(?<!http:)(?<!https:)"
_BEFORE_DRIVE = rf"(?:(?<!\w)|{_AFTER_ESCAPE})"
_END = r"(?![\w-]|\.\w)"
_FLAGS = re.IGNORECASE if os.name == "nt" else 0

#: The rest of a path in a free text of the caller, up to a character that ends it.
_REST = re.compile(r"[^\s\"'`<>|,;:()\[\]{}]*")
_MAX_ARGUMENT = 4096
#: The paths kept for one call, and the matches read in one argument; a path after the limit reads as a server root.
_MAX_CALLER_PATHS = 64


class _Root(NamedTuple):
    path: str
    #: The text that takes its place; ``None`` keeps the path as it stands.
    label: str | None


def _component(name: str) -> str:
    """One path component in each spelling a reply can hold: raw, JSON-escaped, percent-encoded."""
    forms = dict.fromkeys((name, json.dumps(name)[1:-1], quote(name)))
    return "(?:" + "|".join("".join(r"\\+" if ch == "\\" else re.escape(ch) for ch in form) for form in forms) + ")"


def _body(path: str) -> tuple[str, str] | None:
    """``(the boundary before it, the pattern)`` of an absolute *path*; ``None`` for a bare ``/`` or drive."""
    parts = [part for part in re.split(_SEP, path) if part]
    drive = re.match(r"[A-Za-z]:[\\/]", path) is not None
    if len(parts) < (2 if drive else 1) or not (drive or path[:1] in ("/", "\\")):
        return None
    body = _SEP.join(_component(part) for part in parts)
    return (_BEFORE_DRIVE, body) if drive else (_BEFORE_SLASH, _SEP + body)


def _spellings(path: str) -> list[str]:
    """The given and the resolved form of *path*; empty for a path that cannot be resolved."""
    try:
        return list(dict.fromkeys((os.path.abspath(path), os.path.realpath(path))))
    except (OSError, ValueError):
        return []


#: ``PATH`` -> the arch tool found on it. A tool that is not there yet is looked for again.
_found_tools: dict[str, str] = {}


def _arch_tool() -> str:
    """The arch tool that the arch tools of the server run: ``ARCH_MIND_BIN``, else ``arch-mind`` on ``PATH``, else empty."""
    configured, path = os.environ.get("ARCH_MIND_BIN", ""), os.environ.get("PATH", "")
    if not configured and path not in _found_tools and (found := shutil.which("arch-mind")):
        _found_tools[path] = os.path.abspath(found)
    return configured or _found_tools.get(path, "")


@lru_cache(maxsize=8)
def _own_folders(home: str, temp: str, arch: str) -> tuple[_Root, ...]:
    package = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parent = os.path.dirname(package)
    code = os.path.dirname(parent) if os.path.basename(parent) == "src" else package
    forms = _spellings(arch) if os.path.isabs(arch) else []
    tool = [os.path.dirname(form) for form in forms] + [os.path.dirname(os.path.dirname(form)) for form in forms[-1:]]
    folders = [code, sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, home, temp, *tool]
    return tuple(dict.fromkeys(_Root(form, SERVER_LABEL) for folder in folders if folder for form in _spellings(folder)))


@lru_cache(maxsize=64)
def _probe(roots: tuple[_Root, ...]) -> re.Pattern[str]:
    """Any root in any spelling, with no boundary: the cheap question that comes before any other work."""
    bodies = [found[1] for root in roots if (found := _body(root.path)) is not None]
    return re.compile("|".join(bodies) or r"(?!)", _FLAGS)


def _texts(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _texts(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _texts(item)


def _named_path(text: str, workspace: str) -> list[_Root]:
    """The absolute forms of an argument that is one path, each with the caller's spelling."""
    if len(text) > _MAX_ARGUMENT or "\0" in text or "\n" in text:
        return []
    if not ("/" in text or "\\" in text or text[:1] == "~" or text in (".", "..")):
        return []
    given = os.path.expanduser(text)
    bases = [given] if os.path.isabs(given) else [given, os.path.join(workspace, given)]
    kept = text.rstrip("/\\") or text
    forms = dict.fromkeys(form for base in bases for form in (base, *_spellings(base)))
    return [_Root(form, None if form.rstrip("/\\") == kept else kept) for form in forms]


class ServerRoots:
    """The rewrite for one call: *workspace* and *arguments* are read only when a text holds a root."""

    def __init__(self, workspace: str, arguments: Any = None) -> None:
        own = _own_folders(os.path.expanduser("~"), tempfile.gettempdir(), _arch_tool())
        self._workspace = workspace
        self._arguments = arguments
        self._roots = (*(_Root(form, WORKSPACE_LABEL) for form in _spellings(workspace)), *own)
        self._pattern: re.Pattern[str] | None = None
        self._labels: list[str | None] = []

    def seen_in(self, text: str) -> bool:
        """True when *text* can hold a root in any spelling."""
        return _probe(self._roots).search(text) is not None

    def _caller_paths(self) -> list[_Root]:
        found: dict[str, _Root] = {}
        for text in _texts(self._arguments):
            for match in islice(_probe(self._roots).finditer(text), _MAX_CALLER_PATHS):
                rest = _REST.match(text, match.end())
                path = text[match.start() : rest.end() if rest else match.end()].rstrip(".")
                found.setdefault(path, _Root(path, None))
            for root in _named_path(text, self._workspace):
                found.setdefault(root.path, root)
            if len(found) >= _MAX_CALLER_PATHS:
                break
        return list(found.values())

    def _compile(self) -> re.Pattern[str]:
        # The caller's paths come first, so of two equal paths the caller's spelling wins; the sort is stable.
        roots = sorted((*self._caller_paths(), *self._roots), key=lambda root: -len(re.findall(r"[^\\/]+", root.path)))
        pieces = []
        for root in roots:
            found = _body(root.path)
            if found is not None:
                pieces.append(f"({found[0]}{found[1]})")
                self._labels.append(root.label)
        return re.compile(f"(?:{'|'.join(pieces) or '(?!)'}){_END}", _FLAGS)

    def _named(self, match: re.Match[str]) -> str:
        label = self._labels[(match.lastindex or 1) - 1]
        return match.group(0) if label is None else label

    def hide(self, text: str) -> str:
        """*text* with each root replaced by its label."""
        if not self.seen_in(text):
            return text
        if self._pattern is None:
            self._pattern = self._compile()
        return self._pattern.sub(self._named, text)
