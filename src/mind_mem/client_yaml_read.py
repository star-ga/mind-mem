# Copyright 2026 STARGA, Inc.
"""The one file mind-mem adds to the ``read`` list of a YAML client config (aider).

The edit is made on the lines, so the comments and the other entries of the user stay. Each line that mind-mem adds or
extends carries a ``# mind-mem`` mark, which is how the removal knows its own item from the user's. PyYAML, when it is
installed, checks that an edit adds that item and changes nothing else; a file that fails the check stays as it is.
"""

from __future__ import annotations

import re
from typing import Any

from mind_mem.client_registry_schema import _MM_MARKER, UnsafeConfigError
from mind_mem.client_writers import _block_end, _find, _list_items, _skip, closing_bracket, yaml_quoted

__all__ = ["own_block", "with_read", "without_read"]

_QUOTED = r'"(?:\\.|[^"\\\n])*"'
#: The whole entry that an install writes where the file has no ``read`` key (also the unescaped one of earlier versions).
_BLOCK = re.compile(rf'^{_MM_MARKER} auto-config\nread: \["(?:(?!"\s*,)[^\n])*CLAUDE\.md"\]$\n?', re.MULTILINE)
#: An item on its own line in a block list of the user.
_ITEM = re.compile(rf"^[ \t]*- {_QUOTED}  {_MM_MARKER}$\n?", re.MULTILINE)
#: A flow list of the user with an item of mind-mem: the mark names the item.
_FLOW = re.compile(rf"^(?P<list>(?:read|\"read\"|'read')[ \t]*:[ \t]*\[.*?)  {_MM_MARKER} (?P<item>{_QUOTED})$", re.MULTILINE)
_LEFT = "left untouched; add the file in `content` to `read` by hand"


def _value(workspace: str) -> str:
    return f"{workspace}/CLAUDE.md"


def own_block(workspace: str) -> str:
    """What an install writes into a file that has no ``read`` key."""
    return f"{_MM_MARKER} auto-config\nread: [{yaml_quoted(_value(workspace))}]\n"


def _load(text: str) -> dict[str, Any] | None:
    """The parsed *text*, or ``None`` when PyYAML is not installed."""
    try:
        import yaml  # type: ignore[import-untyped]  # noqa: PLC0415
    except ImportError:  # pragma: no cover - optional
        return None
    try:
        doc = yaml.safe_load(text)
    except (yaml.YAMLError, ValueError) as exc:
        raise UnsafeConfigError(f"the file is not valid YAML ({exc.__class__.__name__}); {_LEFT}") from exc
    if doc is None:
        return {}
    if not isinstance(doc, dict):
        raise UnsafeConfigError(f"the file is not a YAML mapping; {_LEFT}")
    return doc


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else ([] if value is None else [value])


def _added(lines: list[str], idx: int, rest: str, item: str) -> list[str]:
    """*lines* with *item* in the ``read`` list that starts at ``lines[idx]``; a new list."""
    line = lines[idx]
    after_key = line.index(":") + 1
    value_at = after_key + len(line[after_key:]) - len(line[after_key:].lstrip())
    if line[value_at : value_at + 1] == "[":
        end = closing_bracket(line, value_at)
        if end is None:
            raise UnsafeConfigError(f"the `read` list runs over more than one line; {_LEFT}")
        inner = line[value_at + 1 : end].strip()
        separator = ", " if inner and not inner.endswith(",") else ""
        return [*lines[:idx], f"{line[:end]}{separator}{item}{line[end:]}  {_MM_MARKER} {item}", *lines[idx + 1 :]]
    if rest in ("", "null", "~"):
        head = line if not rest else "read:" + line[value_at + len(rest) :]
        end = _block_end(lines, idx, 0, dash_same=True)
        indent, items = _list_items(lines, idx + 1, end)
        if not items and any(not _skip(other) for other in lines[idx + 1 : end]):
            raise UnsafeConfigError(f"`read` is not a list; {_LEFT}")
        at = items[-1][1] if items else idx + 1
        entry = f"{' ' * (indent if items else 2)}- {item}  {_MM_MARKER}"
        return [*lines[:idx], head, *lines[idx + 1 : at], entry, *lines[at:]]
    if rest[0] in "|>&*{":
        raise UnsafeConfigError(f"`read` is not a list; {_LEFT}")
    # One file as a plain value: it becomes the first item of a list.
    comment = line[value_at + len(rest) :]
    return [*lines[:idx], f"read:{comment}", f"  - {rest}", f"  - {item}  {_MM_MARKER}", *lines[idx + 1 :]]


def with_read(text: str, workspace: str) -> str:
    """*text* with the workspace file in ``read``; unchanged when it is listed already."""
    value = _value(workspace)
    before = _load(text)
    had = _as_list(before.get("read")) if before is not None else []
    if value in had:
        return text
    lines = text.splitlines()
    found = _find(lines, "read", 0, len(lines), 0)
    if found is None:
        first = next((line for line in lines if not _skip(line)), "")
        if first.startswith("{"):
            raise UnsafeConfigError(f"the file uses YAML flow style; {_LEFT}")
        new = f"{text.rstrip()}\n\n{own_block(workspace)}" if text.strip() else own_block(workspace)
    else:
        new = "\n".join(_added(lines, *found, yaml_quoted(value))) + ("\n" if text.endswith("\n") else "")
    if before is not None and _load(new) != {**before, "read": [*had, value]}:
        raise UnsafeConfigError(f"the edit would change more than the `read` list; {_LEFT}")
    return new


def _without_item(found: re.Match[str]) -> str:
    """The flow list line without the item that its mark names."""
    line, item = found.group("list"), found.group("item")
    at = line.rfind(item)
    if at < 0:
        return found.group()
    before, after = line[:at], line[at + len(item) :]
    if before.endswith(", "):
        before = before[:-2]
    elif after.startswith(", "):
        after = after[2:]
    return before + after


def without_read(text: str) -> str:
    """*text* without what :func:`with_read` added; the same object of text when there is nothing."""
    new = text
    while (found := _BLOCK.search(new)) is not None:
        parts = [part for part in (new[: found.start()].rstrip(), new[found.end() :].strip("\n")) if part.strip()]
        new = "\n\n".join(parts) + "\n" if parts else ""
    return _FLOW.sub(_without_item, _ITEM.sub("", new))
