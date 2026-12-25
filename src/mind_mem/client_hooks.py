# Copyright 2026 STARGA, Inc.
"""Take back what the hook phase of the installer wrote: command hooks, system notes and instruction blocks.

:mod:`mind_mem.client_mcp` removes the MCP entry. This module removes the rest, by the same rules: only what mind-mem
wrote goes, a file that cannot be read safely stays as it is, a changed file is backed up and replaced atomically, and a
file that holds what a backup of the install holds gets those exact bytes back.

A system note stands beside the user's own text in one setting (:func:`with_note`), so an install never replaces it.
"""

from __future__ import annotations

import glob
import json
import os
import re
from collections.abc import Callable, Iterator
from typing import Any

from mind_mem.client_config_io import BACKUP_INFIX, UnsafeConfigError, atomic_write_text, read_json_object, read_text_file
from mind_mem.client_mcp import write_result
from mind_mem.client_registry import _MM_MARKER, AGENT_REGISTRY, AgentSpec

__all__ = ["uninstall_config", "with_note"]

#: The commands that an install of this or an earlier version put on a client's events, also with the workspace in front.
_COMMAND = re.compile(
    r"(?:MIND_MEM_WORKSPACE=(?:'[^']*'|\"[^\"]*\"|\S+) )?(?:'[^']*/mm'|\"[^\"]*/mm\"|(?:\S*/)?mm)"
    r" (?:(?:status|resume-on-start)(?: --workspace (?:'[^']*'|\"[^\"]*\"|[^\s'\"])+)?|capture --stdin|inject --workspace .*)"
)
_NOTE = re.compile(r"(?:\n\n)?mind-mem workspace: [^\n]*`mm inject --agent (?:gemini|continue|zed) [^\n]*")

#: The setting that holds the system note, by format.
_NOTE_KEYS = {
    "json-gemini": ("system_instruction",),
    "json-continue": ("systemMessage",),
    "json-zed": ("assistant", "default_system_message"),
}
#: The entry that is mind-mem's own, by format.
_ENTRY_KEYS = {
    "json-openclaw-hooks": ("hooks", "internal", "entries", "mind-mem"),
    "json-generic": ("mind_mem",),
}


def with_note(value: Any, note: str) -> str:
    """The user's system text *value* with *note* as its last paragraph, in the place of an earlier note."""
    if value is None:
        return note
    if not isinstance(value, str):
        raise UnsafeConfigError("the system text of this client is not plain text; left untouched — add the note in `content` by hand")
    own = _NOTE.sub("", value)
    return f"{own}\n\n{note}" if own.strip() else note


def _get(doc: Any, keys: tuple[str, ...]) -> Any:
    for key in keys:
        doc = doc.get(key) if isinstance(doc, dict) else None
    return doc


def _put(doc: dict, keys: tuple[str, ...], value: Any) -> dict:
    """*doc* with *value* at *keys*, a new object. ``None`` takes the key away, and each container that is empty then."""
    new = (_put(doc[keys[0]], keys[1:], value) or None) if keys[1:] else value
    return {key: new if key == keys[0] else item for key, item in doc.items() if key != keys[0] or new is not None}


def _backups(path: str) -> Iterator[tuple[str, str]]:
    """``(path, exact text)`` of each backup that an install made of *path*, the newest first."""
    for backup in sorted(glob.glob(glob.escape(path) + BACKUP_INFIX + "*"), reverse=True):
        try:
            with open(backup, encoding="utf-8", newline="") as handle:
                yield backup, handle.read()
        except (OSError, UnicodeDecodeError):
            continue


def _json(text: str) -> Any:
    try:
        return json.loads(text) if text.strip() else {}
    except ValueError:
        return None


def _without_commands(doc: dict) -> dict:
    """*doc* without the hook commands of mind-mem. A hook of the user stays, also one in the same entry."""

    def ours(hook: Any) -> bool:
        return isinstance(hook, dict) and isinstance(hook.get("command"), str) and _COMMAND.fullmatch(hook["command"]) is not None

    def kept(entries: list) -> Iterator[Any]:
        for entry in entries:
            inner = entry.get("hooks") if isinstance(entry, dict) else None
            if isinstance(inner, list) and any(map(ours, inner)):
                if rest := [hook for hook in inner if not ours(hook)]:
                    yield {**entry, "hooks": rest}
            elif not ours(entry):
                yield entry

    for event, entries in (doc.get("hooks") or {}).items() if isinstance(doc.get("hooks") or {}, dict) else ():
        if isinstance(entries, list) and (rest := list(kept(entries))) != entries:
            doc = _put(doc, ("hooks", event), rest or None)
    return doc


def _without_note(doc: dict, keys: tuple[str, ...], path: str) -> dict:
    """*doc* without the note. An earlier version put it in the place of the user's text: that comes back from the backup."""
    value = _get(doc, keys)
    if not isinstance(value, str) or not _NOTE.search(value):
        return doc
    if own := _NOTE.sub("", value):
        return _put(doc, keys, own)
    earlier = (_get(_json(text), keys) for _backup, text in _backups(path))
    return _put(doc, keys, next((found for found in earlier if not (isinstance(found, str) and _NOTE.search(found))), None))


def _json_removed(spec: AgentSpec, path: str) -> tuple[str, bool, Callable[[str], bool]]:
    """``(new text, whether it changed, whether a backup's text holds the same document)``."""
    doc, fmt = read_json_object(path) or {}, spec.config_fmt
    if fmt == "json-claude-hooks":
        new = _without_commands(doc)
    elif fmt in _NOTE_KEYS:
        new = _without_note(doc, _NOTE_KEYS[fmt], path)
    else:
        keys = _ENTRY_KEYS[fmt]
        new = _put(doc, keys, None) if _get(doc, keys) is not None else doc

    def full(value: Any) -> Any:  # a container that was empty before the install is gone now
        if isinstance(value, dict):
            return {key: item for key, item in ((k, full(v)) for k, v in value.items()) if item not in ({}, [])}
        return value

    return json.dumps(new, indent=2) if new else "", new != doc, lambda text: _json(text) is not None and full(_json(text)) == full(new)


def _text_removed(spec: AgentSpec, path: str) -> tuple[str, bool, Callable[[str], bool]]:
    text = read_text_file(path) or ""
    block = "[^\\n]*".join(re.escape(part) for part in spec.content_tmpl.split("{ws}"))
    if (found := re.search(block, text)) is None:
        if _MM_MARKER in text:
            raise UnsafeConfigError("the mind-mem block was changed after the install; left untouched")
        return text, False, lambda _backup: False
    parts = [part for part in (text[: found.start()].rstrip(), text[found.end() :].strip("\n")) if part.strip()]
    new = "\n\n".join(parts) + "\n" if parts else ""
    return new, True, lambda backup: backup.replace("\r\n", "\n").rstrip() == new.rstrip()


def uninstall_config(agent: str, workspace: str, *, dry_run: bool = False) -> dict:
    """Remove from *agent*'s settings or instruction file what the hook phase of the installer wrote there."""
    spec = AGENT_REGISTRY.get(agent)
    if spec is None:
        raise ValueError(f"unknown agent: {agent!r}")
    path = spec.expand_path(workspace)
    base = {"agent": agent, "path": path, "written": False, "removed": False}
    if spec.config_fmt == "none" or not os.path.isfile(path):
        return {**base, "reason": "no instruction file"}
    try:
        text, changed, same = (_json_removed if spec.config_fmt.startswith("json-") else _text_removed)(spec, path)
    except UnsafeConfigError as exc:
        return {**base, "skipped": True, "reason": f"{exc}; remove the mind-mem part by hand"}
    if not changed:
        return {**base, "reason": "no mind-mem part"}
    if dry_run:
        return {**base, "removed": True, "content": text}
    for backup, original in _backups(path):
        if same(original):
            atomic_write_text(os.path.realpath(path), original)
            os.unlink(backup)  # the file holds its exact bytes now
            return {**base, "written": True, "removed": True, "restored": True, "content": original}
    if not text.strip():  # nothing but what the install wrote
        os.unlink(os.path.realpath(path))
        return {**base, "removed": True, "deleted": True, "content": ""}
    return {**write_result(agent, path, text, merged=True, step="uninstall"), "removed": True}
