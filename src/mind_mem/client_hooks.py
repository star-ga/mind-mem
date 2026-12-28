# Copyright 2026 STARGA, Inc.
"""Take back what the hook phase of the installer wrote: command hooks, system notes and instruction blocks.

:mod:`mind_mem.client_mcp` removes the MCP entry. This module removes the rest, by the same rules: only what mind-mem
wrote goes, a file that cannot be read safely stays as it is, a changed file is backed up and replaced atomically, and a
file that holds what a backup of the install holds gets those exact bytes back.

A system note stands beside the user's own text in one setting (:func:`with_note`), so an install never replaces it.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterator
from typing import Any

from mind_mem.client_config_io import (
    BEFORE_MERGE,
    UnsafeConfigError,
    atomic_write_text,
    backup_file,
    backups_of,
    check_workspace_target,
    read_json_object,
    read_text_file,
    write_result,
)
from mind_mem.client_registry import _MM_MARKER, AGENT_REGISTRY, AgentSpec
from mind_mem.client_yaml_read import own_block, with_read, without_read

__all__ = ["runs_verb", "uninstall_config", "with_block", "with_note"]

#: One shell word with no operator and no expansion outside single quotes: what ``shlex.quote`` writes is one.
_WORD = r"""(?:'[^']*'|"[^"$`]*"|[^\s'";&|<>()`$])+"""
#: The commands that an install of this or an earlier version put on a client's events, also with the workspace in front.
#: A command is mind-mem's own only as a whole: one that the user joined to another command is the user's.
_COMMAND = re.compile(
    rf"(?:MIND_MEM_WORKSPACE={_WORD} )?(?:'[^']*/mm'|\"[^\"$`]*/mm\"|(?:[^\s'\";&|<>()`$]*/)?mm)"
    rf" (?:(?:status|resume-on-start)(?: --workspace {_WORD})?|capture --stdin"
    r"|inject(?: --agent claude-code)? --workspace [^;&|<>()`$\r\n]+)"
)
#: The sentence that an install of this or an earlier version wrote into a client's system text.
_NOTE = re.compile(
    r"(?:\n\n)?mind-mem workspace: (?:(?!mind-mem workspace: )[\s\S])*?"
    r"(?:; run `mm inject --agent gemini(?: \"<question>\")?` (?:before answering|for context)\."
    r"|\. Run `mm inject --agent continue(?: \"<question>\")?` before composing responses\."
    r"|\. Use `mm inject --agent zed(?: \"<question>\")?` for context\.)"
)


def runs_verb(command: object, verb: str) -> bool:
    """True for a hook command that is *verb* alone, with or without its workspace."""
    return isinstance(command, str) and re.fullmatch(rf"{re.escape(verb)}(?: --workspace {_WORD})?", command) is not None


#: Instruction blocks that earlier versions wrote: ``--force`` replaces one and uninstall takes one out.
_FORMER_BLOCKS = (
    f'{_MM_MARKER}: agent instructions (auto-written)\n\nBefore every response, run `mm context "$QUERY"` and prepend the output.\n',
    f"{_MM_MARKER}\nmind-mem workspace: {{ws}}\nUse `mm inject --agent cursor` before answering.\n",
    f"{_MM_MARKER}\nworkspace: {{ws}}\nprefer `mm inject --agent windsurf`.\n",
    f"{_MM_MARKER}\nmind-mem workspace: {{ws}}\nRun `mm inject --agent cline` before tool use.\n",
    f"{_MM_MARKER}\nmind-mem workspace: {{ws}}\nUse `mm inject --agent roo` before answering.\n",
    f"{_MM_MARKER}: GitHub Copilot workspace instructions\n\nThis repository uses mind-mem for persistent memory. Before answering, "
    "consult memory with `mm inject --agent copilot`. Respect ADR / DECISION blocks; route new decisions through `propose_update` "
    "rather than modifying them directly.\n",
)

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


def _blocks(spec: AgentSpec, text: str) -> list[tuple[int, int]]:
    """The spans of *text* that hold exactly a block that an install wrote, of this or an earlier version."""
    known = {spec.content_tmpl, *_FORMER_BLOCKS, *(other.content_tmpl for other in AGENT_REGISTRY.values())} - {""}
    spans: list[tuple[int, int]] = []
    for template in sorted(known, key=len, reverse=True):
        pattern = "^" + "[^\\n]*".join(re.escape(part) for part in template.rstrip("\n").split("{ws}")) + "$\n?"
        for found in re.finditer(pattern, text, re.MULTILINE):
            if all(found.end() <= start or found.start() >= end for start, end in spans):
                spans.append(found.span())
    return sorted(spans)


def with_block(spec: AgentSpec, text: str, block: str) -> str:
    """*text* with *block* in the place of the blocks of an install, else at its end. The text of the user stays."""
    spans = _blocks(spec, text)
    if not spans:
        if _MM_MARKER in text:
            raise UnsafeConfigError("the mind-mem block was changed after the install, or no install wrote it; left untouched")
        return f"{text.rstrip()}\n\n{block}" if text.strip() else block
    for start, end in reversed(spans[1:]):
        text = text[:start] + text[end:]
    start, end = spans[0]
    return text[:start] + block + text[end:]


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
    for backup in backups_of(path):
        try:
            with open(backup, encoding="utf-8", newline="") as handle:
                text = handle.read()
        except (OSError, UnicodeDecodeError):
            continue
        yield backup, text  # after the file is closed: the caller can remove it, and Windows removes no open file


#: Seconds between the backup of an install and its write of the file.
_SAME_INSTALL = 30.0


def _is_unedited(path: str) -> bool:
    """True when the file *path* was last written with its newest backup, by an install. A text that is in no part of an edited
    file is one that the user took out: it stays in the backup."""
    newest = max((os.stat(backup).st_ctime for backup in backups_of(path)), default=0.0)
    return os.stat(path).st_mtime - newest < _SAME_INSTALL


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
    earlier = (_get(_json(text), keys) for backup, text in _backups(path) if BEFORE_MERGE not in os.path.basename(backup))
    return _put(doc, keys, next((found for found in earlier if not (isinstance(found, str) and _NOTE.search(found))), None))


def _without_empty(value: Any) -> Any:
    """*value* without the empty containers: one that was empty before the install is gone after the removal."""
    if isinstance(value, dict):
        return {key: item for key, item in ((k, _without_empty(v)) for k, v in value.items()) if item not in ({}, [])}
    return value


def _json_removed(spec: AgentSpec, path: str, workspace: str) -> tuple[str, bool, Callable[[str], bool]]:
    """``(new text, whether it changed, whether a backup's text holds the same document)``."""
    doc, fmt = read_json_object(path) or {}, spec.config_fmt
    if fmt == "json-claude-hooks":
        new = _without_commands(doc)
    elif fmt in _NOTE_KEYS:
        new = _without_note(doc, _NOTE_KEYS[fmt], path)
    else:
        keys = _ENTRY_KEYS[fmt]
        new = _put(doc, keys, None) if _get(doc, keys) is not None else doc

    def same(backup: str) -> bool:
        return _json(backup) is not None and _without_empty(_json(backup)) == _without_empty(new)

    return json.dumps(new, indent=2) if new else "", new != doc, same


def _read_removed(text: str, workspace: str) -> tuple[str, bool, Callable[[str], bool]]:
    """The ``read`` entry of mind-mem goes from a YAML file; the list and the comments of the user stay."""
    if (new := without_read(text)) == text:
        if _MM_MARKER in text:
            raise UnsafeConfigError("the mind-mem entry was changed after the install; left untouched")
        return text, False, lambda _backup: False

    def same(backup: str) -> bool:
        backup = backup.replace("\r\n", "\n")
        if without_read(backup) != backup:  # a second install backed up a file that held the entry already
            return False
        try:  # the file is what an install made of this backup, or the backup is what is left of the file
            return backup.rstrip() == new.rstrip() or with_read(backup, workspace).rstrip() == text.rstrip()
        except UnsafeConfigError:
            return False

    return new, True, same


def _text_removed(spec: AgentSpec, path: str, workspace: str) -> tuple[str, bool, Callable[[str], bool]]:
    text = read_text_file(path) or ""
    if spec.config_fmt == "yaml-block":
        return _read_removed(text, workspace)
    if not (spans := _blocks(spec, text)):
        if _MM_MARKER in text:
            raise UnsafeConfigError("the mind-mem block was changed after the install; left untouched")
        return text, False, lambda _backup: False
    starts, ends = [0, *(end for _start, end in spans)], [*(start for start, _end in spans), len(text)]
    between = [text[start:end] for start, end in zip(starts, ends)]
    parts = [part for part in (between[0].rstrip(), *(piece.strip("\n") for piece in between[1:])) if part.strip()]
    new = "\n\n".join(parts) + "\n" if parts else ""
    return new, True, lambda backup: backup.replace("\r\n", "\n").rstrip() == new.rstrip()


def _holds_ours(spec: AgentSpec, text: str) -> bool:
    text = text.replace("\r\n", "\n")  # an editor of Windows saved the copy
    return without_read(text) != text if spec.config_fmt == "yaml-block" else bool(_blocks(spec, text))


def _as_installed(spec: AgentSpec, path: str, workspace: str) -> bool:
    """True when the file holds what an install writes into an empty file, and nothing that the user set."""
    if spec.config_fmt.startswith("json-"):
        from mind_mem.hook_installer import _JSON_MERGERS  # noqa: PLC0415 - that module imports this one

        fresh = _JSON_MERGERS[spec.config_fmt]({}, workspace)[0]
        return bool(_without_empty(read_json_object(path) or {}) == _without_empty(fresh))
    block = own_block(workspace) if spec.config_fmt == "yaml-block" else spec.content_tmpl.format(ws=workspace)
    return (read_text_file(path) or "").strip() == block.strip()


def uninstall_config(agent: str, workspace: str, *, dry_run: bool = False) -> dict:
    """Remove from *agent*'s settings or instruction file what the hook phase of the installer wrote there."""
    spec = AGENT_REGISTRY.get(agent)
    if spec is None:
        raise ValueError(f"unknown agent: {agent!r}")
    path = spec.expand_path(workspace)
    base = {"agent": agent, "path": path, "written": False, "removed": False}
    if spec.config_fmt == "none":
        return {**base, "reason": "no instruction file"}
    try:
        check_workspace_target(spec.path_tmpl, path, workspace)
        if not os.path.isfile(path):
            return {**base, "reason": "no instruction file"}
        text, changed, same = (_json_removed if spec.config_fmt.startswith("json-") else _text_removed)(spec, path, workspace)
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
        if spec.config_fmt in ("text-block", "yaml-block"):  # an earlier ``--force`` put the block in the place of the user's text
            for backup, original in _backups(path) if _is_unedited(path) else ():
                if BEFORE_MERGE in os.path.basename(backup):  # that install kept the text: the user took it out later
                    continue
                if original.strip() and not _holds_ours(spec, original):
                    atomic_write_text(os.path.realpath(path), original)
                    os.unlink(backup)
                    return {**base, "written": True, "removed": True, "restored": True, "content": original}
        target = os.path.realpath(path)
        gone = {**base, "removed": True, "deleted": True, "content": ""}
        if not _as_installed(spec, target, workspace):  # the user had set something on an entry of mind-mem
            gone["backup"] = backup_file(target, "uninstall")
        if spec.config_fmt in ("text-block", "yaml-block"):
            kept = [backup for backup, original in _backups(path) if original.strip() and not _holds_ours(spec, original)]
            gone.update({"earlier_text": kept[0]} if kept else {})
        os.unlink(target)
        return gone
    return {**write_result(agent, path, text, merged=True, step="uninstall"), "removed": True}
