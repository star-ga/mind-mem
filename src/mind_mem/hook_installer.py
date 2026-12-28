# Copyright 2026 STARGA, Inc.
"""Agent hook auto-capture installer + event schema (v2.6.0, v2.7.0).

Ships the hook-event JSON Schema, a privacy filter that strips
secrets before persistence, an observation → block pipeline, and a
cross-agent installer that writes the right config file for each
target CLI.

The hooks themselves are plain shell + JSON — this module is the
Python surface that keeps them in sync between installs and that
gives downstream code a single validated hook-event shape to consume.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import time
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from mind_mem.client_config_io import UnsafeConfigError, check_workspace_target, read_json_object, read_text_file
from mind_mem.client_paths import expand
from mind_mem.gateway_hook import refresh_copy
from mind_mem.secret_text import privacy_filter

# ---------------------------------------------------------------------------
# Hook event schema
# ---------------------------------------------------------------------------


HOOK_EVENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["type", "timestamp", "project", "session_id"],
    "properties": {
        "type": {
            "type": "string",
            "enum": [
                "SessionStart",
                "PostToolUse",
                "PreCompact",
                "SessionEnd",
                "UserPromptSubmit",
                "Stop",
                "Notification",
                "PreToolUse",
                "SubagentStop",
                "PostUserMessage",
                "OnError",
                "OnWarning",
            ],
        },
        "timestamp": {"type": "string"},
        "tool": {"type": ["string", "null"]},
        "input_hash": {"type": ["string", "null"]},
        "output_summary": {"type": ["string", "null"]},
        "project": {"type": "string"},
        "session_id": {"type": "string"},
    },
}


@dataclass
class HookEvent:
    type: str
    timestamp: str
    project: str
    session_id: str
    tool: Optional[str] = None
    input_hash: Optional[str] = None
    output_summary: Optional[str] = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "timestamp": self.timestamp,
            "tool": self.tool,
            "input_hash": self.input_hash,
            "output_summary": self.output_summary,
            "project": self.project,
            "session_id": self.session_id,
        }


def validate_event(event: Mapping[str, Any]) -> list[str]:
    """Lightweight schema check — no `jsonschema` dependency."""
    errors: list[str] = []
    required = HOOK_EVENT_SCHEMA["required"]
    for key in required:
        if key not in event:
            errors.append(f"missing required field: {key!r}")
    allowed_types = HOOK_EVENT_SCHEMA["properties"]["type"]["enum"]
    if event.get("type") not in allowed_types:
        errors.append(f"invalid type: {event.get('type')!r}")
    return errors


# ---------------------------------------------------------------------------
# Observation → block pipeline
# ---------------------------------------------------------------------------


def observation_to_block(
    event: Mapping[str, Any],
    *,
    window_seconds: int = 300,
    seen_hashes: Optional[set[str]] = None,
) -> Optional[dict]:
    """Turn a hook event into a structured block dict.

    Performs 5-minute SHA-256 dedup (the ``seen_hashes`` set is the
    caller's responsibility to keep window-scoped) plus privacy
    filtering, and returns None when the event should be dropped
    (duplicate or empty after filter).
    """
    if validate_event(event):
        return None
    raw = event.get("output_summary") or event.get("input_hash") or ""
    filtered = privacy_filter(str(raw))
    if not filtered.strip():
        return None
    digest = hashlib.sha256(filtered.encode("utf-8")).hexdigest()[:16]
    if seen_hashes is not None:
        if digest in seen_hashes:
            return None
        seen_hashes.add(digest)
    return {
        "_id": f"OBS-{event.get('session_id', 'unknown')}-{digest}",
        "type": "observation",
        "tool": event.get("tool"),
        "summary": filtered,
        "timestamp": event.get("timestamp", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
        "project": event.get("project", ""),
        "session_id": event.get("session_id", ""),
        "quality_score": min(100, max(0, 40 + len(filtered) // 16)),
    }


# ---------------------------------------------------------------------------
# Installer — registry-driven for all supported AI clients
# ---------------------------------------------------------------------------
#
# The registry (AgentSpec + AGENT_REGISTRY) lives in client_registry /
# client_registry_data, the MCP dialect writers in client_writers and MCP
# registration in client_mcp. They are re-exported here so existing imports
# keep working.


import glob as _glob
import shutil as _shutil

from mind_mem.client_hooks import runs_verb, uninstall_config, with_block, with_note
from mind_mem.client_mcp import (
    NO_MCP_REASON,
    install_mcp_config,
    mcp_server_spec,
    refused_result,
    uninstall_mcp_config,
    write_result,
)
from mind_mem.client_registry import _MM_MARKER, AGENT_REGISTRY, MEMORY_PROTOCOL_SNIPPET, AgentSpec
from mind_mem.client_writers import JSON_WRITERS as _MCP_WRITERS_JSON  # noqa: F401 (re-export)
from mind_mem.client_writers import TEXT_WRITERS as _MCP_WRITERS_TEXT  # noqa: F401 (re-export)
from mind_mem.client_yaml_read import own_block, with_read, without_read

# ---------------------------------------------------------------------------
# Format writers — each (existing_text_or_dict, workspace) → (new, merged,
# skipped). Workspace is passed so format writers can render workspace paths.
# ---------------------------------------------------------------------------


def _merge_claude_hooks(existing: dict, workspace: str) -> tuple[dict, bool]:
    """Idempotent hook merge for Claude Code settings.json.

    Claude Code's hook schema requires each event entry to be
    ``{"matcher": "<pattern>", "hooks": [{"type": "command",
    "command": "..."}]}`` — NOT the bare ``{"command": "..."}``
    shape this installer used prior to v1.9.2. Bare entries would
    silently be accepted into settings.json but Claude Code would
    report them as "protected file can't be edited directly" style
    errors at runtime and continuously block Stop / PostToolUse.
    v1.9.2 writes the nested shape AND detects the legacy flat
    shape so re-running install does not produce duplicates.

    Each command names *workspace* (``--workspace <path>``): a hook runs in
    whatever folder the client opens. The commands:
      SessionStart → ``mm status`` — prints workspace status JSON;
          Claude Code picks it up at session start as context.
      SessionStart → ``mm resume-on-start`` — the active task frame's
          resume brief, data-framed (see :mod:`mind_mem.data_marking`)
          because what it prints goes straight into a system prompt.
      Stop        → ``mm status`` — final-state log on session end.

    The prior ``PostToolUse → mm capture --stdin`` hook has been
    removed: ``mm capture`` is not yet a CLI subcommand (only exists
    in the design doc). PostToolUse fires after every tool call, so
    installing a broken command there produced a cascading error
    loop that blocked further edits. Will be re-added as
    ``mm capture --stdin`` once that subcommand ships.

    The prior ``SessionStart → mm inject --workspace X`` hook had a
    latent bug: ``mm inject`` requires a positional query argument
    that SessionStart cannot provide. It was swapped to ``mm status``
    with a note promising a future query-free verb. That verb now
    exists as ``mm resume-on-start`` and is installed here beside
    ``mm status``, so a session again starts with actual memory in
    front of it rather than a status blob. It takes no arguments and
    exits 0 unconditionally, which is what makes it safe on a hook.
    """
    out = json.loads(json.dumps(existing))
    hooks = out.setdefault("hooks", {})
    wanted = [
        ("SessionStart", "mm status"),
        ("SessionStart", "mm resume-on-start"),
        ("Stop", "mm status"),
    ]
    changed = False
    for event, verb in wanted:
        command = f"{verb} --workspace {_hook_path(workspace)}"
        entries = hooks.setdefault(event, [])
        if not isinstance(entries, list):
            continue
        # Idempotency: match either the new nested shape OR the legacy
        # bare-command shape (pre-v1.9.2 installs) so re-running does
        # not duplicate. Also migrate any legacy entries in-place, and a
        # command of ours with no workspace or another one.
        already = False
        for i, e in enumerate(entries):
            if not isinstance(e, dict):
                continue
            # Legacy flat shape — replace in place.
            if "hooks" not in e and runs_verb(e.get("command"), verb):
                entries[i] = _nested_hook(command)
                already = True
                changed = True
                break
            # New nested shape — check inner commands.
            for inner in e.get("hooks", []):
                if isinstance(inner, dict) and runs_verb(inner.get("command"), verb):
                    changed = changed or inner["command"] != command
                    inner["command"] = command
                    already = True
                    break
            if already:
                break
        if not already:
            entries.append(_nested_hook(command))
            changed = True
    return out, changed


def _hook_path(path: str) -> str:
    """*path* as one word of a hook command. On Windows the client can run it with ``cmd.exe``, PowerShell or a POSIX
    shell: a path in double quotes with ``/`` is one word in all three. A name with a character that one of them expands
    is quoted for a POSIX shell."""
    if os.name == "nt" and not re.search(r"[$`%!]", path):
        return '"' + path.replace("\\", "/") + '"'
    return shlex.quote(path)


def _nested_hook(command: str, matcher: str = "") -> dict:
    """Return the Claude-Code-required nested hook entry shape."""
    return {
        "matcher": matcher,
        "hooks": [{"type": "command", "command": command}],
    }


def _merge_openclaw_hooks(existing: dict, workspace: str) -> tuple[dict, bool]:
    """OpenClaw / Nanoclaw / Nemoclaw hook registry merge.

    All three share the claw-family hooks JSON shape at
    ``.hooks.internal.entries.mind-mem`` so we reuse this merger.
    """
    out = json.loads(json.dumps(existing))
    hooks = out.setdefault("hooks", {}).setdefault("internal", {}).setdefault("entries", {})
    # v1.9.2: `mm capture` and `mm vault status` are not CLI
    # subcommands (only exist in the design doc). Use `mm status`
    # until those ship. `mm inject` still requires a query positional;
    # openclaw passes one when it fires the hook, so the inject entry
    # supplies only the flags.
    #
    # Two flags were wrong and made the hook fail on every fire:
    # `--agent openclaw` is not a KNOWN agent (raises UnknownAgentError;
    # valid = claude-code/codex/gemini/cursor/windsurf/aider/generic) and
    # `mm inject` has no `--workspace` flag (argparse rejects it). The
    # workspace resolves from the `MIND_MEM_WORKSPACE` env openclaw
    # exports to hook children (and the entry `workspace` field), so
    # neither flag is needed — `--agent generic` is the correct tag.
    # The entry of the user keeps its other keys and variables.
    present = hooks.get("mind-mem")
    present = present if isinstance(present, dict) else {}
    env = present.get("env")
    target = {
        **present,
        "enabled": True,
        "env": {**(env if isinstance(env, dict) else {}), "MIND_MEM_WORKSPACE": workspace},
        "workspace": workspace,
        "commands": {
            "inject": "mm inject --agent generic",
            "capture": "mm status",
            "status": "mm status",
        },
    }
    changed = present != target
    if changed:
        hooks["mind-mem"] = target
    return out, changed


def _merge_gemini(existing: dict, workspace: str) -> tuple[dict, bool]:
    """Gemini settings.json system_instruction injection."""
    instr = f'mind-mem workspace: {workspace}; run `mm inject --agent gemini "<question>"` before answering.'
    text = with_note(existing.get("system_instruction"), instr)
    return {**existing, "system_instruction": text}, existing.get("system_instruction") != text


def _merge_continue(existing: dict, workspace: str) -> tuple[dict, bool]:
    """Continue.dev config.json: inject a systemMessage."""
    out = json.loads(json.dumps(existing))
    sys_msg = f'mind-mem workspace: {workspace}. Run `mm inject --agent continue "<question>"` before composing responses.'
    sys_msg = with_note(out.get("systemMessage"), sys_msg)
    if out.get("systemMessage") == sys_msg:
        return out, False
    out["systemMessage"] = sys_msg
    return out, True


def _merge_zed(existing: dict, workspace: str) -> tuple[dict, bool]:
    """Zed settings.json: inject assistant default_model_instructions."""
    out = json.loads(json.dumps(existing))
    assistant = out.setdefault("assistant", {})
    sys_msg = f'mind-mem workspace: {workspace}. Use `mm inject --agent zed "<question>"` for context.'
    sys_msg = with_note(assistant.get("default_system_message"), sys_msg)
    if assistant.get("default_system_message") == sys_msg:
        return out, False
    assistant["default_system_message"] = sys_msg
    return out, True


def _merge_generic_json(existing: dict, workspace: str) -> tuple[dict, bool]:
    """Fallback JSON merge — sets {"mind_mem": {...}} key."""
    target = {
        "enabled": True,
        "workspace": workspace,
        "inject_cmd": "mm inject --agent generic",
    }
    out = dict(existing)
    if out.get("mind_mem") == target:
        return out, False
    out["mind_mem"] = target
    return out, True


_JSON_MERGERS: dict[str, Any] = {
    "json-claude-hooks": _merge_claude_hooks,
    "json-openclaw-hooks": _merge_openclaw_hooks,
    "json-gemini": _merge_gemini,
    "json-continue": _merge_continue,
    "json-zed": _merge_zed,
    "json-generic": _merge_generic_json,
}


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def _path_exists(pattern: str, workspace: str) -> bool:
    expanded = expand(pattern, workspace)
    if "*" in expanded:
        return bool(_glob.glob(expanded))
    return os.path.exists(expanded)


def detect_installed_agents(workspace: str) -> list[str]:
    """Return the names of agents whose binary is on PATH or whose
    config dir exists. Always includes agents flagged ``always_offer``
    (typically GitHub Copilot, which is near-universal).

    Auto-detection is non-invasive: no processes spawned, no network
    calls. Just :func:`os.path.exists` + :func:`shutil.which`.
    """
    out: list[str] = []
    for spec in AGENT_REGISTRY.values():
        hit = False
        for bin_name in spec.detect_binaries:
            if _shutil.which(bin_name):
                hit = True
                break
        if not hit:
            for p in spec.detect_paths:
                if _path_exists(p, workspace):
                    hit = True
                    break
        if not hit and spec.always_offer:
            hit = True
        if hit:
            out.append(spec.name)
    return out


# ---------------------------------------------------------------------------
# Install (single + all)
# ---------------------------------------------------------------------------


_refused_result = refused_result
_write_result = write_result


def _own_part(spec: AgentSpec, workspace: str) -> str:
    """What an install of the hook phase writes for *spec* into an empty file: mind-mem's own part alone."""
    if spec.config_fmt in _JSON_MERGERS:
        return json.dumps(_JSON_MERGERS[spec.config_fmt]({}, workspace)[0], indent=2)
    return own_block(workspace) if spec.config_fmt == "yaml-block" else spec.content_tmpl.format(ws=workspace)


def _merged_text(spec: AgentSpec, text: str, workspace: str, force: bool) -> str:
    """*text* with mind-mem's part; ``force`` puts it in the place of the part of an earlier install."""
    if spec.config_fmt == "yaml-block":
        return with_read(without_read(text) if force else text, workspace)
    return with_block(spec, text, _own_part(spec, workspace))


def install_config(
    agent: str,
    workspace: str,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> dict:
    """Generate (and optionally write) the config file *agent* expects.

    Existing files are parsed + merged (JSON formats) or appended once under
    the ``# mind-mem`` marker (text/yaml formats): the user's own text and
    settings stay. ``force=True`` also replaces a block of an earlier install
    or of another workspace; a block that the user changed stays as it is.

    Returns::

        {"agent": ..., "path": ..., "written": bool,
         "content": ..., "merged": bool, "skipped": bool}

    For a gateway that has a copy of the hook files, also what
    :func:`~mind_mem.gateway_hook.refresh_copy` replaced.
    """
    spec = AGENT_REGISTRY.get(agent)
    if spec is None:
        raise ValueError(f"unknown agent: {agent!r}")
    result = _install_client_config(spec, workspace, dry_run=dry_run, force=force)
    if spec.config_fmt == "json-openclaw-hooks":
        return {**result, **refresh_copy(spec.expand_path(workspace), dry_run=dry_run)}
    return result


def _install_client_config(spec: AgentSpec, workspace: str, *, dry_run: bool, force: bool) -> dict:
    """The config file of :func:`install_config`."""
    agent = spec.name
    path = spec.expand_path(workspace)
    merged = False
    skipped = False
    fmt = spec.config_fmt

    if fmt != "none":
        try:  # before the file is read: what stands behind such a link is not ours to show
            check_workspace_target(spec.path_tmpl, path, workspace)
        except UnsafeConfigError as exc:
            return _refused_result(agent, path, _own_part(spec, workspace), str(exc))

    if fmt in _JSON_MERGERS:
        merger = _JSON_MERGERS[fmt]
        # Always load the existing JSON even when --force is set. `force`
        # semantically means "write even if no changes" — it must not mean
        # "drop every other key in the file". Without this, `mm install-all
        # --force` against a config that holds siblings of the mind-mem
        # entry (openclaw.json has Telegram, Discord, channels, agents,
        # gateway, wizard, etc. all at the same top level) produces a
        # minimal JSON containing only the mind-mem entry, silently
        # truncating the other sections.
        #
        # A file that exists but is not a strict-JSON object (JSONC with
        # comments, a typo, an unreadable file) is never rewritten: treating
        # it as {} is exactly how the user's whole config used to be
        # replaced by the mind-mem entry alone.
        try:
            loaded_obj = read_json_object(path)
        except UnsafeConfigError as exc:
            return _refused_result(agent, path, merger({}, workspace)[0], str(exc))
        existing: dict = loaded_obj if loaded_obj is not None else {}
        try:
            content, changed = merger(existing, workspace)
        except UnsafeConfigError as exc:
            return _refused_result(agent, path, merger({}, workspace)[0], str(exc))
        merged = os.path.isfile(path) and not force
        skipped = merged and not changed
    elif fmt in ("text-block", "yaml-block"):
        block = _own_part(spec, workspace)
        content = block
        if os.path.isfile(path):
            try:
                existing_text = read_text_file(path) or ""
                if _MM_MARKER in existing_text and not force:
                    content, skipped = existing_text, True
                else:
                    content = _merged_text(spec, existing_text, workspace, force)
                    merged, skipped = True, not force and content == existing_text
            except UnsafeConfigError as exc:
                return _refused_result(agent, path, block, str(exc))
    elif fmt == "none":
        # No instruction file for this client: the MCP registration (or the
        # manual steps) carries the whole integration.
        target = spec.mcp_path_tmpl and spec.expand_mcp_path(workspace)
        note = f"{spec.description}: no instruction file; " + (f"MCP entry goes to {target}" if target else f"manual setup — {spec.manual}")
        return {
            "agent": agent,
            "path": path,
            "written": False,
            "content": note,
            "entry": note,
            "merged": False,
            "skipped": True,
            "reason": "no instruction file",
        }
    else:
        raise ValueError(f"unknown config_fmt: {fmt!r} for agent {agent!r}")

    serialised = json.dumps(content, indent=2) if isinstance(content, dict) else content
    own = _own_part(spec, workspace)  # what a command may print: ``content`` is the whole file
    if dry_run:
        return {
            "agent": agent,
            "path": path,
            "written": False,
            "content": serialised,
            "entry": own,
            "merged": merged,
            "skipped": skipped,
        }
    if skipped:
        return {
            "agent": agent,
            "path": path,
            "written": False,
            "content": serialised,
            "entry": own,
            "merged": False,
            "skipped": True,
        }
    return {**_write_result(agent, path, serialised, merged, step="install"), "entry": own}


def install_all(
    workspace: str,
    *,
    dry_run: bool = False,
    force: bool = False,
    agents: list[str] | None = None,
    include_mcp: bool = True,
) -> list[dict]:
    """Install mind-mem config for every detected (or specified) agent.

    When ``agents`` is None, auto-detects which clients are installed
    on the current machine via :func:`detect_installed_agents`.
    Otherwise uses the explicit list.

    When ``include_mcp`` is True (the default) and the agent's
    registry entry has an ``mcp_fmt`` set, *also* registers mind-mem
    as a native MCP server in that client's config. The text-hook
    install still runs so users see the ``# mind-mem`` block in a
    human-readable config.

    Returns the per-agent result list. Each agent with MCP support
    produces two result dicts: one for the hook install, one for
    the MCP registration (``{"phase": "hook" | "mcp"}``).
    """
    names = agents if agents is not None else detect_installed_agents(workspace)
    results: list[dict] = []
    for name in names:
        try:
            r = install_config(name, workspace, dry_run=dry_run, force=force)
            r["phase"] = "hook"
            results.append(r)
        except Exception as exc:  # pragma: no cover — per-agent isolation
            results.append({"agent": name, "phase": "hook", "error": str(exc), "written": False})
        if include_mcp:
            try:
                r = install_mcp_config(name, workspace, dry_run=dry_run, force=force)
                r["phase"] = "mcp"
                results.append(r)
            except Exception as exc:  # pragma: no cover
                results.append({"agent": name, "phase": "mcp", "error": str(exc), "written": False})
    return results


def _reads(name: str, path: str, workspace: str) -> bool:
    """True when the client *name* has the mind-mem server entry and its instructions are in *path*."""
    spec = AGENT_REGISTRY[name]
    if spec.config_fmt != "text-block" or spec.expand_path(workspace) != path:
        return False
    return bool(uninstall_mcp_config(name, workspace, dry_run=True).get("removed"))


def uninstall_all(workspace: str, *, dry_run: bool = False, agents: list[str] | None = None) -> list[dict]:
    """Remove what :func:`install_all` wrote from each named (or detected) client.

    Each result is the one of the MCP entry, with the one of the command
    hooks, the system note or the instruction block under ``hook``. A block
    that was edited after the install stays. So does one in a file that a
    client which is not named here and stays registered reads too. Per-agent errors are
    isolated.
    """
    names = agents if agents is not None else detect_installed_agents(workspace)
    results: list[dict] = []
    others = [name for name in AGENT_REGISTRY if name not in names]  # by its entry (``_reads``): its program need not be on PATH here
    for name in names:
        try:
            result = uninstall_mcp_config(name, workspace, dry_run=dry_run)  # first: its backup is the later one
            path = AGENT_REGISTRY[name].expand_path(workspace)
            readers = [other for other in others if _reads(other, path, workspace)]
            if readers:
                hook = {"agent": name, "path": path, "written": False, "removed": False, "reason": f"{', '.join(readers)} reads it too"}
            else:
                hook = uninstall_config(name, workspace, dry_run=dry_run)
            results.append({**result, "hook": hook})
        except Exception as exc:  # pragma: no cover — per-agent isolation
            results.append({"agent": name, "error": str(exc), "written": False, "removed": False})
    return results


__all__ = [
    "HOOK_EVENT_SCHEMA",
    "HookEvent",
    "validate_event",
    "privacy_filter",
    "observation_to_block",
    "install_config",
    "install_mcp_config",
    "install_all",
    "uninstall_config",
    "uninstall_mcp_config",
    "uninstall_all",
    "MEMORY_PROTOCOL_SNIPPET",
    "NO_MCP_REASON",
    "detect_installed_agents",
    "mcp_server_spec",
    "AGENT_REGISTRY",
    "AgentSpec",
]
