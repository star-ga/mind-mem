"""Workspace resolution + path-safety helpers.

Extracted from ``mcp_server.py`` in the v3.2.0 §1.2 decomposition
(see docs/v3.2.0-mcp-decomposition-plan.md PR-1). These four
functions are the gateway between MCP tool calls and the on-disk
workspace — every tool that reads from or writes to a workspace
path funnels through here.

v3.2.1: workspace resolution respects a per-request ``ContextVar``
override before falling back to the process-wide
``MIND_MEM_WORKSPACE`` environment variable. This lets the REST
layer scope workspace selection to the request task without racing
against other concurrent requests that mutate shared process state.
The env var remains authoritative for the standalone MCP server.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
from collections.abc import Iterator
from typing import Any

from mind_mem.observability import get_logger
from mind_mem.path_redact import config_value

_log = get_logger("mcp_server")

_workspace_override: contextvars.ContextVar[str | None] = contextvars.ContextVar("mind_mem_workspace_override", default=None)


def _workspace() -> str:
    """Resolve workspace path.

    Resolution order:

    1. Per-request ``ContextVar`` override (set by :func:`use_workspace`).
    2. ``MIND_MEM_WORKSPACE`` environment variable.
    3. Current working directory.
    """
    override = _workspace_override.get()
    if override is not None:
        return os.path.abspath(override)
    ws = os.environ.get("MIND_MEM_WORKSPACE", ".")
    return os.path.abspath(ws)


@contextlib.contextmanager
def use_workspace(workspace: str) -> Iterator[str]:
    """Temporarily set the workspace override for the current context.

    ``contextvars.ContextVar`` is task-local under asyncio and
    thread-local when propagated through Starlette's thread pool,
    so concurrent REST requests cannot race on this value.

    Yields the resolved absolute workspace path.
    """
    resolved = os.path.abspath(workspace)
    token = _workspace_override.set(resolved)
    try:
        yield resolved
    finally:
        _workspace_override.reset(token)


def _check_workspace(ws: str) -> str | None:
    """Validate workspace exists and has expected structure.

    Returns ``None`` if valid, or an error JSON string if invalid.

    Backend-aware (audit bug #2): the legacy check hardcoded the Markdown
    corpus layout (a local ``decisions/`` directory) as the definition of
    a valid workspace, so all ws-gated MCP tools fail-closed on a
    Postgres-backed workspace where the blocks of record live in the DB,
    not in local Markdown files.

    Resolution:

    * The workspace root must exist (every backend keeps ``mind-mem.json``
      and the recall cache on disk).
    * **Markdown / encrypted backend** (the default, zero-config SQLite
      path) — keep the exact legacy behaviour: require the local
      ``decisions/`` directory. This leaves the default path byte-for-byte
      unchanged.
    * **Any other backend** (e.g. ``postgres``) — validate by probing the
      configured block store (``ping()`` when available, else
      ``list_blocks()``) instead of requiring ``decisions/`` on disk.

    Never raises: a store probe failure (unreachable DB, missing extra,
    misconfiguration) is converted to an error JSON string so the calling
    tool returns a structured error rather than crashing the server. The
    error names the backend and the failing step only; the exception text
    (which can carry a DSN, host, user or path) goes to the server log,
    because every ws-gated tool returns this string to its caller and the
    REST layer forwards it.
    """
    if not os.path.isdir(ws):
        return json.dumps({"error": "Workspace not found. Run: mind-mem-init <path>"})

    backend = _resolve_backend(ws)
    if backend in _MARKDOWN_BACKENDS:
        decisions_dir = os.path.join(ws, "decisions")
        if not os.path.isdir(decisions_dir):
            return json.dumps({"error": ("Workspace is missing the 'decisions/' directory. Run: mind-mem-init <path>")})
        return None  # the encrypted start is the door of every tool (see _door_refusal), before the tool body

    return _check_store_backend(ws, backend)


#: Tools that answer without the store on a failed start: the key tools, which check their own passphrase.
NO_STORE_TOOLS: frozenset[str] = frozenset({"encrypt_file", "decrypt_file"})


#: The parameter names of a tool argument that names a folder (a repository, a model or a vault): a root of the door.
ROOT_PARAMS: frozenset[str] = frozenset({"repo", "path", "vault_root"})

#: Tools with a folder argument whose body also serves the server's workspace (``vault_sync``: its graph for the links).
SERVER_WORKSPACE_TOOLS: frozenset[str] = frozenset({"vault_sync"})


def root_arguments(signature: Any, args: tuple, kwargs: dict) -> list[str]:
    """The values of the tool's folder arguments (see :data:`ROOT_PARAMS`), bound by the tool's signature."""
    try:
        named = signature.bind_partial(*args, **kwargs).arguments if signature is not None else kwargs
    except TypeError:
        named = kwargs  # the call does not bind: the body raises before any read
    # each name of ROOT_PARAMS, read by name: no other argument of the call (a field of a REST body) reaches a path
    values = (
        named["repo"] if "repo" in named else None,
        named["path"] if "path" in named else None,
        named["vault_root"] if "vault_root" in named else None,
    )
    return [v for v in values if isinstance(v, str) and v.strip()]


def _door_refusal(tool_name: str, roots: list[str] | tuple[str, ...] = ()) -> str | None:
    """The door start of every MCP tool, before its body: the refusal body on a failed start, else None.

    The roots are the workspace that holds each folder argument (*roots*). The server's workspace is a root
    only when the call names no folder, or when the tool's body serves it too (:data:`SERVER_WORKSPACE_TOOLS`).
    """
    if tool_name in NO_STORE_TOOLS:
        return None
    from ...storage.corpus_files import is_workspace, store_root

    named = [p.strip() for p in roots if p.strip()]
    ws = _workspace()
    served = [os.path.realpath(ws)] if (not named or tool_name in SERVER_WORKSPACE_TOOLS) and is_workspace(ws) else []
    served += [r for r in (store_root(p) for p in named) if r is not None and r not in served]
    for root in served:
        if (refused := _check_encrypted_start(root)) is not None:
            return refused  # a malformed section or an unknown backend refuses too
    return None


def _check_encrypted_start(ws: str) -> str | None:
    """Start the store when encryption is selected (the passphrase, or the ``encrypted`` backend).

    A failed start is the tool's answer, before the tool opens a corpus file:
    the refusal body names the cause as a code and the workspace's base name,
    never the passphrase, the path or the error text (the log keeps those). The
    backend comes from the one check of the seam (one config read), so a malformed
    ``block_store`` section or an unknown backend refuses here. With a well-formed
    plain config and no passphrase this reads the config and one variable and returns.
    """
    from ...block_store import BlockStoreError
    from ...storage.corpus_files import encryption_selected, is_refusal, start_backend
    from ...storage.refusal import refusal_body

    try:
        backend = start_backend(ws)
        if backend == "postgres" or not encryption_selected(backend):
            return None
        from ...storage import corpus_store

        corpus_store(ws)
    except BlockStoreError as exc:
        if not is_refusal(exc):
            raise
        return json.dumps(refusal_body(exc))
    return None


# Backends whose blocks of record live on the local Markdown corpus, so a
# valid workspace must have the ``decisions/`` directory on disk. Every
# other backend (e.g. ``postgres``) keeps its blocks in the store and is
# validated by probing the store instead. Kept in sync with
# ``mind_mem.storage._MARKDOWN_BACKENDS``.
_MARKDOWN_BACKENDS: frozenset[str] = frozenset({"markdown", "encrypted"})


def _resolve_backend(ws: str) -> str:
    """Return the configured ``block_store.backend`` for *ws*.

    Routes through ``mind_mem.storage._backend_name`` (the single source
    of truth for backend detection) via a lazy import to keep this module
    import-cheap and free of import cycles. Degrades to ``"markdown"`` on
    any failure so the default path is never disturbed.
    """
    try:
        from ...storage import _backend_name
    except Exception:  # pragma: no cover - defensive: storage import failure
        return "markdown"
    try:
        return _backend_name(ws)
    except Exception:  # pragma: no cover - defensive: config read failure
        return "markdown"


def _check_store_backend(ws: str, backend: str) -> str | None:
    """Validate a non-Markdown workspace by probing its block store.

    Returns ``None`` when the store is reachable and provisioned, else an
    error JSON string. Prefers the store's ``ping()`` health probe (which
    never raises and reports a structured status); falls back to
    ``list_blocks()`` for stores without ``ping()``.
    """
    from ...storage.refusal import refusal_body
    from ...store_unavailable import CAUSE, is_unreachable, refused

    try:
        from ...storage import get_block_store

        store = get_block_store(ws)
    except Exception as exc:  # a store that cannot be reached is the refusal of every door; any other failure keeps its form
        if getattr(exc, "cause", None) == CAUSE or is_unreachable(exc):
            return json.dumps(refusal_body(refused(ws)))
        return _store_failure(backend, "could not be initialised", exc)

    ping = getattr(store, "ping", None)
    if callable(ping):
        try:
            status = ping()
        except Exception as exc:  # defensive: ping is documented never to raise
            return _store_failure(backend, "is unreachable", exc)
        if isinstance(status, dict) and status.get("unreachable"):  # a store that cannot be read now: the refusal of every door
            return json.dumps(refusal_body(refused(ws)))
        if isinstance(status, dict) and not status.get("ok", False):
            return _store_failure(backend, "is not ready", status.get("error") or "store reported not ok")
        return None

    # No ping(): fall back to a lightweight list_blocks() probe.
    try:
        store.list_blocks()
    except Exception as exc:
        return _store_failure(backend, "is unreachable", exc)
    return None


def _store_failure(backend: str, problem: str, detail: object) -> str:
    """Log *detail* server-side and return the caller-safe error JSON."""
    _log.warning(
        "workspace_store_check_failed",
        backend=backend,
        problem=problem,
        detail=type(detail).__name__ if isinstance(detail, BaseException) else "status not ok",
    )  # never an error's text, nor a status text of the store: both can name its host
    return json.dumps(
        {
            "error": (
                f"Workspace block store ({config_value(backend)!r}) {problem}; see the server log. Check block_store in mind-mem.json."
            ),
        }
    )


def _validate_path(ws: str, rel_path: str) -> str:
    """Validate that rel_path resolves inside workspace. Returns resolved path.

    Raises ValueError if the path escapes the workspace boundary OR
    if any component of the resulting path is a symlink (audit S-10
    — symlinks open a TOCTOU window between validation and open()).

    The walk uses ``lstat``/``islink`` per-component, so even
    workspace-internal symlinks are rejected: the link itself can be
    re-pointed between checks. Callers that need to follow a symlink
    must resolve it explicitly out-of-band.
    """
    if not isinstance(rel_path, str) or "\x00" in rel_path:
        raise ValueError("Invalid path: empty or contains NUL byte")
    ws_real = os.path.realpath(ws)
    joined = os.path.join(ws_real, rel_path)
    abs_joined = os.path.abspath(joined)

    # Walk parent components within the workspace and reject any
    # symlink. We start the walk from ws_real so a symlink that points
    # at the workspace itself is allowed (the workspace root realpath
    # is the authority), but every component *below* it is checked.
    rel_inside = os.path.relpath(abs_joined, ws_real)
    if rel_inside == "." or rel_inside == "":
        # Asking for the workspace itself — no further symlink check.
        return ws_real

    cursor = ws_real
    for component in rel_inside.split(os.sep):
        if component in ("", "."):
            continue
        cursor = os.path.join(cursor, component)
        if os.path.islink(cursor):
            raise ValueError(f"Invalid path: symlink in component {component!r} (audit S-10 — symlinks defeat TOCTOU guard)")
        if not os.path.exists(cursor):
            # Allow non-existent tail (callers may want to create it).
            # We've already verified every existing component is not a
            # symlink, so a non-existent component cannot be subverted.
            break

    path = os.path.realpath(abs_joined)
    if path != ws_real and not path.startswith(ws_real + os.sep):
        raise ValueError("Invalid path: escapes workspace")
    return path


def _read_file(rel_path: str) -> str:
    """Read a file from workspace, return contents or error message."""
    ws = _workspace()
    try:
        path = _validate_path(ws, rel_path)
    except ValueError:
        return "Error: path escapes workspace"
    if not os.path.isfile(path):
        return f"File not found: {rel_path}"
    with open(path, "r", encoding="utf-8") as f:
        return f.read()
