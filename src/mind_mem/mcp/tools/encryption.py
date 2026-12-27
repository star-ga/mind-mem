"""At-rest encryption MCP tools — ``encrypt_file`` / ``decrypt_file``.

Extracted from ``mcp_server.py`` per docs/v3.2.0-mcp-decomposition-plan.md
(PR-3 slice, encryption domain). Both tools require
``MIND_MEM_ENCRYPTION_PASSPHRASE`` to be set in the server
environment and are admin-scope — never exposed to user tokens.
The ``_encryption_passphrase`` resolver and the
``_safe_vault_path`` guard move with them because they are only
used by this pair.

Registration: ``register(mcp)`` wires the ``@mcp.tool`` decorator
onto each function after construction. The
``@mcp_tool_observe`` wrapping is applied at definition time so
direct ``mcp_server.encrypt_file(...)`` calls still go through
the rate-limit + ACL + timing gates.
"""

from __future__ import annotations

import base64
import json
import os

from ...audit_context import current_agent
from ...private_files import line_break, make_dirs, owner_only
from ...sealed_set import check_in_set, check_to_open
from ..infra.constants import MCP_SCHEMA_VERSION
from ..infra.observability import mcp_tool_observe
from ..infra.replies import caller_text
from ..infra.workspace import _workspace

#: Actor recorded on a decrypt audit record.
#:
#: A direct alias of the package-root reader. This was a lazy
#: ``from mind_mem.api.rest import current_agent_id`` inside a bare
#: ``except Exception`` — this MCP tool, which is core, reaching into the
#: OPTIONAL REST extra for identity. That swallow is the whole reason this
#: function has a history: the import used to name
#: ``mcp.infra.observability``, which defines no such symbol, so the
#: ImportError was eaten and every decrypt audit record was written
#: unattributed regardless of who called. Only the module named in the
#: import was ever fixed; the swallow that hid the failure stayed, which
#: left the same defect one rename away from shipping again.
#:
#: The identity now lives in :mod:`mind_mem.audit_context` — core, no
#: optional dependency — so there is no import left to fail and no
#: ``except`` arm to hide it. When nobody is identified the value is
#: :data:`~mind_mem.audit_context.UNATTRIBUTED`, unchanged from what this
#: returned before, and it is now logged rather than silent. Attribution
#: still never blocks the audit append.
_current_actor = current_agent


def _append_decrypt_audit(ws: str, path: str, *, mode: str) -> None:
    """Append a forensic record of a decrypt operation to
    ``memory/decrypted_files.jsonl`` (alert N-08, roadmap v4.0.15).

    Pattern mirrors ``block_store._append_deletion_receipt``: append-only
    JSONL with timestamp + path + actor (best-effort, via
    :func:`_current_actor`) + mode (``read`` for ``decrypt_file``, ``in_place`` for
    ``decrypt_file_in_place``). Failure to append is logged but does
    not block the decrypt itself — forensic audit must be opportunistic,
    never a denial-of-service vector for legitimate operators.

    Pair with ``T-007`` operator runbook (see ``docs/security.md``)
    which applies the OS-level append-only attribute (``chattr +a`` on
    Linux, ``chflags uappnd`` on macOS) to this file so a compromised
    process cannot edit the trail in-place.
    """
    import datetime as _dt

    from mind_mem.observability import get_logger as _gl

    log_dir = os.path.join(ws, "memory")
    log_path = os.path.join(log_dir, "decrypted_files.jsonl")
    try:
        make_dirs(log_dir)
        actor = _current_actor()
        record = {
            "ts": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "path": path,
            "actor": actor,
            "mode": mode,
        }
        # O_APPEND keeps the trail atomic with respect to concurrent
        # decrypt calls; ``chattr +a`` on the file then makes the
        # append-only property OS-enforced (T-007).
        with open(log_path, "a", encoding="utf-8", opener=owner_only) as f:
            f.write(line_break(log_path) + json.dumps(record, sort_keys=True) + "\n")
        # Owner-only: this trail records which sensitive files were
        # decrypted and by whom — a recon/repudiation leak if world-readable
        # on a shared host. chmod each append (idempotent, cheap).
        try:
            os.chmod(log_path, 0o600)
        except OSError:  # nosec B110 — best-effort on chmod-less FS
            pass
    except Exception as exc:  # nosec B110 — see rationale below.
        # Audit append must not block the legitimate decrypt — log and
        # continue. The decrypt event still appears in the structured
        # ``files_decrypted`` metric counter + ``file_decrypted`` log
        # emitted by ``encryption.py``; the JSONL trail is forensic
        # depth-in-defence, not the primary signal.
        _gl("mcp.encryption").warning("decrypt_audit_append_failed", path=path, error=str(exc))


def _encryption_passphrase() -> str | None:
    """The at-rest passphrase, through the one read every store reader uses. None = disabled."""
    from mind_mem.block_store_encrypted import _passphrase

    return _passphrase()


def _safe_vault_path(ws: str, candidate: str) -> str:
    """Resolve *candidate* against *ws* and reject path-escapes.

    Audit S-10: reject any candidate whose lexical path or any
    parent component is a symlink — even if ``realpath`` ultimately
    lands inside the workspace. A symlinked component lets a hostile
    caller arrange a TOCTOU window where the link target swings to an
    external file between validation and the open(O_RDWR) inside
    EncryptionManager.encrypt_file. We use ``os.lstat`` per-component
    so symlinks whose target is also inside the workspace are still
    rejected (the link itself remains a TOCTOU primitive).
    """
    if not isinstance(candidate, str) or not candidate:
        raise ValueError("empty or non-string candidate")
    if "\x00" in candidate:
        raise ValueError("NUL byte in candidate")

    ws_abs = os.path.realpath(ws)
    # We do NOT realpath the candidate first — realpath silently
    # follows symlinks, which is exactly the leak we are closing.
    abs_candidate = os.path.abspath(candidate)

    # Walk parent components and reject if any is a symlink. This is
    # robust against the dangling-symlink case (lstat works on broken
    # links) and against the directory-symlink case (a parent dir
    # symlink would otherwise be invisible to realpath comparisons).
    parts: list[str] = []
    head, tail = os.path.split(abs_candidate)
    while tail:
        parts.append(tail)
        head, tail = os.path.split(head)
    parts.append(head)  # final root component ("/" on posix)
    cursor = ""
    for component in reversed(parts):
        cursor = component if not cursor else os.path.join(cursor, component)
        if not os.path.exists(cursor) and not os.path.islink(cursor):
            # Component does not exist — that is the FileNotFoundError
            # case below. Stop walking; do not raise here so the
            # FileNotFoundError path can produce its specific error.
            break
        if os.path.islink(cursor):
            raise ValueError(f"symlink in a component of {candidate!r} (audit S-10 — symlinks defeat TOCTOU guard)")

    # Only now is it safe to resolve. abs_candidate has no symlink
    # components, so realpath collapses only "." / ".." which is fine.
    resolved = os.path.realpath(abs_candidate)
    try:
        common = os.path.commonpath([resolved, ws_abs])
    except ValueError as exc:
        raise ValueError(f"path escapes workspace: {candidate}") from exc
    if common != ws_abs:
        raise ValueError(f"path escapes workspace: {candidate}")
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"no such file: {candidate}")
    return resolved


@mcp_tool_observe
def encrypt_file(file_path: str) -> str:
    """Encrypt one Markdown file of the corpus at rest.

    The files are those that ``encrypt_workspace`` seals: ``.md`` below the corpus folders. Key material, the config, a
    database, a lock, a ledger or any other file is refused by name, and nothing is written.

    Requires ``MIND_MEM_ENCRYPTION_PASSPHRASE`` to be set in the
    server environment. A file that is sealed and opens stays as it is; one
    that only starts as a sealed file is an error, and an empty file answers
    ``encrypted: false``.
    Admin-scope tool — never exposed to user tokens.

    Args:
        file_path: Absolute path to the plaintext file.

    Returns:
        JSON status envelope.
    """
    passphrase = _encryption_passphrase()
    if not passphrase:
        return json.dumps(
            {
                "_schema_version": MCP_SCHEMA_VERSION,
                "error": "MIND_MEM_ENCRYPTION_PASSPHRASE is not set",
            }
        )
    if not isinstance(file_path, str) or not file_path.strip():
        return json.dumps({"error": "file_path must be a non-empty string"})
    ws = _workspace()
    try:
        safe_path = _safe_vault_path(ws, file_path)
        check_in_set(ws, safe_path, "encrypt_file")
    except (FileNotFoundError, ValueError) as exc:  # the text names the caller's own spelling of the path only
        return json.dumps({"error": f"path rejected: {exc}"})
    try:
        from mind_mem.encryption import EncryptionManager

        state = EncryptionManager(ws, passphrase).encrypt_file(safe_path)
    except Exception as exc:
        return json.dumps({"error": f"encrypt failed: {caller_text('encrypt_file_failed', exc)}"})
    return json.dumps(
        {
            "_schema_version": MCP_SCHEMA_VERSION,
            "encrypted": state != "empty",
            "path": safe_path,
            **({"note": "the file is empty: there is nothing to seal, and it stays as it is"} if state == "empty" else {}),
        }
    )


@mcp_tool_observe
def decrypt_file(file_path: str) -> str:
    """Return plaintext bytes (base64-encoded) for an encrypted file.

    Opens each file of the workspace that is sealed, wherever it stands. A file that is not sealed comes back as it is when
    it is one that ``encrypt_file`` takes, and is refused by name when it is not.
    Does not modify the on-disk ciphertext. Admin-scope tool.

    Args:
        file_path: Absolute path to the encrypted file.

    Returns:
        JSON with ``plaintext_b64`` field on success.
    """
    passphrase = _encryption_passphrase()
    if not passphrase:
        return json.dumps(
            {
                "_schema_version": MCP_SCHEMA_VERSION,
                "error": "MIND_MEM_ENCRYPTION_PASSPHRASE is not set",
            }
        )
    if not isinstance(file_path, str) or not file_path.strip():
        return json.dumps({"error": "file_path must be a non-empty string"})
    ws = _workspace()
    try:
        safe_path = _safe_vault_path(ws, file_path)
        check_to_open(ws, safe_path, "decrypt_file")
    except (FileNotFoundError, ValueError) as exc:  # the text names the caller's own spelling of the path only
        return json.dumps({"error": f"path rejected: {exc}"})
    try:
        from mind_mem.encryption import EncryptionManager

        plaintext = EncryptionManager(ws, passphrase).decrypt_file(safe_path)
    except Exception as exc:
        return json.dumps({"error": f"decrypt failed: {caller_text('decrypt_file_failed', exc)}"})
    # Append forensic audit record (N-08, roadmap v4.0.15). Mode is
    # ``read`` because ``decrypt_file`` returns plaintext without
    # mutating the on-disk ciphertext.
    _append_decrypt_audit(ws, safe_path, mode="read")
    return json.dumps(
        {
            "_schema_version": MCP_SCHEMA_VERSION,
            "path": safe_path,
            "plaintext_b64": base64.b64encode(plaintext).decode("ascii"),
        }
    )


def register(mcp) -> None:
    """Wire the encryption tools onto *mcp*."""
    mcp.tool(encrypt_file)
    mcp.tool(decrypt_file)
