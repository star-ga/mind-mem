"""Model audit / signing MCP tools — wraps ``mind_mem.model_audit``,
``mind_mem.model_signing``, and ``mind_mem.model_provenance``.

Three tools, each mirroring the equivalent ``mm`` CLI subcommand:

* ``audit_model_tool`` — static security scan of a local checkpoint.
* ``sign_model_tool``  — ML-DSA-87 and SLH-DSA-SHAKE-256s manifest signing.
* ``verify_model_tool`` — verify a previously-signed checkpoint.

Path-escape guards: every ``path`` argument is rejected if it contains
NULs (filesystem-mismatch attempt) or is an empty string. Concrete
filesystem checks (existence, directory-ness) are delegated to the
underlying functions which already raise structured errors.
"""

from __future__ import annotations

import dataclasses
import json
import os
from typing import Any

from mind_mem.path_redact import redact_host_paths, supplied_pairs

from ..infra.constants import MCP_SCHEMA_VERSION
from ..infra.observability import mcp_tool_observe
from ..infra.replies import failed
from ._helpers import get_logger, metrics

_log = get_logger("mcp_server")


def _reject_bad_path(path: str, field: str = "path") -> str | None:
    """Return a JSON error envelope if ``path`` is empty or contains NULs."""
    if not isinstance(path, str) or not path.strip():
        return json.dumps(
            {"_schema_version": MCP_SCHEMA_VERSION, "error": f"{field} must be a non-empty string"},
            indent=2,
        )
    if "\x00" in path:
        return json.dumps(
            {"_schema_version": MCP_SCHEMA_VERSION, "error": f"{field} contains NUL byte"},
            indent=2,
        )
    return None


def _bound_principal() -> tuple[bool, str | None]:
    """``(refuse, principal)``: refuse when the caller cannot be established."""
    from mind_mem.read_authz import CallerUnresolved, caller_principal, is_bound

    try:
        principal = caller_principal()
    except CallerUnresolved:
        return True, None
    return False, principal if is_bound(principal) else None


def _configured_model_dirs(ws: str) -> tuple[str, ...]:
    """Absolute, resolved ``model_dirs`` from the workspace config (operator-designated)."""
    from mind_mem.storage import _load_workspace_config

    try:
        raw = _load_workspace_config(ws, quiet=True).get("model_dirs")
    except Exception:  # config unreadable: no extra directories
        return ()
    if not isinstance(raw, list):
        return ()
    return tuple(os.path.realpath(os.path.expanduser(d)) for d in raw if isinstance(d, str) and d.strip())


def _model_path_allowed(path: str, *, want_file: bool = False) -> bool:
    """May the current caller look at *path* at all?

    An unbound caller (stdio operator) keeps today's behaviour. A bound caller
    may only touch a configured ``model_dirs`` directory or a path inside the
    workspace its namespace ACL lets it read; see
    :func:`mind_mem.read_authz.path_readable`. An unresolvable caller is refused.
    """
    refuse, principal = _bound_principal()
    if refuse:
        return False
    if principal is None:
        return True
    from mind_mem.mcp.infra.workspace import _workspace
    from mind_mem.read_authz import path_readable

    ws = _workspace()
    return path_readable(ws, path, principal, want_file=want_file, extra_roots=_configured_model_dirs(ws))


def _signing_refusal(path: str, named: str, field: str) -> str | None:
    """The refusal of a signing call over a network whose checkpoint or key is in no folder of the operator, else ``None``.

    Signing reads a private key and writes beside the named paths. So a caller over a network names only paths of the
    workspace that its ACL lets it read, or below a folder of ``model_dirs``. The text is the same for a path that is
    there and one that is not. The local client of a stdio server names any path of its user, as before.
    """
    from ..infra.path_allowlist import inside, over_a_network
    from ..infra.workspace import _workspace

    if not over_a_network():
        return None
    ws = _workspace()
    where = {"path": path, field: named if field == "key_file" else os.path.dirname(os.path.abspath(os.path.expanduser(named)))}
    for name, value in where.items():
        opened = inside(os.path.expanduser(value), [os.path.realpath(ws), *_configured_model_dirs(ws)])
        if not opened or not _model_path_allowed(value, want_file=name == "key_file"):
            return f"{name}: not in the workspace and in no folder of model_dirs in mind-mem.json, so a caller over HTTP cannot name it"
    return None


def _display_path(path: str) -> str:
    """The path exactly as the caller supplied it: never normalised, expanded or resolved."""
    return path


def _echo(text: str, *supplied: str) -> str:
    """Library-produced *text* with every resolved form of a supplied path put back as the caller spelled it."""
    return redact_host_paths(text, supplied=supplied_pairs(*supplied))


def _echo_obj(obj: Any, *supplied: str) -> Any:
    """:func:`_echo` over every string leaf of a JSON-shaped value."""
    if isinstance(obj, str):
        return _echo(obj, *supplied)
    if isinstance(obj, dict):
        return {k: _echo_obj(v, *supplied) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_echo_obj(v, *supplied) for v in obj]
    return obj


@mcp_tool_observe
def audit_model_tool(
    path: str,
    allow_publisher: list[str] | None = None,
    include_manifest: bool = False,
) -> str:
    """Static security scan of a local model checkpoint.

    Runs the full seven-check audit (remote-code hooks, no .py files,
    weight format, pickle opcodes, tokenizer injection, safetensors
    header, provenance) and returns a JSON envelope identical to the
    one ``mm audit-model --json`` emits, plus an ``ok`` flag.

    Args:
        path: Filesystem path to a local model directory (HF checkpoint
            layout). Remote / HF-hub IDs are not accepted — agents must
            download first.
        allow_publisher: Optional list of HF org slugs to extend the
            default provenance allowlist. Use for internal fine-tune
            orgs that aren't in the canonical publisher list.
        include_manifest: When True, the response includes the
            per-file SHA-256 manifest. Off by default because manifests
            on multi-GB checkpoints are large.

    Returns:
        JSON object with ``ok`` (bool — passed all checks),
        ``checks`` (list of ``{name, passed, detail, evidence}``),
        ``file_count``, ``total_bytes``, ``model_path``, and (when
        requested) ``manifest`` (mapping ``relpath -> sha256``).
    """
    err = _reject_bad_path(path)
    if err:
        return err

    extra = tuple(allow_publisher) if allow_publisher else None

    # A bound caller reaches only paths its ACL grants; every other path --
    # unreadable, outside the workspace, absent -- gets the "not found" body.
    # File names, hashes, counts and sizes of an unreadable namespace are
    # content, and "missing vs present" is an existence oracle.
    _refused, _principal = _bound_principal()
    masked = _refused or _principal is not None
    if masked and not _model_path_allowed(path):
        return json.dumps(
            {"_schema_version": MCP_SCHEMA_VERSION, "ok": False, "error": f"model path not found: {_display_path(path)}"},
            indent=2,
        )

    try:
        from mind_mem.model_audit import audit_model

        report = audit_model(path, allow_extra_publishers=extra)
    except (FileNotFoundError, NotADirectoryError) as exc:
        shown = _display_path(path)
        msg = f"model path not found: {shown}" if isinstance(exc, FileNotFoundError) else f"model path is not a directory: {shown}"
        return json.dumps(
            {"_schema_version": MCP_SCHEMA_VERSION, "ok": False, "error": msg},
            indent=2,
        )

    out = _echo_obj(report.to_dict(), path)
    out["model_path"] = _display_path(path)
    if not include_manifest:
        out.pop("manifest", None)
    out["_schema_version"] = MCP_SCHEMA_VERSION
    out["ok"] = report.passed

    metrics.inc("mcp_audit_model")
    _log.info(
        "mcp_audit_model",
        path=path,
        passed=report.passed,
        file_count=report.file_count,
    )
    return json.dumps(out, indent=2, default=str)


@mcp_tool_observe
def sign_model_tool(
    path: str,
    key_file: str = "",
    generate_key_prefix: str = "",
    write_sidecars: bool = True,
) -> str:
    """Sign every file in a local model checkpoint with ML-DSA-87 and SLH-DSA-SHAKE-256s.

    Exactly one of ``key_file`` or ``generate_key_prefix`` must be provided:
    an unrecorded ephemeral key could never be verified against again. The
    SLH-DSA signature is plain Python and takes seconds.

    Args:
        path: Filesystem path to a local model directory.
        key_file: Path to a v2 private key file (``<prefix>.key.json``, mode
            0600). A 32-byte Ed25519 key is refused: Ed25519 is retired.
        generate_key_prefix: Generate a new key pair, write ``<prefix>.key.json``
            (created 0600, never over an existing file) and ``<prefix>.pub.json``,
            and sign with it. A file system that will not keep the key
            owner-only gets no key. Mutually exclusive with ``key_file``.
        write_sidecars: When True (default) write ``MODEL_MANIFEST.txt``,
            ``MODEL_SIGNATURE.json`` and ``MODEL_PUBKEY.json`` at the root.

    Returns:
        JSON object with ``ok``, ``manifest_sha256``, ``key_id``,
        ``algorithms``, ``files_signed`` and the three file paths (``null``
        when ``write_sidecars`` is False), or ``ok`` false and ``error``.
    """
    err = _reject_bad_path(path)
    if err:
        return err
    if bool(key_file) == bool(generate_key_prefix):
        return _model_json({"ok": False, "error": "exactly one of key_file or generate_key_prefix must be provided"})

    from mind_mem.model_signing import sign_model
    from mind_mem.model_signing_doors import KeyFileError, load_private_key, sign_report, sign_with_new_key

    named, field = (generate_key_prefix, "generate_key_prefix") if generate_key_prefix else (key_file, "key_file")
    err = _reject_bad_path(named, field)
    if err:
        return err
    if (refused := _signing_refusal(path, named, field)) is not None:
        return _model_json({"ok": False, "error": refused})
    try:
        if generate_key_prefix:
            result = sign_with_new_key(path, generate_key_prefix, write_sidecars=write_sidecars)[0]
        else:
            result = sign_model(path, load_private_key(key_file, path), write_sidecars=write_sidecars)
    except KeyFileError as exc:
        if exc.kind == "missing_file":  # the caller's own spelling, never a resolved form
            return _model_json({"ok": False, "error_kind": exc.kind, "error": f"key_file not found: {key_file}"})
        return _model_json({"ok": False, "error_kind": exc.kind, "error": f"{_echo(str(exc), named)} ({named})"})
    except (NotADirectoryError, ValueError) as exc:  # the checkpoint: no folder, or an entry that it cannot hold
        return _model_json({"ok": False, "error": _echo(str(exc), path)})
    except OSError as exc:
        return _model_json({"ok": False, "error": failed("sign_model_key_failed", "could not read or write the private key", exc)})

    metrics.inc("mcp_sign_model")
    _log.info("mcp_sign_model", path=path, files_signed=result.manifest_text.count("\n"), manifest_sha256=result.manifest_sha256)
    report = sign_report(result)
    for name in ("manifest_path", "signature_path", "pubkey_path"):
        report[name] = _echo(report[name], path) if report[name] else None
    return _model_json({"ok": True, **report})


def _model_json(fields: dict[str, Any]) -> str:
    return json.dumps({"_schema_version": MCP_SCHEMA_VERSION, **fields}, indent=2)


@mcp_tool_observe
def verify_model_tool(path: str, pubkey_path: str = "") -> str:
    """Verify a signed checkpoint: the files, the manifest, then both signatures.

    Args:
        path: Filesystem path to a local model directory signed with
            ``sign_model_tool`` (or ``mm sign-model``).
        pubkey_path: Optional path to the signer's public key file
            (``<prefix>.pub.json`` or a ``MODEL_PUBKEY.json``). When omitted,
            the checkpoint's own ``MODEL_PUBKEY.json`` is used: that proves
            the folder is consistent, not who signed it, and ``warning`` says so.

    Returns:
        JSON object with ``ok`` (True only when both signatures are valid),
        ``manifest_sha256``, ``error_kind`` (``missing_file`` / ``bad_format``
        / ``unsigned`` / ``retired_algorithm`` / ``unsupported_entry`` /
        ``unreadable_entry`` / ``manifest_mismatch`` /
        ``bad_signature`` / ``null``), ``error_detail``, ``signatures`` (the
        result of each algorithm), ``key_source`` and ``warning``.
    """
    err = _reject_bad_path(path)
    if err:
        return err

    _refused, _principal = _bound_principal()
    masked = _refused or _principal is not None
    from mind_mem.model_signing import MANIFEST_FILENAME, VerifyResult, verify_model
    from mind_mem.model_signing_doors import KeyFileError, load_public_key, verify_report

    pk: bytes | None = None
    if pubkey_path:
        # A bound caller's key file is subject to the same ACL as its
        # checkpoint; an unreadable one answers exactly like an absent one.
        if masked and not _model_path_allowed(pubkey_path, want_file=True):
            return _model_json({"ok": False, "error": f"pubkey_path not found: {pubkey_path}"})
        try:
            pk = load_public_key(pubkey_path)
        except KeyFileError as exc:
            if exc.kind == "missing_file":  # the caller's own spelling, never a resolved form
                return _model_json({"ok": False, "error_kind": exc.kind, "error": f"pubkey_path not found: {pubkey_path}"})
            return _model_json({"ok": False, "error_kind": exc.kind, "error": f"{_echo(str(exc), pubkey_path)} ({pubkey_path})"})

    if masked and not _model_path_allowed(path):
        # Same result an absent checkpoint produces, with the caller's own path.
        result = VerifyResult(
            passed=False,
            manifest_sha256="",
            error_kind="missing_file",
            error_detail=f"{MANIFEST_FILENAME} not found in {_display_path(path)}",
        )
    else:
        try:
            result = verify_model(path, public_key=pk)
        except NotADirectoryError:
            return _model_json({"ok": False, "error": f"checkpoint root not a directory: {_display_path(path)}"})
        if result.error_detail:
            result = dataclasses.replace(result, error_detail=_echo(result.error_detail, path, pubkey_path))

    metrics.inc("mcp_verify_model")
    _log.info("mcp_verify_model", path=path, passed=result.passed, error_kind=result.error_kind)
    report = verify_report(result)
    return _model_json({"ok": report.pop("passed"), **report})


def register(mcp) -> None:
    """Wire the three model tools onto *mcp*."""
    mcp.tool(audit_model_tool)
    mcp.tool(sign_model_tool)
    mcp.tool(verify_model_tool)
