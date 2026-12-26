# Copyright 2026 STARGA, Inc.
"""What ``mm sign-model``, ``mm verify-model`` and the model tools share: key files in, reports out.

One place reads a private or public key file, writes a new key pair and
turns a sign or verify result into the fields that a door prints. The
content of a private key file is never in a message, a log or a report.
"""

from __future__ import annotations

import contextlib
import json
import os
import stat
from pathlib import Path
from typing import Any

from mind_mem.model_signature_files import (
    ALGORITHMS,
    FormatError,
    RetiredKeyError,
    parse_public_key,
    public_key_document,
    read_bounded,
    read_private_key,
    write_private_key,
)
from mind_mem.model_signing import SignResult, VerifyResult, generate_seeds, public_keys_from_seeds


class KeyFileError(ValueError):
    """A key file that a door refuses; ``kind`` is ``retired_algorithm``, ``bad_format`` or ``missing_file``."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def _expand(path: str) -> Path:
    return Path(os.path.expanduser(path))


def load_private_key(path: str) -> dict[str, bytes]:
    """The seeds of a v2 private key file. A 32-byte Ed25519 key is refused with the words to sign again."""
    p = _expand(path)
    if not p.is_file():
        raise KeyFileError("missing_file", f"private key file not found: {p}")
    try:
        return read_private_key(p)
    except RetiredKeyError as exc:
        raise KeyFileError("retired_algorithm", str(exc)) from None
    except FormatError as exc:
        raise KeyFileError("bad_format", str(exc)) from None


def load_public_key(path: str) -> bytes:
    """The bytes of a v2 public key file, checked; a 32-byte Ed25519 key is refused the same way."""
    p = _expand(path)
    if not p.is_file():
        raise KeyFileError("missing_file", f"public key file not found: {p}")
    try:
        data = read_bounded(p)
        parse_public_key(data, p.name)
    except RetiredKeyError as exc:
        raise KeyFileError("retired_algorithm", str(exc)) from None
    except FormatError as exc:
        raise KeyFileError("bad_format", str(exc)) from None
    return data


def generate_key(prefix: str) -> tuple[dict[str, bytes], Path, Path, str]:
    """New seeds, written to ``<prefix>.key.json`` (0600, never over an existing file) and ``<prefix>.pub.json``.

    Returns the seeds, both paths and the mode the private key file got. A
    file system that will not keep it owner-only gets no key: it is removed.
    """
    key_path, pub_path = _expand(prefix + ".key.json"), _expand(prefix + ".pub.json")
    if pub_path.exists():
        raise FileExistsError(f"{pub_path} exists; a key pair is never written over another one")
    seeds = generate_seeds()
    write_private_key(key_path, seeds)
    mode = stat.S_IMODE(key_path.stat().st_mode)
    if os.name == "posix" and mode & 0o077:
        with contextlib.suppress(OSError):
            key_path.unlink()
        raise PermissionError(f"{key_path} landed with mode {mode:04o}; this file system will not keep it owner-only")
    document = json.dumps(public_key_document(public_keys_from_seeds(seeds)), sort_keys=True) + "\n"
    with pub_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(document)
    return seeds, key_path, pub_path, "private, 0600" if mode == 0o600 else f"mode {mode:04o}"


def sign_report(result: SignResult) -> dict[str, Any]:
    return {
        "manifest_sha256": result.manifest_sha256,
        "key_id": result.key_id,
        "algorithms": list(ALGORITHMS),
        "files_signed": len(result.manifest_text.splitlines()),
        "manifest_path": str(result.manifest_path) if result.manifest_path else None,
        "signature_path": str(result.signature_path) if result.signature_path else None,
        "pubkey_path": str(result.pubkey_path) if result.pubkey_path else None,
    }


def verify_report(result: VerifyResult) -> dict[str, Any]:
    """The fields of a verify result; ``warning`` says when the key came from the folder itself."""
    return {
        "passed": result.passed,
        "manifest_sha256": result.manifest_sha256,
        "error_kind": result.error_kind,
        "error_detail": result.error_detail,
        "signatures": dict(result.signatures),
        "key_source": result.key_source,
        "warning": result.warning,
    }


def verify_lines(result: VerifyResult) -> tuple[list[str], list[str]]:
    """(stdout lines, stderr lines) for a person at a command line."""
    named = ", ".join(f"{alg} {state}" for alg, state in result.signatures.items())
    out, err = [], []
    if result.passed:
        out.append(f"OK  manifest sha256: {result.manifest_sha256}  ({named})")
    else:
        err.append(f"FAIL [{result.error_kind}] {result.error_detail}  ({named})")
    if result.warning:
        err.append(f"note: {result.warning}")
    return out, err
