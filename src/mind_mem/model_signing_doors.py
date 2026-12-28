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

from mind_mem.model_manifest import is_inside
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
from mind_mem.model_signing import SignResult, VerifyResult, generate_seeds, public_keys_from_seeds, sign_model


class KeyFileError(ValueError):
    """A key file that a door refuses; ``kind`` is ``retired_algorithm``, ``bad_format``, ``missing_file`` or ``key_in_checkpoint``."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def _expand(path: str) -> Path:
    return Path(os.path.expanduser(path))


def _outside(path: Path, checkpoint: str | Path) -> None:
    """Refuse a key path inside the checkpoint folder: who gets the folder would get the private key."""
    if is_inside(path, _expand(str(checkpoint))):
        raise KeyFileError("key_in_checkpoint", f"{path.name} is inside the checkpoint folder; keep the private key outside of it")


def _there(path: Path, which: str) -> None:
    try:
        found = stat.S_ISREG(path.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        found = False
    except OSError as exc:
        raise KeyFileError("bad_format", f"{path.name} cannot be read: {exc.strerror}") from None
    if not found:
        raise KeyFileError("missing_file", f"{which} key file not found: {path}")


def load_private_key(path: str, checkpoint: str | Path) -> dict[str, bytes]:
    """The seeds of a v2 private key file outside *checkpoint*; a 32-byte Ed25519 key is refused with the words to sign again."""
    p = _expand(path)
    _outside(p, checkpoint)
    _there(p, "private")
    try:
        return read_private_key(p)
    except RetiredKeyError as exc:
        raise KeyFileError("retired_algorithm", str(exc)) from None
    except FormatError as exc:
        raise KeyFileError("bad_format", str(exc)) from None


def load_public_key(path: str) -> bytes:
    """The bytes of a v2 public key file, checked; a 32-byte Ed25519 key is refused the same way."""
    p = _expand(path)
    _there(p, "public")
    try:
        data = read_bounded(p)
        parse_public_key(data, p.name)
    except RetiredKeyError as exc:
        raise KeyFileError("retired_algorithm", str(exc)) from None
    except FormatError as exc:
        raise KeyFileError("bad_format", str(exc)) from None
    return data


def generate_key(prefix: str, checkpoint: str | Path) -> tuple[dict[str, bytes], Path, Path, str]:
    """New seeds, written to ``<prefix>.key.json`` (0600, never over an existing file) and ``<prefix>.pub.json``.

    A prefix inside *checkpoint* is refused before anything is written.
    Returns the seeds, both paths and the mode the private key file got. A
    file system that will not keep it owner-only gets no key: it is removed.
    """
    key_path, pub_path = _expand(prefix + ".key.json"), _expand(prefix + ".pub.json")
    _outside(key_path, checkpoint)
    if pub_path.exists():
        raise FileExistsError(f"{pub_path} exists; a key pair is never written over another one")
    seeds = generate_seeds()
    write_private_key(key_path, seeds)
    mode = stat.S_IMODE(key_path.stat().st_mode)
    if os.name == "posix" and mode & 0o077:
        with contextlib.suppress(OSError):
            key_path.unlink()
        raise PermissionError(f"{key_path} landed with mode {mode:04o}; this file system will not keep it owner-only")
    try:
        document = json.dumps(public_key_document(public_keys_from_seeds(seeds)), sort_keys=True) + "\n"
        with pub_path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(document)
    except BaseException:  # a private key with no public file: the next try would be refused by it
        with contextlib.suppress(OSError):
            key_path.unlink()
        raise
    return seeds, key_path, pub_path, "private, 0600" if mode == 0o600 else f"mode {mode:04o}"


def sign_with_new_key(path: str, prefix: str, *, write_sidecars: bool = True) -> tuple[SignResult, Path, Path, str]:
    """:func:`generate_key`, then sign *path* with it. When the signing is refused, the unused key pair is removed."""
    seeds, key_path, pub_path, perms = generate_key(prefix, path)
    try:
        return sign_model(path, seeds, write_sidecars=write_sidecars), key_path, pub_path, perms
    except BaseException:
        for made in (key_path, pub_path):
            with contextlib.suppress(OSError):
                made.unlink()
        raise


def sign_report(result: SignResult) -> dict[str, Any]:
    return {
        "manifest_sha256": result.manifest_sha256,
        "key_id": result.key_id,
        "algorithms": list(ALGORITHMS),
        "files_signed": result.manifest_text.count("\n"),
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
