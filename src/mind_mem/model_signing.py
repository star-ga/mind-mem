"""Two-key manifest signing for model checkpoints: ML-DSA-87 and SLH-DSA-SHAKE-256s.

Companion to :mod:`mind_mem.model_audit`. ``audit_model`` produces a SHA-256
manifest of every file in a checkpoint; this module signs that manifest with
ML-DSA-87 (FIPS 204, from ``cryptography``) and SLH-DSA-SHAKE-256s (FIPS 205,
:mod:`mind_mem.slh_dsa`). A checkpoint is valid only when BOTH signatures
verify under one pair of public keys. Ed25519, the scheme of the version
before, is retired: its files are reported, never a pass.

Files written next to the manifest (formats in :mod:`mind_mem.model_signature_files`)::

    MODEL_MANIFEST.txt    <sha256-hex>  <relative-path>, LF, sorted; ``sha256sum -c`` reads it
    MODEL_SIGNATURE.json  both signatures, the manifest's SHA-256 and the key id
    MODEL_PUBKEY.json     both public keys

Both algorithms sign the same bytes, the manifest as UTF-8, in the pure mode
with the context ``mind-mem/model-manifest/v2``, hedged with ``os.urandom``.
The SLH-DSA code is plain Python and slow (seconds per signature): signing
belongs on a machine that the signer controls.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA87PrivateKey, MLDSA87PublicKey
except ImportError as exc:
    raise ImportError("model signing needs cryptography 49 or later: pip install 'mind-mem[mcp]'") from exc

from mind_mem import slh_dsa
from mind_mem.file_share import replace_file
from mind_mem.model_manifest import ManifestEntryError, compute_manifest_text, odd_root_file, refuse_private_keys
from mind_mem.model_signature_files import (
    ALGORITHMS,
    CONTEXT,
    MANIFEST_FILENAME,
    ML_DSA,
    PUBKEY_FILENAME,
    RESIGN,
    RETIRED_PUBKEY_FILENAME,
    RETIRED_SIGNATURE_FILENAME,
    SEED_BYTES,
    SIGNATURE_FILENAME,
    SLH_DSA,
    FormatError,
    RetiredKeyError,
    canonical,
    key_id,
    parse_public_key,
    parse_signature,
    public_key_document,
    read_bounded,
    signature_document,
)

_log = logging.getLogger("mind_mem.model_signing")

#: The largest manifest read (one line per file); the signature and key files have their own, smaller limit.
MANIFEST_LIMIT = 64 * 1024 * 1024
#: What a key taken from the checkpoint itself proves.
SELF_DESCRIBING = (
    "the public key came from the checkpoint folder itself: this proves the folder is consistent, "
    "not who signed it; pass the signer's MODEL_PUBKEY.json to check that"
)


@dataclass
class SignResult:
    """Outcome of :func:`sign_model`; the paths are ``None`` when nothing was written."""

    manifest_text: str
    manifest_sha256: str
    signatures: dict[str, bytes]
    public_keys: dict[str, bytes]
    key_id: str
    manifest_path: Path | None = None
    signature_path: Path | None = None
    pubkey_path: Path | None = None


@dataclass
class VerifyResult:
    """Outcome of :func:`verify_model`.

    ``passed`` is True only when the files are well formed, the manifest
    matches the files, the key id matches the keys and both signatures
    verify. ``signatures`` names the result of each algorithm: ``valid``,
    ``invalid`` or ``not_checked`` (when an earlier step failed).
    ``error_kind`` is one of ``missing_file``, ``bad_format``, ``unsigned``,
    ``retired_algorithm``, ``unsupported_entry``, ``unreadable_entry``,
    ``manifest_mismatch``, ``bad_signature``.
    """

    passed: bool
    manifest_sha256: str
    error_kind: str | None = None
    error_detail: str | None = None
    signatures: dict[str, str] = field(default_factory=lambda: dict.fromkeys(ALGORITHMS, "not_checked"))
    key_source: str = "checkpoint"
    warning: str | None = None


# --- Keys, sign, verify -----------------------------------------------------------


def generate_seeds() -> dict[str, bytes]:
    """Fresh seeds for both algorithms: the content of a private key file."""
    return {alg: os.urandom(SEED_BYTES[alg]) for alg in ALGORITHMS}


def public_keys_from_seeds(seeds: dict[str, bytes]) -> dict[str, bytes]:
    ml = MLDSA87PrivateKey.from_seed_bytes(seeds[ML_DSA]).public_key().public_bytes_raw()
    return {ML_DSA: ml, SLH_DSA: slh_dsa.keygen_from_seeds(seeds[SLH_DSA])[1]}


def _message(manifest_text: str) -> bytes:
    if "\r" in manifest_text:
        raise ValueError("the manifest must use LF line endings")
    return manifest_text.encode("utf-8")


def sign_manifest(manifest_text: str, seeds: dict[str, bytes]) -> dict[str, bytes]:
    """Both signatures over the manifest, pure mode with the v2 context, hedged."""
    msg = _message(manifest_text)
    ml = MLDSA87PrivateKey.from_seed_bytes(seeds[ML_DSA]).sign(msg, context=CONTEXT)
    sk, _pk = slh_dsa.keygen_from_seeds(seeds[SLH_DSA])
    return {ML_DSA: ml, SLH_DSA: slh_dsa.sign(sk, msg, CONTEXT)}


def _ml_dsa_verify(public_key: bytes, msg: bytes, signature: bytes) -> bool:
    try:
        MLDSA87PublicKey.from_public_bytes(public_key).verify(signature, msg, context=CONTEXT)
    except (InvalidSignature, ValueError):
        return False
    return True


def verify_manifest(manifest_text: str, signatures: dict[str, bytes], public_keys: dict[str, bytes]) -> dict[str, bool]:
    """The result of each signature; both are always checked."""
    msg = manifest_text.encode("utf-8")
    return {
        ML_DSA: _ml_dsa_verify(public_keys[ML_DSA], msg, signatures[ML_DSA]),
        SLH_DSA: slh_dsa.verify(public_keys[SLH_DSA], msg, signatures[SLH_DSA], CONTEXT),
    }


# --- Whole checkpoints --------------------------------------------------------------


def _write(path: Path, text: str) -> None:
    """A new file renamed over *path*: never through a link or a hard link, and never half a file."""
    temp = path.with_name(f".{path.name}.{os.urandom(8).hex()}.tmp")
    try:
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(text.encode("utf-8"))  # bytes, so no platform rewrites the line endings
            replace_file(temp, path)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    except OSError as exc:
        raise ManifestEntryError("unsupported_entry", path.name, f"cannot be written: {exc.strerror}") from None


_LEFTOVER = re.compile(r"\.(?:MODEL_MANIFEST\.txt|MODEL_SIGNATURE\.json|MODEL_PUBKEY\.json)\.[0-9a-f]{16}\.tmp")


def _remove_leftovers(root: Path) -> None:
    """Remove the temporary files of :func:`_write` that a killed signer left, so the new manifest does not list them."""
    if not os.path.isdir(root):
        return
    for name in os.listdir(root):
        if _LEFTOVER.fullmatch(name) and not (root / name).is_symlink() and (root / name).is_file():
            (root / name).unlink()


def sign_model(checkpoint_path: Path | str, seeds: dict[str, bytes], *, write_sidecars: bool = True) -> SignResult:
    """Sign every file under *checkpoint_path*; write the three files unless ``write_sidecars`` is False."""
    root = Path(os.path.realpath(Path(checkpoint_path).expanduser()))
    if write_sidecars:
        _remove_leftovers(root)
    manifest_text, by_path = compute_manifest_text(root)
    refuse_private_keys(root, by_path)
    manifest_sha = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
    signatures = sign_manifest(manifest_text, seeds)
    keys = public_keys_from_seeds(seeds)
    result = SignResult(manifest_text, manifest_sha, signatures, keys, key_id(keys))
    if write_sidecars:
        result.manifest_path, result.signature_path, result.pubkey_path = (
            root / MANIFEST_FILENAME,
            root / SIGNATURE_FILENAME,
            root / PUBKEY_FILENAME,
        )
        _write(result.manifest_path, manifest_text)
        _write(result.signature_path, canonical(signature_document(manifest_sha, keys, signatures)).decode("ascii") + "\n")
        _write(result.pubkey_path, canonical(public_key_document(keys)).decode("ascii") + "\n")
    return result


def _fail(kind: str, detail: str, **extra: object) -> VerifyResult:
    result = VerifyResult(passed=False, manifest_sha256=str(extra.pop("manifest_sha256", "")), error_kind=kind, error_detail=detail)
    for name, value in extra.items():
        setattr(result, name, value)
    return result


def verify_model(checkpoint_path: Path | str, *, public_key: bytes | None = None) -> VerifyResult:
    """Verify a signed checkpoint: the format, the manifest against the files, then both signatures.

    *public_key* is the content of the signer's ``MODEL_PUBKEY.json``; without
    it the folder's own copy is used, which proves consistency only, and the
    result says so in ``warning``.
    """
    root = Path(os.path.realpath(Path(checkpoint_path).expanduser()))
    if not os.path.isdir(root):
        raise NotADirectoryError(f"checkpoint root not a directory: {root}")
    source, warning = ("pinned", None) if public_key is not None else ("checkpoint", SELF_DESCRIBING)
    context: dict[str, Any] = {"key_source": source, "warning": warning}
    try:
        os.stat(os.path.join(root, "."))  # a folder that may not be searched: is_file() raises or says False, by version
        return _verify(root, public_key, context)
    except OSError as exc:
        return _fail("unreadable_entry", f"the checkpoint folder cannot be read: {exc.strerror}", **context)


def _verify(root: Path, public_key: bytes | None, context: dict[str, Any]) -> VerifyResult:
    source = context["key_source"]
    signature_path, manifest_path = root / SIGNATURE_FILENAME, root / MANIFEST_FILENAME
    odd = odd_root_file(root)
    if odd is not None:
        return _fail(odd.kind, str(odd), **context)
    if not signature_path.is_file():
        if (root / RETIRED_SIGNATURE_FILENAME).is_file() or (root / RETIRED_PUBKEY_FILENAME).is_file():
            return _fail("retired_algorithm", f"the folder has only the Ed25519 files. {RESIGN}.", **context)
        return _fail("unsigned", f"{SIGNATURE_FILENAME} not found: the checkpoint is not signed", **context)
    if not manifest_path.is_file():
        return _fail("missing_file", f"{MANIFEST_FILENAME} not found", **context)
    try:
        if public_key is None:
            pubkey_path = root / PUBKEY_FILENAME
            if not pubkey_path.is_file():
                return _fail("missing_file", f"{PUBKEY_FILENAME} not found and no public key passed", **context)
            public_key = read_bounded(pubkey_path, follow=False)
            _log.warning("model_verify_self_describing_key: %s: %s", root, SELF_DESCRIBING)
        keys = parse_public_key(public_key)
        if source == "pinned" and (root / PUBKEY_FILENAME).is_file():
            try:
                same = parse_public_key(read_bounded(root / PUBKEY_FILENAME, follow=False)) == keys
            except FormatError:
                same = False
            if not same:
                context["warning"] = f"the folder's {PUBKEY_FILENAME} holds other keys than the pinned key, which decides"
        manifest_sha_signed, kid, signatures = parse_signature(read_bounded(signature_path, follow=False))
        stored = read_bounded(manifest_path, limit=MANIFEST_LIMIT, follow=False).decode("utf-8")
    except RetiredKeyError as exc:
        return _fail("retired_algorithm", str(exc), **context)
    except (FormatError, UnicodeDecodeError) as exc:
        return _fail("bad_format", str(exc) if isinstance(exc, FormatError) else f"{MANIFEST_FILENAME} is not UTF-8", **context)
    stored_sha = hashlib.sha256(stored.encode("utf-8")).hexdigest()
    try:
        recomputed, _ = compute_manifest_text(root)
    except ManifestEntryError as exc:
        return _fail(exc.kind, str(exc), manifest_sha256=stored_sha, **context)
    if recomputed != stored or stored_sha != manifest_sha_signed:
        detail = (
            "recomputed manifest differs from stored MODEL_MANIFEST.txt" if recomputed != stored else "the signature names another manifest"
        )
        return _fail("manifest_mismatch", detail, manifest_sha256=stored_sha, **context)
    checked = verify_manifest(stored, signatures, keys)
    named = {alg: "valid" if ok else "invalid" for alg, ok in checked.items()}
    if kid != key_id(keys) or not all(checked.values()):
        failed = [alg for alg, ok in checked.items() if not ok] or ["key_id"]
        detail = f"failed: {', '.join(failed)}" + ("" if kid == key_id(keys) else "; the key id names other keys")
        return _fail("bad_signature", detail, manifest_sha256=stored_sha, signatures=named, **context)
    return VerifyResult(passed=True, manifest_sha256=stored_sha, signatures=named, **context)
