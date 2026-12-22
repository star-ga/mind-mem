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
from dataclasses import dataclass, field
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA87PrivateKey, MLDSA87PublicKey

from mind_mem import slh_dsa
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


# --- Manifest -----------------------------------------------------------------

# The files this module writes; a manifest that hashed them would be a fixed point.
# The retired Ed25519 files are NOT here: when a folder is signed again they are ordinary files.
_SKIP_NAMES = frozenset({MANIFEST_FILENAME, SIGNATURE_FILENAME, PUBKEY_FILENAME})


class ManifestEntryError(ValueError):
    """An entry the manifest cannot hold: ``kind`` is ``unsupported_entry`` or ``unreadable_entry``."""

    def __init__(self, kind: str, rel: str, why: str) -> None:
        super().__init__(f"{kind}: {rel!r} {why}")
        self.kind = kind


def _checked_name(rel: str) -> str:
    try:
        rel.encode("utf-8")  # a name that was not UTF-8 holds lone surrogates here
    except UnicodeEncodeError:
        raise ManifestEntryError("unsupported_entry", rel, "is not a UTF-8 name") from None
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in rel):
        raise ManifestEntryError("unsupported_entry", rel, "has a control character in its name")
    return rel


def _hash_file(path: str, rel: str) -> str:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            while chunk := handle.read(1 << 20):
                digest.update(chunk)
    except OSError as exc:
        raise ManifestEntryError("unreadable_entry", rel, f"cannot be read: {exc.strerror}") from None
    return digest.hexdigest()


def _walk(root: str, by_path: dict[str, str]) -> None:
    pending = [(root, "")]  # a list, not recursion: a deep tree is no RecursionError
    while pending:
        folder, prefix = pending.pop()
        try:
            with os.scandir(folder) as it:
                entries = list(it)
        except OSError as exc:
            raise ManifestEntryError("unreadable_entry", prefix.rstrip("/") or ".", f"cannot be listed: {exc.strerror}") from None
        for entry in entries:
            # Skip the three files only at the ROOT (a basename match anywhere would let an
            # unsigned file pass as e.g. subdir/MODEL_MANIFEST.txt), and only when each is a regular file.
            if not prefix and entry.name in _SKIP_NAMES:
                if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    raise ManifestEntryError("unsupported_entry", entry.name, "must be a regular file, not a folder or a link")
                continue
            rel = _checked_name(prefix + entry.name)
            if entry.is_symlink():
                # A link to a regular file stays (model caches use them); its content is hashed.
                if not os.path.isfile(entry.path):
                    raise ManifestEntryError("unsupported_entry", rel, "is a link to something other than a regular file")
                by_path[rel] = _hash_file(entry.path, rel)
            elif entry.is_dir(follow_symlinks=False):
                pending.append((entry.path, rel + "/"))
            elif entry.is_file(follow_symlinks=False):
                by_path[rel] = _hash_file(entry.path, rel)
            else:
                raise ManifestEntryError("unsupported_entry", rel, "is not a regular file or a folder")


def _odd_root_file(root: Path) -> ManifestEntryError | None:
    """The first of the three files that is there but is not a regular file (a folder, a link, a pipe)."""
    for name in sorted(_SKIP_NAMES):
        path = root / name
        if os.path.lexists(path) and (path.is_symlink() or not path.is_file()):
            return ManifestEntryError("unsupported_entry", name, "must be a regular file, not a folder or a link")
    return None


def compute_manifest_text(root: Path) -> tuple[str, dict[str, str]]:
    """A deterministic, ``sha256sum -c`` compatible manifest of every file under *root*, sorted by path.

    Every entry is a regular file, a link to one, or a folder, and every name
    is UTF-8 with no control character; anything else raises
    :class:`ManifestEntryError`.
    """
    if not root.is_dir():
        raise NotADirectoryError(f"checkpoint root not a directory: {root}")
    by_path: dict[str, str] = {}
    _walk(str(root), by_path)
    return "".join(f"{digest}  {path}\n" for path, digest in sorted(by_path.items())), by_path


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
    """Bytes, so no platform rewrites the line endings; never through a link at one of the three names."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0), 0o644)
    except OSError as exc:
        raise ManifestEntryError("unsupported_entry", path.name, f"cannot be written: {exc.strerror}") from None
    with os.fdopen(fd, "wb") as handle:
        handle.write(text.encode("utf-8"))


def sign_model(checkpoint_path: Path | str, seeds: dict[str, bytes], *, write_sidecars: bool = True) -> SignResult:
    """Sign every file under *checkpoint_path*; write the three files unless ``write_sidecars`` is False."""
    root = Path(checkpoint_path).expanduser().resolve()
    manifest_text, _ = compute_manifest_text(root)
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
    root = Path(checkpoint_path).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"checkpoint root not a directory: {root}")
    source, warning = ("pinned", None) if public_key is not None else ("checkpoint", SELF_DESCRIBING)
    context = {"key_source": source, "warning": warning}
    signature_path, manifest_path = root / SIGNATURE_FILENAME, root / MANIFEST_FILENAME
    odd = _odd_root_file(root)
    if odd is not None:
        return _fail(odd.kind, str(odd), **context)
    if not signature_path.is_file():
        if (root / RETIRED_SIGNATURE_FILENAME).is_file() or (root / RETIRED_PUBKEY_FILENAME).is_file():
            return _fail("retired_algorithm", f"{root.name} has only the Ed25519 files. {RESIGN}.", **context)
        return _fail("unsigned", f"{SIGNATURE_FILENAME} not found in {root}: the checkpoint is not signed", **context)
    if not manifest_path.is_file():
        return _fail("missing_file", f"{MANIFEST_FILENAME} not found in {root}", **context)
    try:
        if public_key is None:
            pubkey_path = root / PUBKEY_FILENAME
            if not pubkey_path.is_file():
                return _fail("missing_file", f"{PUBKEY_FILENAME} not found and no public key passed", **context)
            public_key = read_bounded(pubkey_path)
            _log.warning("model_verify_self_describing_key: %s: %s", root, SELF_DESCRIBING)
        keys = parse_public_key(public_key)
        if source == "pinned" and (root / PUBKEY_FILENAME).is_file():
            try:
                same = parse_public_key(read_bounded(root / PUBKEY_FILENAME)) == keys
            except FormatError:
                same = False
            if not same:
                warning = context["warning"] = f"the folder's {PUBKEY_FILENAME} holds other keys than the pinned key, which decides"
        manifest_sha_signed, kid, signatures = parse_signature(read_bounded(signature_path))
        stored = read_bounded(manifest_path, limit=MANIFEST_LIMIT).decode("utf-8")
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
    return VerifyResult(passed=True, manifest_sha256=stored_sha, signatures=named, key_source=source, warning=warning)
