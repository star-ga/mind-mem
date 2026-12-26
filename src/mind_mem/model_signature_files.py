# Copyright 2026 STARGA, Inc.
"""The files of a signed model checkpoint, read strictly: signature, public key, private key.

Three JSON files sit beside ``MODEL_MANIFEST.txt``::

    MODEL_SIGNATURE.json  {"schema": "mind-mem/model-signature/v2", "profile": PROFILE, "manifest_sha256": hex,
                           "key_id": hex, "signatures": {"ML-DSA-87": b64, "SLH-DSA-SHAKE-256s": b64}}
    MODEL_PUBKEY.json     {"schema": "mind-mem/model-public-key/v2", "profile": PROFILE,
                           "keys": {<the same two names>: b64}}

and the signer keeps a private key file (mode 0600, created exclusively)::

    {"schema": "mind-mem/model-private-key/v2", "seeds": {"ML-DSA-87": b64 of 32 bytes,
                                                         "SLH-DSA-SHAKE-256s": b64 of 96 bytes}}

Every reader here is strict: exactly these keys, exactly these two
algorithms, exact lengths, a size limit checked before the read, no
duplicate key, UTF-8 only. Anything else raises :class:`FormatError`, which
the verifier reports as ``bad_format``, never as a pass. ``key_id`` is the
SHA-256 of the canonical JSON of the public key file. The Ed25519 files of
the version before (``MODEL_MANIFEST.txt.sig``, ``MODEL_PUBKEY.pub``) are
retired: they are named so a reader can report them, and never accepted.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

MANIFEST_FILENAME = "MODEL_MANIFEST.txt"
SIGNATURE_FILENAME = "MODEL_SIGNATURE.json"
PUBKEY_FILENAME = "MODEL_PUBKEY.json"
RETIRED_SIGNATURE_FILENAME = "MODEL_MANIFEST.txt.sig"
RETIRED_PUBKEY_FILENAME = "MODEL_PUBKEY.pub"

SIGNATURE_SCHEMA = "mind-mem/model-signature/v2"
PUBKEY_SCHEMA = "mind-mem/model-public-key/v2"
PRIVATE_SCHEMA = "mind-mem/model-private-key/v2"
CONTEXT = b"mind-mem/model-manifest/v2"
#: The signature profile, by the name that ``mindc verify`` prints for the same pair: both must verify.
PROFILE = "pqc-hybrid-ml-dsa-87-slh-dsa-256s"

ML_DSA, SLH_DSA = "ML-DSA-87", "SLH-DSA-SHAKE-256s"
ALGORITHMS = (ML_DSA, SLH_DSA)
PUBLIC_KEY_BYTES = {ML_DSA: 2592, SLH_DSA: 64}
SIGNATURE_BYTES = {ML_DSA: 4627, SLH_DSA: 29792}
SEED_BYTES = {ML_DSA: 32, SLH_DSA: 96}
#: The largest file each reader accepts, checked before the read.
SIZE_LIMIT = 64 * 1024
#: An Ed25519 key of the version before: 32 raw bytes.
RETIRED_KEY_BYTES = 32

RESIGN = (
    "Ed25519 is retired: sign the checkpoint again with ML-DSA-87 and SLH-DSA-SHAKE-256s, "
    "`mm sign-model <path> --generate-key <prefix>` for a new key or `--key-file <prefix>.key.json`; "
    "the old files stay and the new manifest lists them"
)


class FormatError(ValueError):
    """A signature, public key or private key file that is not exactly the v2 form."""


class RetiredKeyError(FormatError):
    """A 32-byte Ed25519 key of the version before."""


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise FormatError("duplicate key: a field is there twice")
        out[key] = value
    return out


def read_bounded(path: Path, limit: int = SIZE_LIMIT) -> bytes:
    """The bytes of *path*, refused when it is larger than *limit* (checked before and during the read)."""
    try:
        size = path.stat().st_size
        if size > limit:
            raise FormatError(f"{path.name} is {size} bytes, over the limit of {limit}")
        with path.open("rb") as handle:
            data = handle.read(limit + 1)
    except OSError as exc:
        raise FormatError(f"{path.name} cannot be read: {exc.strerror}") from None
    if len(data) > limit:
        raise FormatError(f"{path.name} grew over the limit of {limit} while it was read")
    return data


def parse_json(data: bytes, name: str) -> dict[str, Any]:
    """A JSON object from UTF-8 *data*, refusing a duplicate key."""
    if len(data) == RETIRED_KEY_BYTES and not data.lstrip().startswith(b"{"):
        raise RetiredKeyError(f"{name} is a 32-byte Ed25519 key. {RESIGN}.")
    try:
        found = json.loads(data.decode("utf-8"), object_pairs_hook=_no_duplicates)
    except FormatError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise FormatError(f"{name} is not UTF-8 JSON: {type(exc).__name__}") from None
    if not isinstance(found, dict):
        raise FormatError(f"{name} is not a JSON object")
    return found


def _exact_keys(obj: dict[str, Any], keys: set[str], name: str) -> None:
    if set(obj) != keys:
        raise FormatError(f"{name} must hold exactly the fields {sorted(keys)}")


def _b64(value: Any, length: int, what: str) -> bytes:
    if not isinstance(value, str):
        raise FormatError(f"{what} is not a base64 string")
    try:
        raw = base64.b64decode(value.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error):
        raise FormatError(f"{what} is not strict base64") from None
    if len(raw) != length or base64.b64encode(raw).decode("ascii") != value:
        raise FormatError(f"{what} must be {length} bytes in canonical base64, not {len(raw)}")
    return raw


def _per_algorithm(obj: Any, lengths: dict[str, int], what: str) -> dict[str, bytes]:
    if not isinstance(obj, dict):
        raise FormatError(f"{what} is not an object")
    _exact_keys(obj, set(ALGORITHMS), what)
    return {alg: _b64(obj[alg], lengths[alg], f"{what}[{alg}]") for alg in ALGORITHMS}


def _hex64(value: Any, what: str) -> str:
    if not (isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)):
        raise FormatError(f"{what} must be 64 lower-case hex digits")
    return value


def canonical(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def public_key_document(keys: dict[str, bytes]) -> dict[str, Any]:
    encoded = {alg: base64.b64encode(keys[alg]).decode("ascii") for alg in ALGORITHMS}
    return {"schema": PUBKEY_SCHEMA, "profile": PROFILE, "keys": encoded}


def key_id(keys: dict[str, bytes]) -> str:
    """SHA-256 of the canonical JSON of the public key file."""
    return hashlib.sha256(canonical(public_key_document(keys))).hexdigest()


def _check_profile(obj: dict[str, Any], name: str) -> None:
    if obj["profile"] != PROFILE:
        raise FormatError(f"{name} does not name the signature profile {PROFILE!r}")


def parse_public_key(data: bytes, name: str = PUBKEY_FILENAME) -> dict[str, bytes]:
    obj = parse_json(data, name)
    _exact_keys(obj, {"schema", "profile", "keys"}, name)
    if obj["schema"] != PUBKEY_SCHEMA:
        raise FormatError(f"{name} does not have the schema {PUBKEY_SCHEMA!r}")
    _check_profile(obj, name)
    return _per_algorithm(obj["keys"], PUBLIC_KEY_BYTES, f"{name} keys")


def signature_document(manifest_sha256: str, keys: dict[str, bytes], signatures: dict[str, bytes]) -> dict[str, Any]:
    return {
        "schema": SIGNATURE_SCHEMA,
        "profile": PROFILE,
        "manifest_sha256": manifest_sha256,
        "key_id": key_id(keys),
        "signatures": {alg: base64.b64encode(signatures[alg]).decode("ascii") for alg in ALGORITHMS},
    }


def parse_signature(data: bytes, name: str = SIGNATURE_FILENAME) -> tuple[str, str, dict[str, bytes]]:
    """(manifest_sha256, key_id, signatures) from a signature file."""
    obj = parse_json(data, name)
    _exact_keys(obj, {"schema", "profile", "manifest_sha256", "key_id", "signatures"}, name)
    if obj["schema"] != SIGNATURE_SCHEMA:
        raise FormatError(f"{name} does not have the schema {SIGNATURE_SCHEMA!r}")
    _check_profile(obj, name)
    manifest_sha = _hex64(obj["manifest_sha256"], f"{name} manifest_sha256")
    kid = _hex64(obj["key_id"], f"{name} key_id")
    return manifest_sha, kid, _per_algorithm(obj["signatures"], SIGNATURE_BYTES, f"{name} signatures")


def private_key_document(seeds: dict[str, bytes]) -> dict[str, Any]:
    return {"schema": PRIVATE_SCHEMA, "seeds": {alg: base64.b64encode(seeds[alg]).decode("ascii") for alg in ALGORITHMS}}


def write_private_key(path: Path, seeds: dict[str, bytes]) -> None:
    """Create *path* with mode 0600 and O_EXCL; an existing file is never replaced."""
    data = (json.dumps(private_key_document(seeds), sort_keys=True, indent=1) + "\n").encode("ascii")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view) :]
    except BaseException:
        os.close(fd)
        path.unlink(missing_ok=True)  # never a half-written key
        raise
    os.close(fd)


def read_private_key(path: Path) -> dict[str, bytes]:
    """The seeds of a private key file; refused when others can read it (POSIX). No content in any error."""
    try:
        info = path.lstat()
    except OSError as exc:
        raise FormatError(f"{path.name} cannot be read: {exc.strerror}") from None
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise FormatError(f"{path.name} is not a regular file")
    if info.st_size == RETIRED_KEY_BYTES:
        parse_json(read_bounded(path), path.name)  # an Ed25519 key is named as retired, whatever its mode
    if os.name == "posix" and info.st_mode & 0o077:
        raise FormatError(f"{path.name} can be read by others (mode {stat.S_IMODE(info.st_mode):04o}); it must be 0600")
    obj = parse_json(read_bounded(path), path.name)
    _exact_keys(obj, {"schema", "seeds"}, path.name)
    if obj["schema"] != PRIVATE_SCHEMA:
        raise FormatError(f"{path.name} is not a v2 private key file")
    return _per_algorithm(obj["seeds"], SEED_BYTES, f"{path.name} seeds")
