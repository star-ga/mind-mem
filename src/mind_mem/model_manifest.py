# Copyright 2026 STARGA, Inc.
"""The manifest of a model checkpoint: one ``sha256sum -c`` line per file, or a refusal that names the entry.

The signer, the verifier and the model gate share this walk. It needs no
signature library, so the gate works without one.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from mind_mem.model_signature_files import (
    MANIFEST_FILENAME,
    PRIVATE_SCHEMA,
    PUBKEY_FILENAME,
    RETIRED_KEY_BYTES,
    SIGNATURE_FILENAME,
    SIZE_LIMIT,
    open_regular,
)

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
    if any(ord(c) < 0x20 or 0x7F <= ord(c) <= 0x9F for c in rel):
        raise ManifestEntryError("unsupported_entry", rel, "has a control character in its name")
    return rel


def _hash_file(path: str, rel: str) -> str:
    digest = hashlib.sha256()
    try:
        with open_regular(path)[0] as handle:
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


def odd_root_file(root: Path) -> ManifestEntryError | None:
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
    if not os.path.isdir(root):
        raise NotADirectoryError(f"checkpoint root not a directory: {root}")
    by_path: dict[str, str] = {}
    _walk(str(root), by_path)
    return "".join(f"{digest}  {path}\n" for path, digest in sorted(by_path.items())), by_path


def is_inside(path: str | Path, folder: str | Path) -> bool:
    """True when *path*, or what it links to, lies in *folder*, by its name or as the same folder under another name."""
    root = Path(os.path.realpath(folder))
    for place in (Path(os.path.realpath(path)), Path(os.path.realpath(Path(path).parent), Path(path).name)):
        if place.is_relative_to(root):
            return True
        for parent in place.parents:
            try:
                if os.path.samefile(parent, root):  # another case, a bind mount
                    return True
            except OSError:
                continue
    return False


def _is_private_key(rel: str, data: bytes) -> bool:
    old = rel.lower().endswith(".sk") and len(data) == RETIRED_KEY_BYTES  # the raw Ed25519 key of 5.0.6 and older
    return old or (PRIVATE_SCHEMA.encode("ascii") in data and b'"seeds"' in data)


def refuse_private_keys(root: Path, by_path: dict[str, str]) -> None:
    """Refuse to sign a folder that holds a private key file: who gets the checkpoint would get the key."""
    for rel in sorted(by_path):
        path = os.path.join(root, *rel.split("/"))
        try:
            handle, info = open_regular(path)
            with handle:
                held = info.st_size <= SIZE_LIMIT and _is_private_key(rel, handle.read(SIZE_LIMIT))
        except OSError as exc:
            raise ManifestEntryError("unreadable_entry", rel, f"cannot be read: {exc.strerror}") from None
        if held:
            raise ManifestEntryError("private_key_in_checkpoint", rel, "is a private key file; move it out of the folder, then sign")
