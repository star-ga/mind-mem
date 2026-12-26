# Copyright 2026 STARGA, Inc.
"""The model file that ``mm install-model`` downloads: its revision, size and SHA-256 ship in the package.

A new model needs a new release of this package: :data:`REVISION` and :data:`FILES` change together, from the file that
was built and tested and not from what the hub answers.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass

from .file_share import create_beside

__all__ = ["FILES", "ModelFile", "ModelRefused", "REVISION", "download", "holds", "url_of"]

_REPO = "https://huggingface.co/star-ga/mind-mem-4b"
_CHUNK = 8 * 1024 * 1024

#: The commit of the model repository. A branch name would move.
REVISION = "46e4d4fd47ab09f2e334a40f2a0130cfdb7911c2"


class ModelRefused(ValueError):
    """The bytes are not the model file that this package names."""


@dataclass(frozen=True)
class ModelFile:
    size: int
    sha256: str


#: Each file that can be installed, by its name in the model repository.
FILES = {
    "mind-mem-4b-Q4_K_M.gguf": ModelFile(2708803840, "952398875eeb613819eb6769fda0e368d71e985c3a8ff5f16ac79c512a5fb481"),
}


def url_of(name: str) -> str:
    """The address of the file *name* at the pinned revision."""
    return f"{_REPO}/resolve/{REVISION}/{name}"


def holds(path: str, wanted: ModelFile) -> bool:
    """True when *path* is the file *wanted*, by its size and its SHA-256."""
    if not os.path.isfile(path) or os.path.getsize(path) != wanted.size:
        return False
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() == wanted.sha256


def download(name: str, dest: str) -> int:
    """Write the file *name* of :data:`FILES` to *dest*, whole and checked or not at all. Returns its size.

    Raises:
        ModelRefused: the answer has another size or SHA-256; *dest* stays as it was.
        OSError: the network or the disk failed; *dest* stays as it was.
    """
    wanted, digest, written = FILES[name], hashlib.sha256(), 0
    fd, part = create_beside(dest, new_mode=None)  # the model runner may be another account: as ``open`` makes it
    try:
        with os.fdopen(fd, "wb") as handle, urllib.request.urlopen(url_of(name), timeout=600) as answer:  # nosec B310 — a fixed https host
            while written <= wanted.size and (chunk := answer.read(_CHUNK)):
                handle.write(chunk)
                digest.update(chunk)
                written += len(chunk)
        if written != wanted.size:
            raise ModelRefused(f"{name}: got {written} bytes or more, expected {wanted.size}")
        if digest.hexdigest() != wanted.sha256:
            raise ModelRefused(f"{name}: SHA-256 {digest.hexdigest()}, expected {wanted.sha256}")
        os.replace(part, dest)
    except BaseException:
        if os.path.lexists(part):
            os.unlink(part)
        raise
    return written
