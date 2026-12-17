"""Corpus readers that decrypt through the encrypted store's own read primitive.

``_corpus_parse_fn`` picks one reader for a whole walk from a ciphertext sniff
over a known source list. A walk that discovers its files as it goes (recall's
corpus load reads the root, shared, agent and declared custom files in turn)
has no such list up front. :func:`lazy_corpus_parse_fn` defers the choice to
the first file that carries the encryption marker: until then every file goes
to ``parse_file``; that file builds the decrypting reader once, and every later
file goes through it (it passes plaintext through unchanged).

Copyright STARGA, Inc.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

Reader = Callable[[str], list[dict[str, Any]]]


def decrypting_reader(workspace: str) -> Reader:
    """The encrypted store's per-file reader (sniff, decrypt, parse) for *workspace*.

    Raises:
        ValueError: ``MIND_MEM_ENCRYPTION_PASSPHRASE`` is unset, so a sealed
            corpus cannot be read.
    """
    passphrase = os.environ.get("MIND_MEM_ENCRYPTION_PASSPHRASE", "").strip()
    if not passphrase:
        raise ValueError(
            "block_store.backend='encrypted' with an encrypted corpus on disk requires "
            "the MIND_MEM_ENCRYPTION_PASSPHRASE environment variable to be set"
        )
    from ..block_store_encrypted import EncryptedBlockStore

    # The store's own primitive, not a second copy of the envelope handling.
    return EncryptedBlockStore(workspace, passphrase=passphrase)._parse_maybe_encrypted


def lazy_corpus_parse_fn(workspace: str, backend: str) -> Reader:
    """Return a reader for a corpus walk that meets ciphertext only as it reads.

    Any backend other than ``encrypted`` gets ``parse_file``, as
    ``_corpus_parse_fn`` gives it. For ``encrypted`` the key derivation runs
    only once a sealed file is met, so a not-yet-migrated corpus pays one
    marker read per file and nothing else.

    A sealed file with no passphrase raises :class:`BlockStoreError`, not
    ``ValueError``: a walk skips one unreadable file on ``ValueError``, and a
    missing passphrase is an unreadable workspace, not one bad file.
    """
    from ..block_parser import parse_file

    if backend != "encrypted":
        return parse_file
    from ..block_create import BlockStoreError
    from ..encryption import _MAGIC, has_magic

    built: list[Reader] = []

    def read(path: str) -> list[dict[str, Any]]:
        if built:
            return built[0](path)
        with open(path, "rb") as fh:
            sealed = has_magic(fh.read(len(_MAGIC)))
        if not sealed:
            return parse_file(path)
        try:
            built.append(decrypting_reader(workspace))
        except ValueError as exc:
            raise BlockStoreError(str(exc)) from exc
        return built[0](path)

    return read


__all__ = ["decrypting_reader", "lazy_corpus_parse_fn"]
