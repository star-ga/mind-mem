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
        return sealed_refusing_reader(backend)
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


def sealed_refusing_reader(backend: str) -> Reader:
    """``parse_file`` for a backend that cannot decrypt, refusing a sealed file instead of reading it as empty.

    The file is read once, as bytes: a plain file gives the blocks ``parse_file``
    gives (the same UTF-8 decode with replacement and the same newline
    translation), so a workspace with no sealed file reads the same bytes and
    opens no additional file. A sealed file raises :class:`BlockStoreError`, which
    a walk does not skip, so the reply is the refusal and never the plain-file
    hits alone.
    """
    from ..block_create import BlockStoreError
    from ..block_parser import _parse_content
    from ..encryption import has_magic

    def read(path: str) -> list[dict[str, Any]]:
        with open(path, "rb") as fh:
            raw = fh.read()
        if has_magic(raw):
            raise BlockStoreError(
                f"{os.path.basename(path)} is a sealed corpus file and block_store.backend is {backend!r}: "
                "set block_store.backend to 'encrypted' and MIND_MEM_ENCRYPTION_PASSPHRASE to read it"
            )
        text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        return _parse_content(text, path)

    return read


def read_store_corpus(workspace: str, skipped_event: str) -> list[dict[str, Any]]:
    """Every block of the store's corpus files, read with the scan leg's reader.

    For the in-memory corpus of the graph, knowledge-graph and entity-prefetch
    legs: a sealed file is decrypted as the scan leg decrypts it, so those legs
    see its blocks. Nothing is written. A file that cannot be read is skipped
    and logged under *skipped_event*, as before; the lexical leg is the one
    that refuses an unreadable sealed corpus.
    """
    from .._recall_core import _get_config
    from ..block_store import MarkdownBlockStore
    from ..observability import get_logger
    from . import _backend_name

    read = lazy_corpus_parse_fn(workspace, _backend_name(workspace, _get_config(workspace)))
    blocks: list[dict[str, Any]] = []
    for path in MarkdownBlockStore(workspace).list_blocks():
        try:
            blocks.extend(read(path))
        except Exception as exc:  # pragma: no cover
            get_logger("corpus_reader").debug(skipped_event, error=str(exc))
    return blocks


__all__ = ["decrypting_reader", "lazy_corpus_parse_fn", "read_store_corpus", "sealed_refusing_reader"]
