# Copyright 2026 STARGA, Inc.
"""Each corpus an erase reads: its namespace, its real root, its store and whether an erase may write it.

The workspace is reached through a link, so a root that is not resolved to its real path fails, and a
ciphertext namespace is checked under the encrypted backend and under a backend that does not read ciphertext.
"""

# ruff: noqa: F811  (the imported "ws" and "corpus" fixtures are arguments of each test)
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from test_erase_namespaced_corpora import corpus  # noqa: F401
from test_read_surface_acl_tools import ws  # noqa: F401

from mind_mem.block_store import MarkdownBlockStore
from mind_mem.block_store_encrypted import EncryptedBlockStore
from mind_mem.derivation_corpora import corpora

PASS = "d6-corpora-shapes"
SEALED = "agents/bob"


def _link(root: Path, tmp_path: Path) -> str:
    link = tmp_path / "link"
    try:
        link.symlink_to(root, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:  # a platform without symlink rights
        pytest.skip(f"no symlink here: {exc}")
    return str(link)


def _seal(root: Path, monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    from mind_mem.encryption import EncryptionManager

    cfg_path = root / "mind-mem.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["block_store"] = {"backend": backend}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASS)
    EncryptionManager(str(root), PASS).encrypt_file(str(root / SEALED / "decisions" / "DECISIONS.md"))


def _files_under(corpus_store: object, root: str) -> bool:
    files = list(corpus_store.list_blocks())  # type: ignore[attr-defined]
    return bool(files) and all(os.path.realpath(path).startswith(root + os.sep) for path in files)


def test_each_corpus_is_named_by_the_real_path_of_its_root(corpus: Path, tmp_path: Path) -> None:
    real = os.path.realpath(corpus)
    found = corpora(_link(corpus, tmp_path))
    assert found[0].namespace == "" and found[0].root == real and found[0].writable
    assert {c.namespace for c in found[1:]} >= {"shared", SEALED}
    for c in found[1:]:
        assert c.root == os.path.join(real, *c.namespace.split("/")), c
        assert isinstance(c.store, MarkdownBlockStore) and c.writable is True


def test_a_ciphertext_namespace_under_the_encrypted_backend_is_read_through_its_own_root_and_not_writable(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seal(corpus, monkeypatch, "encrypted")
    by_ns = {c.namespace: c for c in corpora(str(corpus))}
    sealed, plain = by_ns[SEALED], by_ns["shared"]
    assert isinstance(sealed.store, EncryptedBlockStore) and sealed.writable is False
    assert sealed.root == os.path.join(os.path.realpath(corpus), *SEALED.split("/"))
    assert _files_under(sealed.store, sealed.root), "the sealed corpus is not read through its own root"
    assert isinstance(plain.store, EncryptedBlockStore) and plain.writable is True
    assert _files_under(plain.store, plain.root), "the plaintext namespace is not read through its own root"


def test_a_backend_that_reads_no_ciphertext_keeps_every_namespace_a_plain_writable_corpus(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seal(corpus, monkeypatch, "markdown")
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")  # the passphrase alone selects encryption too
    by_ns = {c.namespace: c for c in corpora(str(corpus))}
    assert isinstance(by_ns[SEALED].store, MarkdownBlockStore) and by_ns[SEALED].writable is True
