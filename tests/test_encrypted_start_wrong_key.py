# Copyright 2026 STARGA, Inc.
"""A file sealed under another key is a refusal at each decrypt reader and each walk of the seam, never a list without it.

The store starts with the good passphrase, and one file of the set is sealed
under another key. Each D row of the reader table and each walk of the seam
(``iter_active_blocks`` over ``_iter_markdown_active_blocks``, ``corpus_blocks``,
``iter_blocks``) raises the refusal with the cause ``decrypt_failed``. A handler
that turns it into an empty or a shorter result is the defect this file shows.
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil

import pytest
from _f6_lists import READER_ROWS
from _f6_sites import NAMESPACE_FILE, build
from _f6_sweep import copy
from test_encrypted_start_refuses_doors import TARGET
from test_encrypted_start_rows_direct import DIRECT, PREPARE

from mind_mem.encryption import EncryptionManager
from mind_mem.key_check import CHECK_NAME
from mind_mem.storage.refusal import StoreRefused

OTHER_KEY = "another-passphrase-long-enough"
#: Two passphrases that share their first 64 characters: the key comes from the whole passphrase, so they give two keys.
LONG = "f6-a-long-passphrase-" + "x" * 48 + "-first-tail"
LONG_TWIN = LONG[:64] + "-second-tail"
DECISIONS = os.path.join("decisions", "DECISIONS.md")
PEOPLE = os.path.join("entities", "people.md")
#: The file each D row reads (default: DECISIONS.md), sealed under another key.
_SEALED_FILE = {
    "namespace_retrieval.py:always_injected_hits": NAMESPACE_FILE,
    "content_lifecycle.py:_identity_blocks": PEOPLE,
    "compaction.py:compact_signals": os.path.join("intelligence", "SIGNALS.md"),
}
#: A call of a D row that reaches its decrypt read (default: the direct call of the rows test).
_CALL = {
    "derivation_corpora.py:_files": lambda ws: [
        list(__import__("mind_mem.derivation_corpora", fromlist=["x"])._files(c))
        for c in __import__("mind_mem.derivation_corpora", fromlist=["x"]).corpora(ws)
    ],
    "content_lifecycle.py:_identity_blocks": lambda ws: __import__("mind_mem.content_lifecycle", fromlist=["x"])._identity_blocks(
        [{"_source_file": "entities/people.md"}], ws
    ),
}
#: D rows whose decrypt read this test does not reach, with the reason (reported, never a pass).
NOT_REACHED = {
    "namespace_retrieval.py:admitted_namespace_blocks": "reads only the sources a namespace ACL grant names; the template has no grant",
    "_recall_core.py:recall": "its decrypt read is a custom namespace that a config declares; the template declares none",
}
D_ROWS = sorted(r for r, cls in READER_ROWS.items() if "D" in cls)


def _seal_under_another_key(ws: str, rel: str, tmp_path) -> None:
    other = str(tmp_path / "other-key")
    os.makedirs(other, exist_ok=True)
    tmp = os.path.join(other, "F.md")
    shutil.copy(os.path.join(ws, rel), tmp)
    EncryptionManager(other, OTHER_KEY).encrypt_file(tmp)
    shutil.copy(tmp, os.path.join(ws, rel))


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    return build(str(tmp_path_factory.mktemp("f6-wrong-key")), "backend")


def _workspace(template, tmp_path, monkeypatch, rel: str) -> str:
    ws = copy(template, "unsealed", tmp_path, monkeypatch, None)  # the good passphrase: the store starts
    _seal_under_another_key(ws, rel, tmp_path)
    return ws


def _walks():
    from mind_mem.storage import iter_active_blocks, iter_blocks
    from mind_mem.storage.corpus_files import corpus_blocks

    return {
        "iter_active_blocks": iter_active_blocks,
        "iter_blocks": iter_blocks,
        "corpus_blocks": lambda ws: corpus_blocks(ws, skip=lambda exc: None),
    }


@pytest.mark.parametrize("walk", ["iter_active_blocks", "iter_blocks", "corpus_blocks"])
@pytest.mark.parametrize("rel", [DECISIONS, PEOPLE])
def test_each_walk_of_the_seam_refuses_a_file_sealed_under_another_key(template, tmp_path, monkeypatch, walk, rel) -> None:
    ws = _workspace(template, tmp_path, monkeypatch, rel)
    with pytest.raises(StoreRefused) as raised:
        _walks()[walk](ws)
    assert raised.value.cause == "decrypt_failed"


@pytest.mark.parametrize("row", [r for r in D_ROWS if r not in NOT_REACHED])
def test_each_decrypt_row_refuses_a_file_sealed_under_another_key(template, tmp_path, monkeypatch, row) -> None:
    ws = _workspace(template, tmp_path, monkeypatch, _SEALED_FILE.get(row, DECISIONS))
    PREPARE.get(row, lambda _ws: None)(ws)
    call = _CALL.get(row) or DIRECT.get(row) or (lambda w: __import__("test_encrypted_start_rows_direct")._ws_only(row)(w))
    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(StoreRefused) as raised:
        call(ws)
    assert raised.value.cause == "decrypt_failed", f"{row}: {raised.value!r}"


def test_control_the_good_key_gives_the_blocks(template, tmp_path, monkeypatch) -> None:
    from mind_mem.storage import iter_active_blocks

    ws = copy(template, "unsealed", tmp_path, monkeypatch, None)
    assert {b["_id"] for b in iter_active_blocks(ws)} >= {"PER-ALICE"}


def test_the_key_comes_from_the_whole_passphrase_never_a_prefix(template, tmp_path, monkeypatch) -> None:
    """A file sealed with a long passphrase does not open with a passphrase that differs only after character 64."""
    from mind_mem.storage import iter_blocks

    assert len(LONG) > 64 and LONG[:64] == LONG_TWIN[:64] and LONG != LONG_TWIN
    ws = copy(template, "unsealed", tmp_path, monkeypatch, None)
    os.remove(os.path.join(ws, ".mind-mem-keys", CHECK_NAME))  # as keys made before the check value: the salt is compared
    EncryptionManager(ws, LONG).encrypt_file(os.path.join(ws, DECISIONS))  # the store's own salt: only the passphrase tail differs
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", f"  {LONG_TWIN}  ")
    with pytest.raises(StoreRefused) as raised:
        list(iter_blocks(ws))
    assert raised.value.cause == "decrypt_failed"
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", f"  {LONG}  ")  # control: the whole passphrase (stripped) opens the file
    assert TARGET in {b["_id"] for b in iter_blocks(ws)}
