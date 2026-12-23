# Copyright 2026 STARGA, Inc.
"""Each namespace corpus of a workspace named as ``""`` (the working directory) has the kind its backend and bytes give.

A namespace is not writable by an erase only when encryption is selected and one of its files holds
ciphertext. A plaintext namespace under encryption is read through the encrypted store and is writable. A
namespace that holds ciphertext bytes with no encryption selected is a plain writable corpus, for the
working directory as for its full path. A declared custom namespace named like a backend is a
corpus as any other.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mind_mem.block_store import MarkdownBlockStore
from mind_mem.block_store_encrypted import EncryptedBlockStore
from mind_mem.derivation_corpora import corpora
from mind_mem.encryption import _MAGIC
from mind_mem.init_workspace import init

BLOCK = "[D-20260101-931]\nType: Decision\nDate: 2026-01-01\nStatement: s\nStatus: active\n\n"


def _workspace(tmp_path: Path, shared_bytes: bytes) -> Path:
    ws = tmp_path / "ws"
    init(str(ws))
    shared = ws / "shared" / "decisions"
    shared.mkdir(parents=True, exist_ok=True)
    (shared / "DECISIONS.md").write_bytes(shared_bytes)
    return ws


def _shared(ws: str) -> tuple[type, bool]:
    corpus = next(c for c in corpora(ws) if c.namespace == "shared")
    return type(corpus.store), corpus.writable


def test_a_plaintext_namespace_of_the_encrypted_backend_is_writable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path, BLOCK.encode("utf-8"))
    cfg = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    cfg["block_store"] = {"backend": "encrypted"}
    (ws / "mind-mem.json").write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "kinds-of-the-working-directory")
    assert _shared(str(ws)) == (EncryptedBlockStore, True)  # positive control: the full path
    monkeypatch.chdir(ws)
    assert _shared("") == (EncryptedBlockStore, True)


def test_ciphertext_bytes_in_a_namespace_of_the_markdown_backend_stay_a_plain_writable_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    ws = _workspace(tmp_path, _MAGIC + b"\x00not a key of this workspace")
    assert _shared(str(ws)) == (MarkdownBlockStore, True)  # positive control: the full path
    monkeypatch.chdir(ws)
    assert _shared("") == (MarkdownBlockStore, True)


@pytest.mark.parametrize("name", ["markdown", "encrypted"])
def test_a_declared_custom_namespace_named_like_a_backend_is_a_corpus(tmp_path: Path, name: str) -> None:
    ws = _workspace(tmp_path, BLOCK.encode("utf-8"))
    cfg = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    cfg.setdefault("recall", {})["namespace_properties"] = {name: {"reachability": "searchable", "floor": "none"}}
    (ws / "mind-mem.json").write_text(json.dumps(cfg), encoding="utf-8")
    (ws / name / "decisions").mkdir(parents=True)
    assert [c.namespace for c in corpora(str(ws))] == ["", "shared", name]
