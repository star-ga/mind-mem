# Copyright 2026 STARGA, Inc.
"""How the erase reads its corpora: the frozen corpus records, a namespace name with a space, an empty
workspace name on a row store, and the re-read after the tombstone writes.

The re-read takes its copies as any iterable, a one-shot one too, reads every corpus a copy names in name
order, and finds a live copy wherever it sits among the copies of its id.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any

import pytest

from mind_mem.block_store import MarkdownBlockStore
from mind_mem.derivation_closure import ClosureRefused
from mind_mem.derivation_corpora import Copy, Corpus, corpora, corpus_copies, still_live

X = "D-20260101-701"


def _block(block_id: str, status: str) -> str:
    return f"[{block_id}]\nType: Decision\nDate: 2026-01-01\nStatement: s {block_id}\nStatus: {status}\n\n"


def _corpus(tmp_path: Path, namespace: str, text: str | bytes) -> Corpus:
    root = tmp_path / (namespace or "root")
    (root / "decisions").mkdir(parents=True)
    target = root / "decisions" / "DECISIONS.md"
    if isinstance(text, bytes):
        target.write_bytes(text)
    else:
        target.write_text(text, encoding="utf-8")
    return Corpus(namespace, MarkdownBlockStore(str(root)), str(root))


def test_a_corpus_and_a_copy_are_frozen_and_hashable(tmp_path: Path) -> None:
    corpus = Corpus("", MarkdownBlockStore(str(tmp_path)), str(tmp_path))
    copy = Copy(corpus, None, "active")
    assert {corpus: 1}[Corpus("", corpus.store, str(tmp_path))] == 1
    assert len({copy, Copy(corpus, None, "active")}) == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        corpus.namespace = "other"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        copy.status = "tombstoned"  # type: ignore[misc]


def test_a_declared_namespace_with_a_space_is_one_directory(tmp_path: Path) -> None:
    from mind_mem.init_workspace import init

    ws = tmp_path / "ws"
    init(str(ws))
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config.setdefault("recall", {})["namespace_properties"] = {"team notes": {}}
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    (ws / "team notes").mkdir()
    named = {corpus.namespace: corpus for corpus in corpora(str(ws))}
    assert "team notes" in named, sorted(named)
    assert named["team notes"].root == os.path.join(os.path.realpath(ws), "team notes")


class _Rows:
    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        return []


def test_an_empty_workspace_name_on_a_row_store_is_one_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import storage

    monkeypatch.setattr(storage, "_backend_name", lambda *_args, **_kw: "postgres")
    monkeypatch.setattr(storage, "get_block_store", lambda *_args, **_kw: _Rows())
    (tmp_path / "shared").mkdir()
    monkeypatch.chdir(tmp_path)
    (corpus,) = corpora("")
    assert corpus.namespace == "" and isinstance(corpus.store, _Rows)


def test_a_one_shot_copy_list_is_read_whole(tmp_path: Path) -> None:
    root = _corpus(tmp_path, "", _block(X, "active"))
    shared = _corpus(tmp_path, "shared", _block(X, "tombstoned"))
    copies = {X: iter([Copy(root, None, "active"), Copy(shared, None, "tombstoned")])}
    assert still_live(copies) == [X], "a live copy was missed when the copies came as a one-shot iterator"


def test_an_empty_id_key_does_not_hide_the_root_corpus(tmp_path: Path) -> None:
    root = _corpus(tmp_path, "", _block(X, "active"))
    assert still_live({"": [], X: [Copy(root, None, "active")]}) == [X]


def test_the_corpus_of_every_copy_is_read_again(tmp_path: Path) -> None:
    root = _corpus(tmp_path, "", _block(X, "active"))
    shared = _corpus(tmp_path, "shared", _block(X, "tombstoned"))
    assert still_live({X: [Copy(root, None, "tombstoned"), Copy(shared, None, "tombstoned")]}) == [X]


def test_a_live_copy_ahead_of_a_tombstoned_twin_is_found(tmp_path: Path) -> None:
    root = _corpus(tmp_path, "", _block(X, "active"))
    shared = _corpus(tmp_path, "shared", _block(X, "tombstoned"))
    assert still_live({X: [Copy(shared, None, "tombstoned"), Copy(root, None, "tombstoned")]}) == [X]


def test_the_refusal_names_the_first_unreadable_corpus_in_name_order(tmp_path: Path) -> None:
    beta = _corpus(tmp_path, "beta", _block("D-20260101-702", "active"))
    alpha = _corpus(tmp_path, "alpha", _block("D-20260101-703", "active"))
    files = [Path(str(c.root)) / "decisions" / "DECISIONS.md" for c in (beta, alpha)]
    for path in files:
        path.chmod(0)
    try:
        if any(os.access(path, os.R_OK) for path in files):
            pytest.skip("this user or platform can read a mode 000 file")
        with pytest.raises(ClosureRefused) as caught:
            still_live({X: [Copy(beta, None, "active"), Copy(alpha, None, "active")]})
    finally:
        for path in files:
            path.chmod(0o644)
    assert "refusing the erase: alpha cannot be read" in str(caught.value), str(caught.value)


def test_two_equal_copies_in_one_file_are_two_copies(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path, "", _block(X, "active") + _block(X, "active"))
    blocks, copies = corpus_copies([corpus])
    assert [block["_id"] for block in blocks].count(X) == 2
    assert len(copies[X]) == 2, "a second equal copy of an id was dropped, so one write would leave it live"
