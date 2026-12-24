# Copyright 2026 STARGA, Inc.
"""A vector search of an encrypted workspace whose store cannot start refuses: it never answers an empty list.

The row check of a vector leg reads each row's file through the store. When
the store refuses to start (here: a passphrase that is too short), that
refusal is the answer of the search, at ``VectorBackend.search``,
``search_batch``, ``recall()`` and ``HybridBackend.search``, as it is at the
doors that start the store themselves.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from _search_exits import BACKENDS, DECISIONS, QUERY, SRC, _stub, blk

from mind_mem import _recall_core, sqlite_index
from mind_mem.hybrid_recall import HybridBackend
from mind_mem.init_workspace import init
from mind_mem.recall_vector import VectorBackend, search_batch
from mind_mem.storage.corpus_files import is_refusal

GOOD = "a-passphrase-of-the-test"


def _workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str) -> tuple[str, dict[str, Any]]:
    """Plain files under the encrypted store, with a full-text and a vector index."""
    import mind_mem.encryption as encryption

    monkeypatch.setattr(encryption._pbkdf2, "__defaults__", (7,))  # seven key rounds: the test runs in time
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setattr(VectorBackend, "embed", _stub)
    monkeypatch.setattr(VectorBackend, "_embed_for_provider", _stub)
    root = str(tmp_path / "ws")
    init(root, backend="encrypted")
    Path(root, DECISIONS).write_text(blk(SRC), encoding="utf-8")
    config_path = Path(root, "mind-mem.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["recall"] = BACKENDS[form]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    sqlite_index.build_index(root)
    VectorBackend(BACKENDS[form]).index(root)
    return root, BACKENDS[form]


DOORS: dict[str, Any] = {
    "VectorBackend.search": lambda root, cfg: VectorBackend(cfg).search(root, QUERY, 8),
    "search_batch": lambda root, cfg: search_batch(root, QUERY, limit=8, config=cfg),
    "recall()": lambda root, cfg: _recall_core.recall(root, QUERY, limit=8),
    "HybridBackend.search": lambda root, cfg: HybridBackend(cfg).search(QUERY, root, limit=8),
}
CELLS = [(form, door) for form in ("local", "hybrid") for door in DOORS if not (form == "local" and door == "HybridBackend.search")]


@pytest.mark.parametrize(("form", "door"), CELLS, ids=[f"{f}-{d}" for f, d in CELLS])
def test_a_store_that_cannot_start_is_the_answer_of_a_vector_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str, door: str
) -> None:
    root, cfg = _workspace(tmp_path, monkeypatch, form)
    assert SRC in json.dumps(list(DOORS[door](root, cfg)), default=str)  # control: served with the right passphrase
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "abc")
    with pytest.raises(Exception) as info:
        DOORS[door](root, cfg)
    assert is_refusal(info.value), repr(info.value)
