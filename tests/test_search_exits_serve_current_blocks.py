# Copyright 2026 STARGA, Inc.
"""Each search exit shows the current text of a block that may be served now, whatever the state of the index.

An index keeps a copy of each block. The rows of an index leg were printed or
returned as they were stored, so an exit showed the text of a block that was
erased, tombstoned, quarantined or edited after the index was built. The
expected output is stated per change, and the first test proves for each exit
that the block was there before the change.
"""

from __future__ import annotations

import json

import pytest
from _search_exits import CHANGES, DER, EXITS, KEPT, NEW, OTHER, PAIRS, SRC, TEXT, VECTOR_BACKENDS, make, named, shown, unbound

from mind_mem import search_exits, sqlite_index
from mind_mem.recall_vector import VectorBackend

IDS = [f"{backend}-{name}" for backend, name in PAIRS]


@pytest.mark.parametrize("rebuilt", [False, True], ids=["old-index", "rebuilt-index"])
@pytest.mark.parametrize("change", sorted(CHANGES))
@pytest.mark.parametrize(("backend", "name"), PAIRS, ids=IDS)
def test_an_exit_shows_only_what_the_corpus_holds_now(tmp_path, monkeypatch, capsys, backend, name, change, rebuilt) -> None:
    root = make(tmp_path, monkeypatch, backend)
    before = shown(EXITS[name](root, capsys))
    assert all(TEXT[block_id] in before[block_id] for block_id in (SRC, DER, KEPT, OTHER)), "the exit must show each block first"

    CHANGES[change](root)
    if rebuilt:  # the text index only: a vector index is built by its own command
        sqlite_index.build_index(root)
    named(None)
    rows = EXITS[name](root, capsys)
    after = shown(rows)

    served = json.dumps(after)
    assert TEXT[SRC] not in served and TEXT[DER] not in served
    assert TEXT[KEPT] in after[KEPT] and TEXT[OTHER] in after[OTHER]
    if change == "edit" and backend in VECTOR_BACKENDS and name == "HybridBackend.search":
        assert NEW in after[SRC] and "RENEWEDER" in after[DER] and named(rows)  # the word leg finds the new text
    elif change == "edit" and backend in VECTOR_BACKENDS:
        # The score of a vector row belongs to the text it was built from: an edited block is out of the vector
        # answer until the next vector build, and the exit says so. Before, it was served with its old score.
        assert set(after) == {KEPT, OTHER} and named(rows)
        VectorBackend(json.loads(open(f"{root}/mind-mem.json", encoding="utf-8").read())["recall"]).index(root)
        back = shown(EXITS[name](root, capsys))
        assert NEW in back[SRC] and "RENEWEDER" in back[DER] and not named(None)
    elif change == "edit":
        assert NEW in after[SRC] and "RENEWEDER" in after[DER]
    else:
        assert set(after) == {KEPT, OTHER}


@pytest.mark.parametrize(("backend", "name"), PAIRS, ids=IDS)
def test_an_unchanged_block_keeps_its_row_its_score_and_its_place(tmp_path, monkeypatch, capsys, backend, name) -> None:
    root = make(tmp_path, monkeypatch, backend)
    now = EXITS[name](root, capsys)
    monkeypatch.setattr(search_exits, "current_rows", lambda rows, *_a, **_k: rows)
    assert len(now) == 4 and now == EXITS[name](root, capsys)


@pytest.mark.parametrize(("backend", "name"), PAIRS, ids=IDS)
def test_control_without_the_check_the_exit_shows_the_old_text(tmp_path, monkeypatch, capsys, backend, name) -> None:
    """With every bind patched out (the leg's and the exit's), the old text comes back: the binds are what hold it back."""
    root = make(tmp_path, monkeypatch, backend)
    CHANGES["edit"](root)
    unbound(monkeypatch)
    assert TEXT[SRC] in json.dumps(EXITS[name](root, capsys))
