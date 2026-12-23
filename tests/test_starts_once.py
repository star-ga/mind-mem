# Copyright 2026 STARGA, Inc.
"""``corpus_files.starts_once``: one search asks one time if the store of a workspace can open, and a refusal is never remembered."""

from __future__ import annotations

import gc
import os
import threading
import weakref
from pathlib import Path

import pytest
from _f6_order import pin_problems

from mind_mem import storage
from mind_mem.block_store import BlockStoreError
from mind_mem.storage import corpus_files as seam


@pytest.fixture
def starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str | None]]:
    seen: list[tuple[str, str | None]] = []

    def start(workspace: str, *, root: str | None = None) -> object:
        seen.append((workspace, root))
        if workspace == "refuses":
            raise BlockStoreError("the store cannot start")
        return object()

    monkeypatch.setattr(storage, "corpus_store", start)
    return seen


def test_outside_a_block_each_reader_starts_the_store(starts) -> None:
    seam.start_reader("a")
    seam.start_reader("a")
    assert starts == [("a", None), ("a", None)]


def test_inside_a_block_each_workspace_and_root_starts_one_time(starts) -> None:
    with seam.starts_once():
        for _ in range(3):
            seam.start_reader("a")
            seam.start_reader("a", root="r")
            seam.start_reader("b")
    assert starts == [("a", None), ("a", "r"), ("b", None)]


def test_the_next_block_asks_again(starts) -> None:
    for _ in range(2):
        with seam.starts_once():
            seam.start_reader("a")
    seam.start_reader("a")
    assert starts == [("a", None)] * 3


def _reader(path: str) -> list:
    return []


def _other(path: str) -> list:
    return []


def test_a_block_inside_another_shares_its_starts_and_leaves_them_open(starts) -> None:
    with seam.starts_once("a", read=_reader):
        with seam.starts_once("b", read=_other):
            assert seam.start_reader("a") is _reader
            assert seam.start_reader("b") is _other
        assert seam.start_reader("b") is _other
    assert starts == []


def test_a_started_workspace_with_no_reader_starts_one_time(starts) -> None:
    with seam.starts_once("a"):
        first = seam.start_reader("a")
        assert seam.start_reader("a") is first
    assert starts == [("a", None)]


def test_a_refusal_is_not_remembered(starts) -> None:
    with seam.starts_once():
        for _ in range(2):
            with pytest.raises(BlockStoreError):
                seam.start_reader("refuses")
    assert starts == [("refuses", None)] * 2


def test_a_block_that_ends_with_an_error_is_closed(starts) -> None:
    with pytest.raises(RuntimeError), seam.starts_once("a", read=_reader):
        raise RuntimeError("the search failed")
    seam.start_reader("a")
    assert starts == [("a", None)]


def test_another_thread_starts_for_itself(starts) -> None:
    with seam.starts_once("a", read=_reader):
        worker = threading.Thread(target=seam.start_reader, args=("a",))
        worker.start()
        worker.join()
    assert starts == [("a", None)]


def test_a_block_keeps_the_store_of_its_reader_until_it_ends(tmp_path, monkeypatch) -> None:
    """The readers in one block share one store (one key), and no store outlives the block."""
    from mind_mem.block_store_encrypted import EncryptedBlockStore

    class Store(EncryptedBlockStore):
        def __init__(self) -> None:  # no key: only the life of the object is counted
            pass

    made: list[weakref.ref[Store]] = []

    def start(_workspace: str, *, root: str | None = None) -> Store:
        store = Store()
        made.append(weakref.ref(store))
        return store

    monkeypatch.setattr(storage, "corpus_store", start)
    with seam.starts_once():
        seam.start_reader("a")
        gc.collect()
        assert [ref() is not None for ref in made] == [True]
    gc.collect()
    assert [ref() for ref in made] == [None]
    seam.start_reader("a")
    gc.collect()
    assert [ref() for ref in made] == [None, None]  # outside a block the reader holds its store only while it is used


def test_a_store_that_stops_opening_refuses_the_next_search(tmp_path, monkeypatch) -> None:
    from mind_mem.block_store_encrypted import EncryptedBlockStore
    from mind_mem.recall import recall

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "a good passphrase")
    (tmp_path / "decisions").mkdir()
    (tmp_path / "decisions" / "DECISIONS.md").write_text(
        "[D-20260101-001]\nDate: 2026-01-01\nStatus: active\nStatement: zebra launch\n", encoding="utf-8"
    )
    assert isinstance(storage.corpus_store(str(tmp_path)), EncryptedBlockStore)
    assert [hit["_id"] for hit in recall(str(tmp_path), "zebra launch")] == ["D-20260101-001"]
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "short")
    with pytest.raises(BlockStoreError):
        recall(str(tmp_path), "zebra launch")


def test_inside_a_block_the_scan_reader_still_starts_its_own_store(starts) -> None:
    """The reader of a sealed file decrypts: each call starts its own store, also after ``start_reader`` started one."""
    with seam.starts_once():
        seam.start_reader("a")
        seam.start_reader("a")
        seam.scan_reader("a")
        seam.scan_reader("a")
    assert starts == [("a", None), ("a", None), ("a", None)]  # one ``start_reader`` start, then one per scan reader


def test_one_recall_on_a_sealed_workspace_starts_a_constant_number_of_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Counted on a recall that finds a block in each sealed file: more sealed files start no more stores."""
    from _sealed_workspace import PASSPHRASE, SEALED_ID, SEALED_TOKEN, make_workspace, seal

    from mind_mem import encryption
    from mind_mem.recall import recall

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    counts = []
    for extra in (0, 3):
        ws = make_workspace(tmp_path / str(extra))
        for n in range(extra):
            block = f"[E-2026060{n + 1}-001]\nStatement: {SEALED_TOKEN} again {n}\nStatus: active\n"
            (ws / "entities" / f"more{n}.md").write_text(block, encoding="utf-8")
            seal(ws, f"entities/more{n}.md")
        seal(ws)
        real, seen = encryption._pbkdf2, []
        monkeypatch.setattr(encryption, "_pbkdf2", lambda *a, **k: seen.append(1) or real(*a, **k))
        hits = recall(str(ws), SEALED_TOKEN, limit=10)
        monkeypatch.setattr(encryption, "_pbkdf2", real)
        assert SEALED_ID in [h.get("_id") for h in hits]  # the call does its work
        counts.append(len(seen))
    assert counts[0] == counts[1] == 3, counts  # the door, the scan reader, the re-admission read


def test_the_order_pin_takes_a_shared_start_only_when_the_run_made_that_start() -> None:
    row, root = "_recall_core.py:recall", os.path.join(os.sep, "ws")
    opened, shared = ["open", os.path.join(root, "decisions", "DECISIONS.md"), row], ["shared", root, row]
    assert pin_problems({"events": [["start", root, "admissibility.py:live_statuses"], shared, opened]}) == []
    for events in (
        [shared, opened],  # no start at all
        [["start", os.path.join(os.sep, "other"), row], shared, opened],  # the start of another root
        [["start", root, "admissibility.py:live_statuses"], opened],  # the row asked for no store
    ):
        assert [p.split(":")[0] for p in pin_problems({"events": events})] == ["order"]
