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


def test_a_block_inside_another_shares_its_starts_and_leaves_them_open(starts) -> None:
    with seam.starts_once("a"):
        with seam.starts_once("b"):
            seam.start_reader("a")
            seam.start_reader("b")
        seam.start_reader("b")
    assert starts == []


def test_a_refusal_is_not_remembered(starts) -> None:
    with seam.starts_once():
        for _ in range(2):
            with pytest.raises(BlockStoreError):
                seam.start_reader("refuses")
    assert starts == [("refuses", None)] * 2


def test_a_block_that_ends_with_an_error_is_closed(starts) -> None:
    with pytest.raises(RuntimeError), seam.starts_once("a"):
        raise RuntimeError("the search failed")
    seam.start_reader("a")
    assert starts == [("a", None)]


def test_another_thread_starts_for_itself(starts) -> None:
    with seam.starts_once("a"):
        worker = threading.Thread(target=seam.start_reader, args=("a",))
        worker.start()
        worker.join()
    assert starts == [("a", None)]


def test_a_block_keeps_no_store(tmp_path, monkeypatch) -> None:
    class Store:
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
        assert [ref() for ref in made] == [None]


def test_a_search_shares_the_store_that_opens_sealed_files_and_forgets_it(monkeypatch: pytest.MonkeyPatch) -> None:
    class Store:
        pass

    made: list[weakref.ref[Store]] = []

    def start(_workspace: str = "a", *, root: str | None = None) -> Store:
        store = Store()
        made.append(weakref.ref(store))
        return store

    monkeypatch.setattr(storage, "corpus_store", start)
    with seam.one_search():
        seam.start_reader("a")
        with seam.one_search():
            assert seam.opened_store("a", start) is seam.opened_store("a", start) is made[0]()
        assert seam.opened_store("b", start) is not made[0]()
        assert len(made) == 2
    gc.collect()
    assert [ref() for ref in made] == [None, None], "no store and no key outlives the search"
    assert seam.opened_store("a", start) is not seam.opened_store("a", start), "and outside of one each reader starts its own"


def test_a_search_takes_the_store_that_its_door_started(starts) -> None:
    door = storage.corpus_store("a")
    with seam.one_search("a", door):
        seam.start_reader("a")
        assert seam.opened_store("a", lambda: storage.corpus_store("a")) is door
    assert starts == [("a", None)]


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


def test_one_thread_of_a_search_takes_its_store_and_the_next_search_of_the_thread_does_not(monkeypatch: pytest.MonkeyPatch) -> None:
    def start() -> object:
        return object()

    def opened() -> object:
        with seam.one_search():
            return seam.opened_store("a", start)

    found: list[object] = []
    with seam.one_search():
        mine = seam.opened_store("a", start)
        handed = seam.in_one_thread(opened)
        worker = threading.Thread(target=lambda: found.extend([handed(), opened()]))
        worker.start()
        worker.join()
    assert found[0] is mine and found[1] is not mine
    assert seam.in_one_thread(opened) is opened, "with nothing to hand over it is the work itself"


def test_a_request_lends_the_store_of_its_door_and_forgets_it() -> None:
    door = object()
    with seam.one_request():
        seam.at_door("a", door)
        for _ in range(2):
            with seam.one_search():
                assert seam.opened_store("a", object) is door
        assert seam.opened_store("a", object) is door
    with seam.one_search():
        assert seam.opened_store("a", object) is not door
    seam.at_door("a", door)
    assert seam.opened_store("a", object) is not door, "outside of a request nothing is kept"
