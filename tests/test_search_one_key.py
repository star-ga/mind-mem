# Copyright 2026 STARGA, Inc.
"""One key derivation per search, bound to the bytes of ``salt`` and ``salt.check``.

A search (a key scope) derives the key of a workspace once, for its door start,
its legs, its exit and its worker threads. A rotation or an erase of the key
folder during the search makes it derive once more, never use the old key for
the new salt; a second change refuses. Nothing is kept across searches, and two
searches with two passphrases each derive their own key.
"""

from __future__ import annotations

import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from mind_mem import encryption, search_key
from mind_mem.encryption import EncryptionManager
from mind_mem.query_config_scope import config_scope
from mind_mem.request_context import bind_current
from mind_mem.storage.refusal import StoreRefused

GOOD = "the passphrase of this search store"
NEW = "the passphrase after the rotation run"
WRONG = "a passphrase that is not the store's"


@pytest.fixture
def derived(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each key derivation, by passphrase."""
    calls: list[str] = []
    real = encryption._pbkdf2
    lock = threading.Lock()

    def counted(passphrase: str, salt: bytes, *a: object, **kw: object) -> bytes:
        with lock:
            calls.append(passphrase)
        return real(passphrase, salt, *a, **kw)

    monkeypatch.setattr(encryption, "_pbkdf2", counted)
    return calls


def _sealed(tmp_path: Path) -> tuple[Path, Path]:
    ws = tmp_path / "ws"
    (ws / "decisions").mkdir(parents=True)
    path = ws / "decisions" / "DECISIONS.md"
    path.write_bytes(EncryptionManager(str(ws), GOOD).encrypt(b"[D-20261223-001]\nStatement: plan nine\n"))
    return ws, path


def test_a_search_derives_the_key_once_for_its_door_its_legs_and_its_exit(tmp_path: Path, derived: list[str]) -> None:
    ws, path = _sealed(tmp_path)
    derived.clear()
    with config_scope():
        for _read in range(4):  # the door start, two legs, the exit
            assert b"plan nine" in EncryptionManager(str(ws), GOOD).decrypt(path.read_bytes())
    assert derived == [GOOD]


def test_nothing_is_kept_from_one_search_to_the_next(tmp_path: Path, derived: list[str]) -> None:
    ws, path = _sealed(tmp_path)
    derived.clear()
    for _search in range(2):
        with config_scope():
            EncryptionManager(str(ws), GOOD).decrypt(path.read_bytes())
    assert derived == [GOOD, GOOD]
    EncryptionManager(str(ws), GOOD)  # outside a search: a derivation for each start, as before
    assert len(derived) == 3


def test_a_worker_thread_of_the_search_uses_the_search_key(tmp_path: Path, derived: list[str]) -> None:
    ws, path = _sealed(tmp_path)
    derived.clear()

    def leg(_n: int) -> bytes:
        return EncryptionManager(str(ws), GOOD).decrypt(path.read_bytes())

    with config_scope():
        with ThreadPoolExecutor(max_workers=3) as pool:
            assert all(b"plan nine" in got for got in pool.map(bind_current(leg), range(3)))
    assert derived == [GOOD]


def test_a_rotation_between_the_leg_and_the_exit_derives_once_more_and_never_opens_with_the_old_key(
    tmp_path: Path, derived: list[str]
) -> None:
    ws, path = _sealed(tmp_path)
    derived.clear()
    with config_scope():
        EncryptionManager(str(ws), GOOD).decrypt(path.read_bytes())  # the leg
        rotation = threading.Thread(target=lambda: EncryptionManager(str(ws), GOOD).rotate_key(NEW, [str(path)]))
        rotation.start()  # another caller, outside this search
        rotation.join()
        derived.clear()
        with pytest.raises(ValueError):  # the exit: the old passphrase on the new salt does not open the rotated file
            EncryptionManager(str(ws), GOOD).decrypt(path.read_bytes())
    assert derived == [GOOD]  # derived once more for the new salt, never served from the old key


def test_an_erase_of_the_key_folder_between_the_leg_and_the_exit_derives_again(tmp_path: Path, derived: list[str]) -> None:
    ws, path = _sealed(tmp_path)
    derived.clear()
    with config_scope():
        old = EncryptionManager(str(ws), GOOD)
        old.decrypt(path.read_bytes())
        shutil.rmtree(ws / ".mind-mem-keys")  # erased while the search runs
        new = EncryptionManager(str(ws), GOOD)
        assert new._key != old._key  # a new salt: the old key is not used for it
        with pytest.raises(ValueError):
            new.decrypt(path.read_bytes())
    assert derived == [GOOD, GOOD]


def test_a_second_change_in_one_search_refuses(tmp_path: Path, derived: list[str]) -> None:
    ws, _path = _sealed(tmp_path)
    with config_scope():
        EncryptionManager(str(ws), GOOD)
        shutil.rmtree(ws / ".mind-mem-keys")
        EncryptionManager(str(ws), GOOD)  # the first change: derived once more
        shutil.rmtree(ws / ".mind-mem-keys")
        with pytest.raises(StoreRefused, match="changed twice during one search") as info:
            EncryptionManager(str(ws), GOOD)
    assert info.value.cause == "start_failed"


def test_two_searches_at_once_with_two_passphrases_each_derive_their_own_key(tmp_path: Path, derived: list[str]) -> None:
    ws, path = _sealed(tmp_path)
    derived.clear()
    results: dict[str, object] = {}
    ready = threading.Barrier(2)

    def search(passphrase: str) -> None:
        with config_scope():
            ready.wait()
            try:
                results[passphrase] = EncryptionManager(str(ws), passphrase).decrypt(path.read_bytes())
            except ValueError as exc:  # the wrong passphrase refuses at its first read
                results[passphrase] = type(exc).__name__
            EncryptionManager(str(ws), passphrase)  # a second read of the same search: no new derivation

    threads = [threading.Thread(target=search, args=(p,)) for p in (GOOD, WRONG)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert b"plan nine" in results[GOOD]  # type: ignore[operator]
    assert isinstance(results[WRONG], str), results[WRONG]
    assert sorted(derived) == sorted([GOOD, WRONG])


def test_the_scope_is_the_search_key_scope() -> None:
    with config_scope():
        assert search_key.current() is not None
    assert search_key.current() is None


def test_a_key_is_kept_for_its_passphrase_only(tmp_path: Path, derived: list[str]) -> None:
    """In one search, a start with another passphrase never gets the kept key of the first one."""
    ws, path = _sealed(tmp_path)
    derived.clear()
    with config_scope():
        with pytest.raises(ValueError):
            EncryptionManager(str(ws), WRONG).decrypt(path.read_bytes())
        assert b"plan nine" in EncryptionManager(str(ws), GOOD).decrypt(path.read_bytes())
    assert derived == [WRONG, GOOD]
