# Copyright 2026 STARGA, Inc.
"""One key derivation per search, bound to the bytes of ``salt``.

A search (a key scope) derives the key of a workspace once, for its door start,
its legs, its exit and its worker threads. A rotation or an erase of the key
folder during the search makes it derive once more, never use the old key for
the new salt; a second change refuses. Nothing is kept across searches, and two
searches with two passphrases each derive their own key. Two key folders keep a
key each, two legs that start at once wait for one derivation, and the search
command derives once.
"""

from __future__ import annotations

import os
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
        assert new._mac_key != old._mac_key  # a new salt: the old key is not used for it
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


def test_a_manager_holds_the_pair_of_the_one_key_schedule(tmp_path: Path) -> None:
    """The start, the retained keys and the rotation all hold what :func:`encryption._derive_pair` gives."""
    ws, path = _sealed(tmp_path)
    em = EncryptionManager(str(ws), GOOD)
    salt = (ws / ".mind-mem-keys" / "salt").read_bytes()
    assert (em._mac_key, em._enc_key) == encryption._derive_pair(GOOD, salt)
    em.rotate_key(NEW, [str(path)])
    assert (em._mac_key, em._enc_key) == encryption._derive_pair(NEW, em._salt)
    assert b"plan nine" in EncryptionManager(str(ws), NEW).decrypt(path.read_bytes())


def test_the_key_schedule_is_written_once_in_the_source() -> None:
    """Each split of a key into its parts for encryption and for the MAC is in ``_derive_pair``: two copies drift apart."""
    import ast

    src = Path(encryption.__file__).resolve().parent
    found = []
    for path in sorted(src.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or fn.name == "_derive_pair":
                continue
            for node in ast.walk(fn):
                if isinstance(node, ast.Constant) and node.value in (b"encrypt", b"authenticate"):
                    found.append(f"{path.relative_to(src)}:{fn.name}")
    assert found == [], f"a second copy of the key schedule: {sorted(set(found))}"


def _resealed(ws: Path, path: Path) -> bytes:
    """The first write of a rotation that keeps the passphrase: a new salt, and the file sealed under it."""
    plain = EncryptionManager(str(ws), GOOD).decrypt(path.read_bytes())
    salt = os.urandom(32)
    (ws / ".mind-mem-keys" / "salt").write_bytes(salt)
    mac_key, enc_key = encryption._derive_pair(GOOD, salt)
    path.write_bytes(_seal(enc_key, mac_key, plain))
    return salt


def _seal(enc_key: bytes, mac_key: bytes, plain: bytes) -> bytes:
    import hashlib
    import hmac

    nonce = os.urandom(encryption._NONCE_SIZE)
    ciphertext = encryption._xor_bytes(plain, encryption._keystream(enc_key, nonce, len(plain)))
    return encryption._MAGIC + nonce + ciphertext + hmac.new(mac_key, nonce + ciphertext, hashlib.sha256).digest()


def test_a_read_between_the_two_writes_of_a_rotation_answers_and_derives_once_more(tmp_path: Path, derived: list[str]) -> None:
    """A rotation writes the salt, then the check value: one change, so the search answers and never refuses."""
    ws, path = _sealed(tmp_path)
    derived.clear()
    with config_scope():
        EncryptionManager(str(ws), GOOD).decrypt(path.read_bytes())  # the leg
        assert derived == [GOOD]
        _resealed(ws, path)  # the first write of the rotation (its own derivation is not the search's)
        derived.clear()
        assert b"plan nine" in EncryptionManager(str(ws), GOOD).decrypt(path.read_bytes())  # read between the writes
        assert derived == [GOOD]  # one more derivation, for the new salt
        (ws / ".mind-mem-keys" / "salt.check").write_bytes(os.urandom(32))  # the second write
        assert b"plan nine" in EncryptionManager(str(ws), GOOD).decrypt(path.read_bytes())  # the exit: no refusal
    assert derived == [GOOD]


def test_the_first_start_in_a_search_derives_once(tmp_path: Path, derived: list[str]) -> None:
    """The salt is made, the key derived, then a check value is written: the next read of the search derives nothing."""
    ws = tmp_path / "fresh"
    ws.mkdir()
    with config_scope():
        EncryptionManager(str(ws), GOOD)
        (ws / ".mind-mem-keys" / "salt.check").write_bytes(os.urandom(32))  # what a start that writes a check value does
        EncryptionManager(str(ws), GOOD)
    assert derived == [GOOD]


def test_two_key_folders_in_one_search_each_keep_their_own_key(tmp_path: Path, derived: list[str]) -> None:
    """The kept key is named by its key folder: a second folder with the same passphrase is never opened with the first one's key."""
    first, first_path = _sealed(tmp_path / "a")
    second, second_path = _sealed(tmp_path / "b")
    derived.clear()
    with config_scope():
        for _read in range(3):
            assert b"plan nine" in EncryptionManager(str(first), GOOD).decrypt(first_path.read_bytes())
            assert b"plan nine" in EncryptionManager(str(second), GOOD).decrypt(second_path.read_bytes())
    assert derived == [GOOD, GOOD]  # one for each folder, and no refusal


def test_two_legs_that_start_at_once_wait_for_one_slow_derivation(
    tmp_path: Path, derived: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, path = _sealed(tmp_path)
    counted = encryption._pbkdf2

    def slow(passphrase: str, salt: bytes, *a: object, **kw: object) -> bytes:
        import time

        time.sleep(0.06)
        return counted(passphrase, salt, *a, **kw)

    monkeypatch.setattr(encryption, "_pbkdf2", slow)
    derived.clear()
    start = threading.Barrier(4)

    def leg(_n: int) -> bytes:
        start.wait()
        return EncryptionManager(str(ws), GOOD).decrypt(path.read_bytes())

    with config_scope():
        with ThreadPoolExecutor(max_workers=4) as pool:
            assert all(b"plan nine" in got for got in pool.map(bind_current(leg), range(4)))
    assert derived == [GOOD]


def test_the_search_command_derives_the_key_once(
    tmp_path: Path, derived: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import contextlib
    import io

    from mind_mem import mm_cli
    from mind_mem.init_workspace import init

    root = tmp_path / "ws"
    with contextlib.redirect_stdout(io.StringIO()):
        init(str(root), backend="encrypted")
    (root / "decisions" / "DECISIONS.md").write_text("[D-20261223-001]\nStatus: active\nStatement: plan nine\n\n", encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    derived.clear()
    assert mm_cli.main(["recall", "plan nine"]) == 0
    assert "D-20261223-001" in capsys.readouterr().out and derived == [GOOD]
