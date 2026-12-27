# Copyright 2026 STARGA, Inc.
"""Nothing changes the keys of a workspace, or seals under old ones, from the check of a restore to its last write.

A rotation that ended between the check and the writes left files that nothing opened. A write that ran beside a forced
restore was answered "ok" and was in no file that opened.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from _sealed_ws import GOOD, KEYS, NEXT, SEALED, backup, fewer_rounds, make, other_keys, read, text, tree

from mind_mem import key_guard, restore_plan, sealed_text
from mind_mem.aside import ASIDE_DIR
from mind_mem.backup_restore import backup_workspace, restore_workspace
from mind_mem.encryption import EncryptionManager, has_magic
from mind_mem.key_guard import KeysBusy
from mind_mem.mind_filelock import FileLock
from mind_mem.storage.refusal import StoreRefused


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    fewer_rounds(monkeypatch)
    return make(tmp_path / "ws", "first")


def _elsewhere(run) -> list:
    """What *run* gave or raised in another thread, which shares no lock with this one."""
    out: list = []

    def body() -> None:
        try:
            out.append(run())
        except Exception as exc:  # noqa: BLE001 - the cell looks at it
            out.append(exc)

    thread = threading.Thread(target=body)
    thread.start()
    thread.join()
    return out


def _after_the_check(monkeypatch, run) -> list:
    """Call *run* in another thread as soon as a restore made its plan; the list takes what it gave."""
    from mind_mem import backup_restore

    real, got = restore_plan.plan_restore, []

    def plan(*args):
        made = real(*args)
        got.extend(_elsewhere(run))
        return made

    monkeypatch.setattr(backup_restore, "plan_restore", plan)
    return got


def _short_waits(monkeypatch) -> None:
    monkeypatch.setattr(key_guard, "CHANGE_WAIT", 0.3)
    monkeypatch.setattr(key_guard, "ONE_FILE_WAIT", 0.1)
    monkeypatch.setattr(key_guard, "ONE_FILE_WAIT_LATER", 0.1)
    monkeypatch.setattr(key_guard, "WRITER_WAIT_WITH_A_FILE", 0.1)
    monkeypatch.setattr(key_guard.wait_for_the_keys, "__defaults__", (0.2,))


def test_a_rotation_after_the_check_waits_or_refuses(ws: Path, monkeypatch) -> None:
    _short_waits(monkeypatch)
    archive = backup(ws)
    rotate = lambda: EncryptionManager(str(ws), GOOD).rotate_key(NEXT, [str(ws / rel) for rel in SEALED])  # noqa: E731
    got = _after_the_check(monkeypatch, rotate)
    restore_workspace(str(ws), archive, force=True)
    assert len(got) == 1 and isinstance(got[0], KeysBusy) and "nothing was written" in str(got[0])
    assert [read(ws, rel) for rel in SEALED] == [text(rel, "first") for rel in SEALED]
    monkeypatch.undo()


@pytest.mark.parametrize("door", ["encrypt_file", "append", "block"])
def test_a_write_to_a_sealed_file_after_the_check_refuses_in_words(ws: Path, monkeypatch, door: str) -> None:
    _short_waits(monkeypatch)
    archive = backup(ws)
    other_keys(ws)
    path = str(ws / SEALED[0])

    def append() -> None:
        with FileLock(path):
            sealed_text.append_text(path, "\nlate\n")

    def block() -> None:
        from mind_mem.block_store_encrypted import EncryptedBlockStore

        with EncryptedBlockStore(str(ws), passphrase=GOOD)._decrypted_target("D-20260101-001"):
            raise AssertionError("the window opened beside a restore")

    seal = lambda: EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / "memory" / "2026-01-01.md"))  # noqa: E731
    got = _after_the_check(monkeypatch, {"encrypt_file": seal, "append": append, "block": block}[door])
    aside = Path(restore_workspace(str(ws), archive, force=True)["moved_aside"])
    assert isinstance(got[0], StoreRefused) and got[0].cause == "keys_changed" and "try again" in str(got[0])
    for place in (ws, aside):
        assert [read(place, rel) for rel in SEALED] == [text(rel, "first") for rel in SEALED]


@pytest.mark.parametrize("change", ["restore", "rotation"])
def test_a_writer_made_before_the_keys_changed_seals_nothing(ws: Path, change: str) -> None:
    old, archive = EncryptionManager(str(ws), GOOD), backup(ws)
    other_keys(ws)
    if change == "restore":
        old = EncryptionManager(str(ws), GOOD)
        restore_workspace(str(ws), archive, force=True)
    day = ws / "memory" / "2026-01-01.md"
    before = day.read_bytes()
    for write in (lambda: old.encrypt_file(str(day)), lambda: sealed_text.rewrite_text(str(day), "x", old)):
        with pytest.raises(StoreRefused, match="open it again") as said:
            write()
        assert said.value.cause == "keys_changed" and day.read_bytes() == before


def test_a_restore_waits_for_a_writer_that_has_its_file(ws: Path, monkeypatch) -> None:
    """The writer read the old salt and holds its file: the restore begins when it is done, and its text goes aside."""
    archive = backup(ws)
    other_keys(ws)
    path, order, has_it = str(ws / SEALED[0]), [], threading.Event()

    def writer() -> None:
        with FileLock(path):
            key = sealed_text.sealed_key(path)
            has_it.set()
            time.sleep(0.4)
            sealed_text.rewrite_text(path, "the last word\n", key)
            order.append("writer")

    thread = threading.Thread(target=writer)
    thread.start()
    has_it.wait()
    got = restore_workspace(str(ws), archive, force=True)
    order.append("restore")
    thread.join()
    assert order == ["writer", "restore"] and read(Path(got["moved_aside"]), SEALED[0]) == b"the last word\n"


def test_a_restore_waits_while_a_block_is_written(ws: Path) -> None:
    """The store holds a sealed file open as plain text for one write: no key changes between that and the seal."""
    from mind_mem.block_store import _atomic_write
    from mind_mem.block_store_encrypted import EncryptedBlockStore

    archive = backup(ws)
    other_keys(ws)
    path, order, is_open = ws / SEALED[0], [], threading.Event()

    def writer() -> None:
        with EncryptedBlockStore(str(ws), passphrase=GOOD)._decrypted_target("D-20260101-001"):
            is_open.set()
            time.sleep(0.4)
            _atomic_write(str(path), "the last word\n")  # the write of the store: the list takes no other text in the window
            order.append("writer")

    thread = threading.Thread(target=writer)
    thread.start()
    is_open.wait()
    got = restore_workspace(str(ws), archive, force=True)
    order.append("restore")
    thread.join()
    aside = Path(got["moved_aside"])
    assert order == ["writer", "restore"] and read(aside, SEALED[0]).splitlines() == [b"the last word"]
    assert has_magic((aside / SEALED[0]).read_bytes()[:6]), "the text of a sealed file went aside as plain text"


def test_a_writer_that_does_not_end_stops_the_restore_before_it_writes(ws: Path, monkeypatch) -> None:
    _short_waits(monkeypatch)
    archive = backup(ws)
    other_keys(ws)
    before = tree(ws)
    with FileLock(str(ws / SEALED[0])):
        got = _elsewhere(lambda: restore_workspace(str(ws), archive, force=True))
    assert isinstance(got[0], KeysBusy) and "DECISIONS.md" in str(got[0]) and tree(ws) == before


def test_an_apply_that_runs_stops_the_restore_before_it_writes(ws: Path, monkeypatch) -> None:
    from mind_mem import restore_files

    monkeypatch.setattr(restore_files, "ROLLBACK_LOCK_WAIT", 0.1)
    archive, before = backup(ws), tree(ws)
    with FileLock(str(ws / ".mind-mem-apply")):
        got = _elsewhere(lambda: restore_workspace(str(ws), archive, force=True))
    assert isinstance(got[0], KeysBusy) and "an apply" in str(got[0]) and tree(ws) == before


def test_a_text_written_after_the_move_is_kept_too(ws: Path, monkeypatch) -> None:
    """Between the move and the write a writer finds no file, makes it again, and is answered "ok"."""
    archive = backup(ws)
    other_keys(ws)
    real = restore_plan.RestorePlan._install

    def then_a_writer(self) -> None:
        real(self)
        (ws / SEALED[1]).write_text("made again\n", encoding="utf-8")

    monkeypatch.setattr(restore_plan.RestorePlan, "_install", then_a_writer)
    aside = Path(restore_workspace(str(ws), archive, force=True)["moved_aside"])
    assert (aside / "tasks" / "TASKS.1.md").read_text(encoding="utf-8") == "made again\n"
    assert read(ws, SEALED[1]) == text(SEALED[1], "first") == read(aside, SEALED[1])


def test_a_backup_waits_for_a_rotation(ws: Path, monkeypatch) -> None:
    _short_waits(monkeypatch)
    with key_guard.exclusive(str(ws), [str(ws / KEYS)]):
        got = _elsewhere(lambda: backup_workspace(str(ws), str(ws.parent / "b.tar.gz")))
    assert isinstance(got[0], StoreRefused) and got[0].cause == "keys_changed" and not (ws.parent / "b.tar.gz").exists()


def test_the_lock_of_a_dead_process_stops_nobody(ws: Path) -> None:
    done = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, encoding="utf-8", check=True)
    (ws / KEYS / "rotation.lock").write_text(done.stdout, encoding="utf-8")
    EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / "memory" / "2026-01-01.md"))
    assert read(ws, "memory/2026-01-01.md") == text("memory/2026-01-01.md", "first")


_WRITER = """
import json, os, sys, time
from mind_mem import encryption
encryption._pbkdf2.__defaults__ = (10,)
from mind_mem.mind_filelock import FileLock, LockTimeout
from mind_mem.sealed_text import append_text
from mind_mem.storage.refusal import StoreRefused
ws, name, stop = sys.argv[1:]
path, ok, refused, n = os.path.join(ws, "decisions", "DECISIONS.md"), [], 0, 0
while not os.path.exists(stop):
    n += 1
    try:
        with FileLock(path):
            append_text(path, f"word {name}-{n}.\\n")
        ok.append(n)
        open(stop + "." + name, "w").close()
    except (StoreRefused, LockTimeout):  # both say no: the write was not answered ok
        refused += 1
    time.sleep(0.005)
print(json.dumps([ok, refused]))
"""


@pytest.mark.timeout(900)  # each restore waits for the lock behind two busy writers: 1 to 4 minutes on a busy machine
def test_each_write_answered_ok_is_in_a_file_that_opens(ws: Path, tmp_path: Path) -> None:
    """Two processes write to a sealed file while restores put one set of keys, then the other one, in place."""
    first = backup(ws)
    other_keys(ws)
    second, stop = backup(ws, "c.tar.gz"), tmp_path / "stop"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    argv = [sys.executable, "-c", _WRITER, str(ws)]
    writers = [subprocess.Popen([*argv, name, str(stop)], env=env, stdout=subprocess.PIPE, encoding="utf-8") for name in "ab"]
    try:
        end = time.monotonic() + 60
        while not all(os.path.exists(f"{stop}.{name}") for name in "ab"):
            assert time.monotonic() < end, "a writer did not start"
            time.sleep(0.02)
        for number in range(8):
            assert restore_workspace(str(ws), second if number % 2 else first, force=True)["moved_aside"]
            time.sleep(0.1)
    finally:
        stop.write_text("", encoding="utf-8")
        said = [writer.communicate(timeout=60)[0] for writer in writers]
    held = b""
    for place in (ws, *(ws / ASIDE_DIR).iterdir()):
        for path in place.glob("*/*.md"):
            data = path.read_bytes()
            held += EncryptionManager(str(place), GOOD).decrypt(data) if has_magic(data) else data  # raises when it does not open
    for name, lines in zip("ab", said):
        ok, _refused = json.loads(lines.splitlines()[-1])
        assert ok, "the writer never wrote"
        assert [n for n in ok if f"word {name}-{n}.".encode() not in held] == []
