# Copyright 2026 STARGA, Inc.
"""A sealed file that is replaced, exchanged, put back or taken away without the passphrase is noticed at its next read."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from _restore_scope import restoring
from _sealed_ws import GOOD, KEYS, NEXT, fewer_rounds, forget
from _stops import stops_at

from mind_mem import encryption, sealed_list
from mind_mem.backup_restore import backup_workspace, restore_workspace
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.derivation_closure import ClosureRefused
from mind_mem.encryption import EncryptionManager, has_magic
from mind_mem.governance_gate import get_gate
from mind_mem.mm_cli import main as mm
from mind_mem.sealed_list import LIST
from mind_mem.storage import get_block_store
from mind_mem.storage.refusal import StoreRefused

DECISIONS, TASKS, PLAIN = "decisions/DECISIONS.md", "tasks/TASKS.md", "entities/tools.md"
IDS = {DECISIONS: "D-20260101-001", TASKS: "T-20260101-001", PLAIN: "TOOL-001"}


def _text(rel: str, word: str = "first") -> str:
    return f"# {rel}\n\n[{IDS[rel]}]\nDate: 2026-01-01\nStatus: active\nStatement: the {word} plank\n"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Two sealed files, one plain file that nobody sealed, and the store of them."""
    fewer_rounds(monkeypatch)
    monkeypatch.setattr(sealed_list, "READ_WAIT", 0.1)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    root = tmp_path / "ws"
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    for rel in (DECISIONS, TASKS):
        (root / rel).parent.mkdir(parents=True)
        (root / rel).write_text(_text(rel), encoding="utf-8")
    for name in ("memory", "entities", "intelligence"):
        (root / name).mkdir()
    (root / "mind-mem.json").write_text('{"block_store": {"backend": "encrypted"}}', encoding="utf-8")
    assert encrypt_workspace(str(root)) == {"encrypted": 2, "skipped": 0, "failed": 0}
    (root / PLAIN).write_text(_text(PLAIN), encoding="utf-8")
    return root


def _ids(ws: Path) -> set[str]:
    return {str(b["_id"]) for b in get_block_store(str(ws)).get_all()}


def _write(ws: Path, word: str = "second", number: int = 1) -> None:
    block = {"_id": f"D-20260101-00{number}", "Date": "2026-01-01", "Status": "active", "Statement": f"the {word} plank"}
    with get_gate(str(ws)).admit_proposal(proposal_id="P-1", content="[]", actor="t"):
        get_block_store(str(ws)).write_block(block)


def _delete(ws: Path) -> None:
    with get_gate(str(ws)).admit_delete(IDS[DECISIONS], rationale="t", actor="t"):
        assert get_block_store(str(ws)).delete_block(IDS[DECISIONS])


def _plaintext(ws: Path) -> None:
    (ws / DECISIONS).write_text(_text(DECISIONS, "planted"), encoding="utf-8")


def _an_older_copy(ws: Path) -> None:
    old = (ws / DECISIONS).read_bytes()
    _write(ws)
    (ws / DECISIONS).write_bytes(old)


def _another_file(ws: Path) -> None:
    (ws / DECISIONS).write_bytes((ws / TASKS).read_bytes())


def _nothing(ws: Path) -> None:
    (ws / DECISIONS).write_bytes(b"")


def _no_list(ws: Path) -> None:
    (ws / LIST).unlink()
    _plaintext(ws)


def _an_empty_list(ws: Path) -> None:
    (ws / LIST).write_bytes(b'{"counter": 9, "files": {}, "format": 1}\n' + b"0" * 64 + b"\n")
    _plaintext(ws)


def _a_changed_list(ws: Path) -> None:
    body, mac = (ws / LIST).read_bytes().split(b"\n", 1)
    said = json.loads(body)
    del said["files"][DECISIONS]
    (ws / LIST).write_bytes(json.dumps(said).encode() + b"\n" + mac)
    _plaintext(ws)


def _a_broken_list(ws: Path) -> None:
    (ws / LIST).write_bytes(b"\x00\x01")


def _gone(ws: Path) -> None:
    (ws / DECISIONS).unlink()


def _under_another_name(ws: Path) -> None:
    (ws / "decisions" / "MORE.md").write_bytes((ws / DECISIONS).read_bytes())


CHANGES: dict[str, Callable[[Path], None]] = {
    "plain text": _plaintext,
    "an older sealed copy": _an_older_copy,
    "another sealed file": _another_file,
    "nothing": _nothing,
    "no list": _no_list,
    "an empty list": _an_empty_list,
    "a changed list": _a_changed_list,
    "a broken list": _a_broken_list,
    "gone": _gone,
    "a copy under another name": _under_another_name,
}


@pytest.mark.parametrize("change", CHANGES.values(), ids=CHANGES)
def test_a_change_without_the_passphrase_refuses_the_read(ws: Path, change: Callable[[Path], None]) -> None:
    assert _ids(ws) == {IDS[DECISIONS], IDS[TASKS], IDS[PLAIN]}
    change(ws)
    with pytest.raises(StoreRefused) as said:
        _ids(ws)
    assert said.value.cause in ("sealed_files_changed", "decrypt_failed") and "mm seal accept" in str(said.value)


@pytest.mark.parametrize("change", [_plaintext, _an_older_copy, _another_file], ids=["plain text", "an older copy", "another file"])
def test_no_write_builds_on_a_changed_file(ws: Path, change: Callable[[Path], None]) -> None:
    change(ws)
    there = (ws / DECISIONS).read_bytes()
    with pytest.raises(StoreRefused):
        _write(ws, "third")
    with pytest.raises((StoreRefused, ClosureRefused)):
        _delete(ws)
    with pytest.raises(StoreRefused):
        EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / DECISIONS))
    with pytest.raises(RuntimeError, match="DECISIONS.md"):
        EncryptionManager(str(ws), GOOD).rotate_key(NEXT, [str(ws / DECISIONS), str(ws / TASKS)])
    assert (ws / DECISIONS).read_bytes() == there and encrypt_workspace(str(ws))["failed"] == 1
    assert (ws / DECISIONS).read_bytes() == there, "a seal run does not make it look like yours"


def test_a_staged_proposal_does_not_go_into_a_planted_file(ws: Path) -> None:
    from mind_mem.sealed_text import append_text, text_of

    _plaintext(ws)
    there = (ws / DECISIONS).read_bytes()
    for act in (lambda: append_text(str(ws / DECISIONS), "more\n"), lambda: text_of(str(ws / DECISIONS))):
        with pytest.raises(StoreRefused) as said:
            act()
        assert said.value.cause == "sealed_files_changed"
    assert (ws / DECISIONS).read_bytes() == there


def test_the_writes_of_the_store_are_never_refused(ws: Path) -> None:
    for number in range(4):
        _write(ws, f"word{number}")
        assert _ids(ws) == {IDS[DECISIONS], IDS[TASKS], IDS[PLAIN]}
    _write(ws, "new", 7)
    assert "D-20260101-007" in _ids(ws)
    _delete(ws)
    assert IDS[DECISIONS] not in _ids(ws) and has_magic((ws / DECISIONS).read_bytes())


def test_a_plain_workspace_may_change_its_passphrase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fewer_rounds(monkeypatch)
    path = tmp_path / PLAIN
    path.parent.mkdir()
    path.write_text(_text(PLAIN), encoding="utf-8")
    for word in (GOOD, NEXT):
        monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", word)
        assert _ids(tmp_path) == {IDS[PLAIN]}
    manager = EncryptionManager(str(tmp_path), NEXT)
    manager.encrypt_file(str(path))
    assert _ids(tmp_path) == {IDS[PLAIN]} and has_magic(path.read_bytes())


# -- a workspace of an earlier release ------------------------------------------------------------------------------------


@pytest.fixture
def old(ws: Path) -> Path:
    """The same workspace as 5.0.6 left it: records without a path, and no list."""
    manager = EncryptionManager(str(ws), GOOD)
    for rel in (DECISIONS, TASKS):
        (ws / rel).write_bytes(encryption._seal_with(manager._pair, _text(rel).encode()))
    shutil.rmtree(ws / os.path.dirname(LIST))
    forget(ws)
    return ws


def test_a_workspace_of_an_earlier_release_opens_and_is_listed(old: Path) -> None:
    assert _ids(old) == {IDS[DECISIONS], IDS[TASKS], IDS[PLAIN]}
    assert (old / LIST).is_file()
    _write(old)
    assert _ids(old) == {IDS[DECISIONS], IDS[TASKS], IDS[PLAIN]}
    _plaintext(old)
    with pytest.raises(StoreRefused):
        _ids(old)


def test_a_workspace_that_cannot_be_written_is_read_without_a_list(old: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = os.makedirs

    def refuses(path, *args, **kwargs):
        if os.path.basename(str(path)) == os.path.dirname(LIST):
            raise PermissionError(13, "Permission denied")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "makedirs", refuses)
    assert _ids(old) == {IDS[DECISIONS], IDS[TASKS], IDS[PLAIN]} and not (old / LIST).exists()


def test_another_passphrase_makes_no_list(old: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", NEXT)
    with pytest.raises(StoreRefused) as said:
        _ids(old)
    assert said.value.cause == "decrypt_failed" and not (old / LIST).exists()
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    assert IDS[DECISIONS] in _ids(old)


# -- a stop, a restore, a rotation ------------------------------------------------------------------------------------------

STEPS: dict[str, Callable[[Path], object]] = {
    "update": _write,
    "create": lambda ws: _write(ws, "new", 7),
    "delete": _delete,
    "the first start": _ids,
    "a seal": lambda ws: EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / PLAIN)),
    "opened for good": lambda ws: EncryptionManager(str(ws), GOOD).decrypt_file_in_place(str(ws / TASKS)),
}


@pytest.mark.skipif(not hasattr(os, "fork"), reason="the stop is made in a forked child")
@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("form", ["this release", "an earlier release"])
def test_a_stop_at_any_moment_leaves_a_workspace_that_reads(request, tmp_path: Path, step: str, form: str) -> None:
    from_here = request.getfixturevalue("ws" if form == "this release" else "old")
    moment = 0
    while True:
        moment += 1
        copy = tmp_path / f"copy{moment}"  # a folder of its own: this process remembers the ledgers of each one
        shutil.copytree(from_here, copy)
        stopped = stops_at(lambda: STEPS[step](copy), moment)
        for lock in copy.rglob("*.lock"):
            if not lock.read_bytes():  # a stop between the making of a lock and its owner's name: it counts as dead after a time
                os.utime(lock, (1, 1))
        held = _ids(copy)
        assert {IDS[TASKS], IDS[PLAIN]} <= held and (step == "delete" or IDS[DECISIONS] in held), f"moment {moment}"
        if moment % 7 == 0:  # and it takes a write, which seals the file again when the stop left it open
            _write(copy, "after", 8)
            assert "D-20260101-008" in _ids(copy) and has_magic((copy / DECISIONS).read_bytes()), f"moment {moment}"
        shutil.rmtree(copy)
        if not stopped:
            break
    assert moment > 5


def test_a_restore_of_a_snapshot_is_no_foreign_change(ws: Path) -> None:
    store, snapshot = get_block_store(str(ws)), str(ws / "intelligence" / "applied" / "snap")
    store.snapshot(snapshot)
    _write(ws)
    _write(ws, "new", 7)
    with restoring(str(ws), block_ids=[IDS[DECISIONS], "D-20260101-007"]):
        store.restore(snapshot)
    assert _ids(ws) == {IDS[DECISIONS], IDS[TASKS], IDS[PLAIN]}
    assert store.get_by_id(IDS[DECISIONS])["Statement"] == "the first plank"


@pytest.mark.parametrize("there", ["a new folder", "the workspace", "with a planted file", "without its list", "after a rotation"])
def test_a_restore_of_a_backup_lists_what_it_wrote(ws: Path, tmp_path: Path, monkeypatch, there: str) -> None:
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    target = tmp_path / "new" if there == "a new folder" else ws
    if there == "with a planted file":
        _plaintext(ws)
    elif there == "without its list":
        shutil.rmtree(ws / os.path.dirname(LIST))
    elif there == "after a rotation":
        EncryptionManager(str(ws), GOOD).rotate_key(GOOD)
    got = restore_workspace(str(target), archive, force=there != "a new folder")
    assert _ids(target) == {IDS[DECISIONS], IDS[TASKS], IDS[PLAIN]}
    if there == "after a rotation":
        shutil.copy2(ws / "mind-mem.json", Path(got["moved_aside"]))
        assert {IDS[DECISIONS], IDS[TASKS]} <= _ids(Path(got["moved_aside"])), "what moved aside is a workspace of its own"


def test_a_rotation_keeps_the_list(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = (ws / DECISIONS).read_bytes()
    EncryptionManager(str(ws), GOOD).rotate_key(NEXT)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", NEXT)
    assert _ids(ws) == {IDS[DECISIONS], IDS[TASKS], IDS[PLAIN]}
    assert len((ws / LIST).read_bytes().split()) == len((ws / LIST).read_bytes().split(b"\n", 1)[0].split()) + 1, "one MAC: the new one"
    (ws / DECISIONS).write_bytes(before)
    with pytest.raises(StoreRefused):
        _ids(ws)


# -- two processes ------------------------------------------------------------------------------------------------------------

_WRITER = """
import os, sys
sys.path.insert(0, sys.argv[3])
from pathlib import Path
from mind_mem import encryption
encryption._pbkdf2.__defaults__ = (10,)
from test_sealed_list import _write
for number in range(int(sys.argv[2])):
    _write(Path(sys.argv[1]), f"word{number}")
"""


def test_a_reader_beside_a_writer_is_not_refused(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sealed_list, "READ_WAIT", 5.0)
    here = os.path.dirname(os.path.abspath(__file__))
    writer = subprocess.Popen([sys.executable, "-c", _WRITER, str(ws), "15", here], env=dict(os.environ))
    reads, end = 0, time.monotonic() + 120
    while writer.poll() is None and time.monotonic() < end:
        assert {IDS[TASKS], IDS[PLAIN]} <= _ids(ws)
        reads += 1
    assert writer.wait(10) == 0 and reads > 3
    assert get_block_store(str(ws)).get_by_id(IDS[DECISIONS])["Statement"] == "the word14 plank"


# -- the word of the owner ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("change", CHANGES.values(), ids=CHANGES)
def test_the_owner_can_accept_what_is_there(ws: Path, change: Callable[[Path], None], capsys: pytest.CaptureFixture[str]) -> None:
    assert mm(["seal", "check"]) == 0
    change(ws)
    files = {p: p.read_bytes() for p in ws.glob("*/*.md")}
    refused = 0
    try:
        refused = mm(["seal", "check"])
    except SystemExit as exc:
        refused = int(exc.code or 0)
    assert refused == 1 and {p: p.read_bytes() for p in ws.glob("*/*.md")} == files, "a check changes nothing"
    assert mm(["seal", "accept"]) == 0
    assert {IDS[TASKS], IDS[PLAIN]} <= _ids(ws) and mm(["seal", "check"]) == 0


def test_a_file_that_no_key_opens_stays_refused(ws: Path) -> None:
    data = bytearray((ws / DECISIONS).read_bytes())
    data[40] ^= 1
    (ws / DECISIONS).write_bytes(bytes(data))
    assert mm(["seal", "accept"]) == 1
    with pytest.raises(StoreRefused):
        _ids(ws)


def test_nothing_is_accepted_on_the_word_of_another_passphrase(ws: Path, monkeypatch, capsys: pytest.CaptureFixture[str]) -> None:
    before = (ws / LIST).read_bytes()
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", NEXT)
    with pytest.raises(SystemExit):
        mm(["seal", "accept"])
    assert "decrypt_failed" in capsys.readouterr().err and (ws / LIST).read_bytes() == before


def test_the_command_names_a_missing_passphrase(ws: Path, monkeypatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    with pytest.raises(SystemExit):
        mm(["seal", "check"])
    assert "passphrase_missing" in capsys.readouterr().err
    assert (ws / KEYS / "salt").is_file()
