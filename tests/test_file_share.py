# Copyright 2026 STARGA, Inc.
"""A file that is replaced while another process reads it: neither side fails (Windows sharing rules).

On Windows a replace is refused while any handle is open on the target, and an
open is refused while the replace holds the file; no handle CPython opens
shares deletes. The readers of the corpus take no lock, so a write that held
its lock still failed with ``PermissionError: [WinError 5]``, and a refused
read was reported as something else (an absent chain seal, the default
governance mode). :mod:`mind_mem.file_share` waits, with a bound, on both
sides. The refusals are injected here, so the Windows path runs on every host;
the last test holds a real handle in another process.
"""

from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

import pytest
from write_class.door_scan import raw_scan

from mind_mem import (
    apply_engine,
    block_lookup,
    block_parser,
    block_store,
    encryption,
    file_share,
    hash_chain_v2,
    intel_scan,
    proposal_sink,
    served_ledger,
    write_ids,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASSPHRASE = "a passphrase of this test"
BLOCK = "[D-20261221-001]\nStatement: kept\nStatus: active\n\n---\n"


class _Clock:
    """A clock that only a sleep moves."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now, self.sleeps = 100.0, 0
        monkeypatch.setattr(file_share.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(file_share.time, "sleep", self._sleep)

    def _sleep(self, seconds: float) -> None:
        self.now, self.sleeps = self.now + seconds, self.sleeps + 1


@pytest.fixture()
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    monkeypatch.setattr(file_share, "MAY_BE_REFUSED", True)
    return _Clock(monkeypatch)


def _refuse_replace(monkeypatch: pytest.MonkeyPatch, target: str, times: int) -> list[str]:
    """``os.replace`` onto *target* is refused *times* times; returns the list of refused calls."""
    real, refused = os.replace, []

    def replace(src, dst, **kw):
        if os.path.realpath(dst) == os.path.realpath(target) and len(refused) < times:
            refused.append(str(dst))
            raise PermissionError(13, "Access is denied")
        return real(src, dst, **kw)

    monkeypatch.setattr(os, "replace", replace)
    return refused


def _refuse_open(monkeypatch: pytest.MonkeyPatch, target: str, times: int) -> list[str]:
    """``open`` of *target* is refused *times* times; returns the list of refused calls."""
    real, refused = builtins.open, []

    def opener(file, *a, **kw):
        if isinstance(file, (str, os.PathLike)) and os.path.realpath(file) == os.path.realpath(target) and len(refused) < times:
            refused.append(str(file))
            raise PermissionError(13, "Permission denied")
        return real(file, *a, **kw)

    monkeypatch.setattr(builtins, "open", opener)
    return refused


def _workspace(tmp_path: Path) -> str:
    for name in ("memory", "decisions", "intelligence/proposed", ".mind-mem-wal"):
        (tmp_path / name).mkdir(parents=True)
    return str(tmp_path)


def _write_status(ws: str) -> str:
    path = os.path.join(ws, "intelligence", "proposed", "DECISIONS_PROPOSED.md")
    Path(path).write_text("[P-20261221-001]\nProposalId: P-20261221-001\nStatus: staged\n", encoding="utf-8")
    return path


def _encrypted(ws: str) -> tuple[encryption.EncryptionManager, str]:
    manager = encryption.EncryptionManager(ws, PASSPHRASE)
    path = os.path.join(ws, "decisions", "DECISIONS.md")
    Path(path).write_text(BLOCK, encoding="utf-8", newline="\n")
    return manager, path


def _w_corpus(ws):
    path = os.path.join(ws, "decisions", "DECISIONS.md")
    Path(path).write_text("old\n", encoding="utf-8")
    return path, lambda: block_store._atomic_write(path, BLOCK), lambda: Path(path).read_text(encoding="utf-8") == BLOCK


def _w_encrypt(ws):
    manager, path = _encrypted(ws)
    return path, lambda: manager.encrypt_file(path), lambda: encryption.has_magic(Path(path).read_bytes())


def _w_rotate(ws):
    manager, path = _encrypted(ws)
    manager.encrypt_file(path)
    before = Path(path).read_bytes()
    return path, lambda: manager.rotate_key("another passphrase", [path]), lambda: Path(path).read_bytes() != before


def _w_status(ws):
    path = _write_status(ws)
    write = lambda: proposal_sink.write_proposal_status(path, "P-20261221-001", "applied")  # noqa: E731
    return path, write, lambda: "Status: applied" in Path(path).read_text(encoding="utf-8")


def _w_ids(ws):
    path = os.path.join(ws, "decisions", "DECISIONS.md")
    side = write_ids.sidecar_path(path)
    assert side is not None
    write_ids.stamp(path, {"D-1": "first"})
    return side, lambda: write_ids.stamp(path, {"D-1": "second"}), lambda: write_ids.read(path) == {"D-1": "second"}


def _w_chain_head(ws):
    db = os.path.join(ws, "chain.db")
    return hash_chain_v2.head_path(db), lambda: hash_chain_v2.write_head(db, "ab"), lambda: hash_chain_v2.read_head(db) == "ab"


def _w_served_head(ws):
    path = str(served_ledger._head_path(ws))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path, lambda: served_ledger._write_head(ws, "cd"), lambda: served_ledger._read_head(ws) == "cd"


def _w_scan_state(ws):
    path = os.path.join(ws, "memory", "intel-state.json")
    return path, lambda: intel_scan.save_intel_state(ws, {"n": 1}), lambda: json.loads(Path(path).read_text(encoding="utf-8")) == {"n": 1}


def _w_apply_state(ws):
    path = os.path.join(ws, "memory", "intel-state.json")
    return (
        path,
        lambda: apply_engine._save_intel_state(ws, {"n": 2}),
        lambda: json.loads(Path(path).read_text(encoding="utf-8")) == {"n": 2},
    )


WRITERS: list[Callable] = [
    _w_corpus,
    _w_encrypt,
    _w_rotate,
    _w_status,
    _w_ids,
    _w_chain_head,
    _w_served_head,
    _w_scan_state,
    _w_apply_state,
]


@pytest.mark.parametrize("site", WRITERS, ids=lambda f: f.__name__[3:])
def test_a_write_waits_for_the_reader_of_its_target(site, tmp_path, clock, monkeypatch) -> None:
    path, write, landed = site(_workspace(tmp_path))
    refused = _refuse_replace(monkeypatch, path, 3)
    write()
    assert len(refused) == 3 and clock.sleeps == 3 and clock.now < 100.05, "the wait polls, it does not sleep out the bound"
    assert landed()
    assert not [n for n in os.listdir(os.path.dirname(path)) if n.endswith(".tmp")]


def _r_parse(ws):
    path = _w_corpus(ws)[0]
    Path(path).write_text(BLOCK, encoding="utf-8")
    return path, lambda: [b["_id"] for b in block_parser.parse_file(path)] == ["D-20261221-001"]


def _r_lookup(ws):
    path = _r_parse(ws)[0]
    return path, lambda: (block_lookup.get_by_id_in_file(path, "D-20261221-001") or {}).get("Statement") == "kept"


def _r_edit(ws):
    path = _r_parse(ws)[0]
    return path, lambda: block_store._read_corpus_for_edit(path) == BLOCK


def _r_decrypt(ws):
    manager, path = _encrypted(ws)
    manager.encrypt_file(path)
    return path, lambda: manager.decrypt_file(path).decode("utf-8") == BLOCK


def _r_is_encrypted(ws):
    manager, path = _encrypted(ws)
    manager.encrypt_file(path)
    return path, lambda: manager.is_encrypted(path) is True


def _sealed_store(ws):
    from mind_mem.block_store_encrypted import EncryptedBlockStore

    manager, path = _encrypted(ws)
    manager.encrypt_file(path)
    return EncryptedBlockStore(ws, passphrase=PASSPHRASE), path


def _r_sealed_corpus(ws):
    store, path = _sealed_store(ws)
    return path, lambda: store._corpus_is_sealed() is True


def _r_sealed_block(ws):
    store, path = _sealed_store(ws)
    return path, lambda: (store.get_by_id("D-20261221-001") or {}).get("Statement") == "kept"


def _r_seal_run(ws):
    from mind_mem.block_store_encrypted import encrypt_workspace

    _store, path = _sealed_store(ws)
    return path, lambda: encrypt_workspace(ws) == {"encrypted": 0, "skipped": 1, "failed": 0}


def _r_ids(ws):
    path = os.path.join(ws, "decisions", "DECISIONS.md")
    write_ids.stamp(path, {"D-1": "first"})
    return write_ids.sidecar_path(path), lambda: write_ids.read(path) == {"D-1": "first"}


def _r_chain_head(ws):
    db = os.path.join(ws, "chain.db")
    hash_chain_v2.write_head(db, "ab")
    return hash_chain_v2.head_path(db), lambda: hash_chain_v2.read_head(db) == "ab"


def _r_served_head(ws):
    path, write, _landed = _w_served_head(ws)
    write()
    return path, lambda: served_ledger._read_head(ws) == "cd"


def _enforce(ws):
    path = os.path.join(ws, "memory", "intel-state.json")
    Path(path).write_text(json.dumps({"governance_mode": "enforce"}), encoding="utf-8")
    return path


def _r_scan_state(ws):
    return _enforce(ws), lambda: intel_scan.load_intel_state(ws)["governance_mode"] == "enforce"


def _r_apply_state(ws):
    return _enforce(ws), lambda: apply_engine._load_intel_state(ws) == {"governance_mode": "enforce"}


READERS: list[Callable] = [
    _r_parse,
    _r_lookup,
    _r_edit,
    _r_decrypt,
    _r_is_encrypted,
    _r_sealed_corpus,
    _r_sealed_block,
    _r_seal_run,
    _r_ids,
    _r_chain_head,
    _r_served_head,
    _r_scan_state,
    _r_apply_state,
]


@pytest.mark.parametrize("site", READERS, ids=lambda f: f.__name__[3:])
def test_a_read_waits_for_the_replace_of_its_file(site, tmp_path, clock, monkeypatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    path, reads_true_state = site(_workspace(tmp_path))
    refused = _refuse_open(monkeypatch, path, 3)
    assert reads_true_state()
    assert len(refused) == 3 and clock.sleeps == 3


def test_a_refusal_that_does_not_end_is_raised_after_the_bound(tmp_path, clock, monkeypatch) -> None:
    path = os.path.join(_workspace(tmp_path), "decisions", "DECISIONS.md")
    Path(path).write_text("old\n", encoding="utf-8")
    _refuse_replace(monkeypatch, path, 10**6)
    start = clock.now
    with pytest.raises(PermissionError):
        block_store._atomic_write(path, BLOCK)
    assert file_share.REPLACE_WAIT_SECONDS <= clock.now - start < file_share.REPLACE_WAIT_SECONDS + 0.1
    assert Path(path).read_text(encoding="utf-8") == "old\n"
    assert os.listdir(os.path.dirname(path)) == ["DECISIONS.md"]
    _refuse_open(monkeypatch, path, 10**6)
    for read in (block_parser.parse_file, file_share.open_bytes):
        start = clock.now
        with pytest.raises(PermissionError):
            read(path)
        assert file_share.OPEN_WAIT_SECONDS <= clock.now - start < file_share.OPEN_WAIT_SECONDS + 0.1


def test_the_bounds_are_shorter_than_the_wait_for_the_file_lock() -> None:
    """A writer waits, and may read, inside its file lock: a waiter for that lock must outlast it."""
    from mind_mem.mind_filelock import FileLock

    assert 0 < file_share.OPEN_WAIT_SECONDS < file_share.REPLACE_WAIT_SECONDS <= FileLock("x").timeout / 2


def test_another_error_is_raised_at_once(tmp_path, clock) -> None:
    with pytest.raises(FileNotFoundError):
        file_share.replace_file(str(tmp_path / "absent"), str(tmp_path / "x"))
    with pytest.raises(FileNotFoundError):
        file_share.open_text(str(tmp_path / "absent"))
    with pytest.raises(FileNotFoundError):
        file_share.open_bytes(str(tmp_path / "absent"))
    assert clock.sleeps == 0


def test_where_no_replace_is_refused_the_first_answer_stands_and_no_clock_is_read(tmp_path, clock, monkeypatch) -> None:
    monkeypatch.setattr(file_share, "MAY_BE_REFUSED", False)
    monkeypatch.setattr(file_share.time, "monotonic", lambda: pytest.fail("the off path read the clock"))
    path = str(tmp_path / "f")
    Path(path).write_text("a", encoding="utf-8")
    Path(path + ".new").write_bytes("é".encode())
    file_share.replace_file(path + ".new", path)
    with file_share.open_text(path) as text, file_share.open_bytes(path) as raw:
        assert text.read() == "é" and raw.read() == "é".encode()
    Path(path).write_bytes(b"\x97")  # not UTF-8: refused, or replaced when the caller asks for it
    with file_share.open_text(path, errors="replace") as text:
        assert text.read() == "\ufffd"
    with file_share.open_text(path) as text, pytest.raises(UnicodeDecodeError):
        text.read()
    refused = _refuse_open(monkeypatch, path, 1)
    with pytest.raises(PermissionError):
        file_share.open_text(path)
    assert len(refused) == 1 and clock.sleeps == 0


def test_the_flag_names_windows_only() -> None:
    assert file_share.MAY_BE_REFUSED is (sys.platform == "win32")


#: Files that a process may read while another one replaces them: the site calls ``replace_file``, never ``os.replace``.
SHARED = {
    "apply_engine.py::_save_intel_state",
    "block_store.py::_atomic_write",
    "encryption.py::EncryptionManager.rotate_key",
    "encryption.py::_replace_corpus_file",
    "evidence_recovery.py::recover_chain",
    "hash_chain_v2.py::write_head",
    "intel_scan.py::save_intel_state",
    "proposal_sink.py::write_proposal_status",
    "served_ledger.py::_write_head",
    "write_ids.py::stamp",
}


def test_the_replace_sites_of_shared_files_use_the_shared_door() -> None:
    found = raw_scan(ROOT)
    prefix = "src/mind_mem/"
    assert {k[len(prefix) :].rsplit("::", 1)[0] for k in found if k.endswith("::replace_file")} == SHARED
    assert not [s for s in SHARED if f"{prefix}{s}::os.replace" in found]


HOLDER = "import sys, time\nwith open(sys.argv[1], encoding='utf-8') as h:\n    print('held', flush=True)\n    time.sleep(0.5)\n"


def test_a_write_lands_while_another_process_holds_the_file_open(tmp_path) -> None:
    """No injection: on Windows the first replace is refused by the holder's handle; on POSIX it lands at once."""
    path = os.path.join(_workspace(tmp_path), "decisions", "DECISIONS.md")
    Path(path).write_text("old\n", encoding="utf-8")
    holder = subprocess.Popen([sys.executable, "-c", HOLDER, path], stdout=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        block_store._atomic_write(path, BLOCK)
    finally:
        holder.communicate(timeout=30)
    assert Path(path).read_text(encoding="utf-8") == BLOCK
