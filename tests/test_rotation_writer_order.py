"""Every writer of a sealed file takes the rotation lock before the file's lock, and the rotation keeps every write.

A passphrase rotation holds the workspace's rotation lock and then takes the
lock of each file it swaps. A writer that took a file's lock first and then
waited for the rotation lock would wait for the rotation while the rotation
waited for it, so asking for the rotation lock while holding the lock of a
workspace file is refused. Each writer here is watched at every file lock it
takes: the rotation lock must be held already. The rotation itself checks the
outgoing passphrase before it stages anything, refuses a new passphrase with
blanks at its ends, and stages again a plain listed file that was written
after its staging, so that write is kept under the new key.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from mind_mem import key_check, key_rotation
from mind_mem.encryption import EncryptionManager, has_magic
from mind_mem.mind_filelock import FileLock

OLD, NEW, OTHER = "old-pass-for-the-order-cells", "new-pass-for-the-order-cells", "a-passphrase-that-is-not-it"
PROPOSED = "intelligence/proposed/EDITS_PROPOSED.md"
FILES = ("decisions/DECISIONS.md", "tasks/TASKS.md", PROPOSED)


def _block(bid: str, text: str) -> str:
    return f"[{bid}]\nStatement: {text}\nStatus: active\nDate: 2026-06-01\n\n---\n"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", OLD)
    root = tmp_path / "ws"
    for folder in ("decisions", "tasks", "memory", "intelligence/proposed"):
        (root / folder).mkdir(parents=True)
    (root / "mind-mem.json").write_text(json.dumps({"block_store": {"backend": "encrypted"}}), encoding="utf-8")
    (root / FILES[0]).write_text(_block("D-20260601-001", "alpha"), encoding="utf-8")
    (root / FILES[1]).write_text(_block("T-20260601-001", "beta"), encoding="utf-8")
    (root / PROPOSED).write_text("# Proposed\n\n[P-20260601-001]\nProposalId: P-20260601-001\nStatus: staged\n", encoding="utf-8")
    em = EncryptionManager(str(root), OLD)
    for rel in FILES[1:]:
        em.encrypt_file(str(root / rel))
    return root


class _Watch:
    """Each lock taken on a file of the workspace, with whether the rotation lock was held at that moment."""

    def __init__(self, ws: Path) -> None:
        self.ws, self.taken = str(ws.resolve()), []

    def __enter__(self) -> _Watch:
        real, watch = FileLock.acquire, self

        def acquire(lock: FileLock) -> Any:
            path = os.path.realpath(lock.path)
            if path.startswith(watch.ws + os.sep) and os.sep + ".mind-mem-keys" + os.sep not in path:
                held = any(p.endswith(os.sep + key_check.ROTATION_LOCK) for p in key_check._HELD.get())
                watch.taken.append((os.path.relpath(path, watch.ws), held))
            return real(lock)

        self._real, FileLock.acquire = real, acquire  # type: ignore[method-assign]
        return self

    def __exit__(self, *exc: object) -> None:
        FileLock.acquire = self._real  # type: ignore[method-assign]

    def first_without_rotation_lock(self) -> list[str]:
        return [rel for rel, held in self.taken if not held]


SNAP = "intelligence/applied/20260601-000000"


def _inner_with_its_key(ws: Path) -> tuple[Any, Any]:
    """The workspace store, and the plain store that its encrypted wrapper hands each copy to."""
    from mind_mem.storage import corpus_store

    store = outer = corpus_store(str(ws))
    for _ in range(4):
        if getattr(store, "_em", None) is not None:
            return outer, store
        store = getattr(store, "_primary", None) or getattr(store, "_inner", None)
    raise AssertionError("the workspace store has no encrypted layer")


@pytest.mark.parametrize("verb", ["snapshot", "restore"])
def test_a_snapshot_and_a_restore_hold_the_rotation_lock_while_they_copy(ws: Path, monkeypatch: pytest.MonkeyPatch, verb: str) -> None:
    from _restore_scope import restoring

    outer, encrypted = _inner_with_its_key(ws)
    inner, seen = encrypted._inner, []
    real = getattr(type(inner), verb)

    def watched(self: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(key_check.holds(encrypted._em))
        return real(self, *args, **kwargs)

    outer.snapshot(str(ws / SNAP))
    monkeypatch.setattr(type(inner), verb, watched)
    if verb == "snapshot":
        outer.snapshot(str(ws / SNAP) + "-2")
    else:
        with restoring(str(ws)):
            outer.restore(str(ws / SNAP))
    assert seen == [True]


def _daily_log(ws: Path) -> None:
    from mind_mem.compaction import cleanup_daily_logs

    log = ws / "memory" / "2020-01-01.md"
    log.write_text("an old daily log\n", encoding="utf-8")
    EncryptionManager(str(ws), OLD).encrypt_file(str(log))
    assert cleanup_daily_logs(str(ws), days=30)


def _status(ws: Path) -> None:
    from mind_mem.proposal_status import _mark_proposal_status

    assert _mark_proposal_status(str(ws / PROPOSED), "P-20260601-001", "rejected", reason="a written reason")


def _undo_window(ws: Path) -> None:
    from mind_mem.record_undo import window
    from mind_mem.undo_journal import Journal

    path = str(ws / FILES[1])
    with window(str(ws), Journal(path=str(ws / "j.jsonl"), header={}, records={(path, "T-20260601-001"): None}), None):  # type: ignore[dict-item]
        pass


def _staging(ws: Path) -> None:
    """The batch of the conflict resolver, on a proposal file that is sealed already."""
    from test_conflict_resolver_id_counter import _proposed_path, _resolution

    from mind_mem.conflict_resolver import generate_resolution_proposals

    path = _proposed_path(str(ws))
    path.write_text("# Resolutions\n", encoding="utf-8")
    EncryptionManager(str(ws), OLD).encrypt_file(str(path))
    assert generate_resolution_proposals(str(ws), [_resolution(1)]) == 1
    assert has_magic(path.read_bytes())


WRITERS = [_daily_log, _status, _undo_window, _staging]


@pytest.mark.parametrize("writer", WRITERS, ids=lambda f: f.__name__.strip("_"))
def test_each_writer_holds_the_rotation_lock_before_a_file_lock(ws: Path, writer: Any) -> None:
    with _Watch(ws) as watch:
        writer(ws)
    assert watch.taken, "the writer took no file lock"
    assert watch.first_without_rotation_lock() == []


def test_asking_for_the_rotation_lock_while_holding_a_file_lock_is_refused(ws: Path) -> None:
    em = EncryptionManager(str(ws), OLD)
    with FileLock(str(ws / FILES[1])), pytest.raises(key_check.WorkspaceKeyError, match="holds the lock|lock of"):
        with key_check.sealing(em):
            pass


def test_a_sealed_rewrite_under_the_file_lock_alone_writes_nothing(ws: Path) -> None:
    from mind_mem.sealed_text import rewrite_text, sealed_key

    path = str(ws / PROPOSED)
    before = Path(path).read_bytes()
    with FileLock(path), pytest.raises(key_check.WorkspaceKeyError):
        rewrite_text(path, "# Proposed\n\nanother text\n", sealed_key(path))
    assert Path(path).read_bytes() == before


def _paused_rotation(ws: Path, act: Any, at: str = "salt.next") -> dict[str, Any]:
    """Rotate in a thread; run *act* while the rotation stands just after it wrote the key file *at*."""
    ready, go, result = threading.Event(), threading.Event(), {}
    real = key_rotation._write_key_material

    def hooked(path: str, data: bytes) -> None:
        real(path, data)
        if path.endswith(at):
            ready.set()
            go.wait(60)

    def run() -> None:
        try:
            result["rotated"] = EncryptionManager(str(ws), OLD).rotate_key(NEW, [str(ws / f) for f in FILES])
        except Exception as exc:  # the cell reads it
            result["rotated"] = exc

    key_rotation._write_key_material = hooked  # type: ignore[assignment]
    try:
        worker = threading.Thread(target=run)
        worker.start()
        assert ready.wait(60), result
        result["act"] = act()
    finally:
        go.set()
        worker.join(60)
        key_rotation._write_key_material = real  # type: ignore[assignment]
    return result


def test_a_plain_listed_file_written_after_its_staging_keeps_the_write(ws: Path) -> None:
    path = str(ws / FILES[0])

    def write() -> None:  # a plain file has no seal to wait on: its writer takes only the file's lock
        with FileLock(path), open(path, "a", encoding="utf-8") as handle:
            handle.write(_block("D-20260601-002", "written during the rotation"))

    result = _paused_rotation(ws, write)
    assert result["rotated"] == len(FILES), result
    data = Path(path).read_bytes()
    assert has_magic(data)
    assert b"written during the rotation" in EncryptionManager(str(ws), NEW).decrypt(data)


def _unchanged(ws: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted((ws / ".mind-mem-keys").iterdir())} | {f: (ws / f).read_bytes() for f in FILES}


def test_a_wrong_outgoing_passphrase_is_refused_before_anything_is_staged(ws: Path) -> None:
    before = _unchanged(ws)
    with pytest.raises(RuntimeError, match="refused"):
        EncryptionManager(str(ws), OTHER).rotate_key(NEW, [str(ws / f) for f in FILES])
    assert _unchanged(ws) == before
    assert not list(ws.rglob("*.rotate.tmp"))


@pytest.mark.parametrize("new", [" " + NEW, NEW + "\n", "\t" + NEW + " "])
def test_a_new_passphrase_with_blanks_at_its_ends_is_refused(ws: Path, new: str) -> None:
    before = _unchanged(ws)
    with pytest.raises(ValueError, match="blanks"):
        EncryptionManager(str(ws), OLD).rotate_key(new, [str(ws / f) for f in FILES])
    assert _unchanged(ws) == before


def test_a_sealed_rewrite_with_a_key_from_before_a_rotation_writes_nothing(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.sealed_text import rewrite_text, sealed_key, write_lock

    path = str(ws / PROPOSED)
    stale = sealed_key(path)
    EncryptionManager(str(ws), OLD).rotate_key(NEW, [str(ws / f) for f in FILES])
    before = Path(path).read_bytes()
    with write_lock(path), pytest.raises(key_check.WorkspaceKeyError, match="rotated"):
        rewrite_text(path, "# Proposed\n\nanother text\n", stale)
    assert Path(path).read_bytes() == before


#: The calls that may write a sealed file under the lock of their caller, and the functions that make one without
#: :func:`mind_mem.sealed_text.write_lock` of their own, each with the one that takes it.
SEALED_WRITES = {"append_text", "rewrite_text", "stage_proposal_block", "write_proposal_status", "unsealed"}
LOCKED_BY_THE_CALLER = {
    ("sealed_text.py", "append_text"): "the callers below",
    ("sealed_text.py", "write_text"): "takes the rotation lock itself: a derived file with one writer",
    ("proposal_sink.py", "stage_proposal_block"): "the callers below",
    ("proposal_sink.py", "write_proposal_status"): "proposal_status._mark_proposal_status",
    ("intel_scan.py", "_generate_proposals"): "intel_scan.generate_proposals",
}


def test_each_caller_of_a_sealed_write_takes_the_one_helper() -> None:
    import ast

    import mind_mem

    def called(node: ast.AST) -> set[str]:
        calls = [n.func for n in ast.walk(node) if isinstance(n, ast.Call)]
        return {f.id if isinstance(f, ast.Name) else getattr(f, "attr", "") for f in calls}

    src, bare = Path(mind_mem.__file__).parent, set()
    for path in src.rglob("*.py"):
        for function in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(function, ast.FunctionDef) and (names := called(function)) & SEALED_WRITES and "write_lock" not in names:
                bare.add((path.relative_to(src).as_posix(), function.name))
    assert bare == set(LOCKED_BY_THE_CALLER)
