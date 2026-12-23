# Copyright 2026 STARGA, Inc.
"""A door that changes the text of a corpus file gives the answer of the plain twin on a sealed workspace, and keeps it sealed.

These doors opened the file as text to change it: on a sealed file they raised ``UnicodeDecodeError`` or refused the
op. Each door runs on both copies. The answers and the records after it are the same, each file that was sealed is
still sealed, and no file outside the undo journal holds the text of a sealed one in the clear.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from _sealed_twin import (  # noqa: F401  (fixtures)
    LIVE,
    PASSPHRASE,
    TARGET,
    TODAY,
    TOKEN,
    answer,
    cli,
    plain_files_with,
    sealed_text,
    twin_template,
    twins,
    without_key,
)

from mind_mem.admission import GovernanceBypassError
from mind_mem.storage.refusal import StoreRefused

DECISIONS = "decisions/DECISIONS.md"
NEW = "D-20260101-009"
_BLOCK = f"[{NEW}]\nDate: 2026-01-01\nStatus: active\nStatement: The {TOKEN} plan is nine."
#: Before-images of an apply: a file of their own, with a row of its own in the list of places that hold block text.
_JOURNAL = ".mind-mem-wal/"


def _op(**op: Any) -> Callable[[str], Any]:
    """One op of an apply on the decisions file, in the scope of an admission, and every record after it."""

    def run(ws: str) -> Any:
        from mind_mem.apply_engine import execute_op
        from mind_mem.governance_gate import get_gate

        with get_gate(ws).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
            done = execute_op(ws, {"file": DECISIONS, **op})
        return done, _records(ws)

    return run


def _supersede_with_no_store(ws: str) -> Any:
    from mind_mem.apply_engine import _op_supersede_decision

    return _op_supersede_decision(f"{ws}/{DECISIONS}", {"target": LIVE, "new_block": _BLOCK}), _records(ws)


def _records(ws: str) -> Any:
    from mind_mem.storage import get_block_store

    return sorted(((str(b["_id"]), str(b.get("Status")), str(b.get("Statement"))) for b in get_block_store(ws).get_all()))


def _summary(ws: str) -> Any:
    from mind_mem.sealed_text import text_of
    from mind_mem.session_summarizer import write_summary

    said = [{"role": "user", "content": f"We decided to keep the {TOKEN} index, part {n}."} for n in range(5)]
    first = write_summary(ws, "/nowhere/first.jsonl", said, transcript_hash="0123456789abcdef")
    again = write_summary(ws, "/nowhere/first.jsonl", said, transcript_hash="0123456789abcdef")
    second = write_summary(ws, "/nowhere/second.jsonl", said, transcript_hash="fedcba9876543210")
    written = text_of(f"{ws}/summaries/daily/{TODAY}.md")
    return first, again, second, re.sub(r"(?<=\d{4}-\d\d-\d\d )\d\d:\d\d", "<MINUTE>", written)  # the twins run one after the other


def _delete_of_a_signal(ws: str) -> Any:
    """The id prefix names no file, so the store finds the record by a walk over the corpus."""
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    with get_gate(ws).admit_delete("SIG-20200101-001", actor="test", rationale="test"):
        return get_block_store(ws).delete_block("SIG-20200101-001"), _records(ws)


def _preview(ws: str) -> Any:
    """The preview runs each op on a copy with no key of its own: a text op there uses the key of the workspace."""
    patch = "".join(f"    {line}\n" for line in _BLOCK.splitlines())
    insert = f"- op: insert_after_block\n  file: {DECISIONS}\n  target: {LIVE}\n  patch: |\n{patch}"
    _stage(Path(ws), _set_status(LIVE, "revoked"), insert)
    from mind_mem.review_preview import preview_diff
    from mind_mem.review_queue import load_queue

    return [preview_diff(ws, item) for item in load_queue(ws) if item.proposal_id == STAGED]


#: Door -> how it runs, and a text that its answer on the plain twin holds (so the door did its work).
DOORS: dict[str, tuple[Callable[[str], Any], str]] = {
    "insert_after_block": (_op(op="insert_after_block", target=LIVE, patch=_BLOCK), "inserted after"),
    "replace_range": (
        _op(op="replace_range", target=TARGET, range={"start": "Statement:", "end": "Date:"}, patch=f"Statement: {TOKEN} two."),
        "replaced 1 lines",
    ),
    "supersede_decision with no store": (_supersede_with_no_store, "new block appended"),
    "session summary": (_summary, "SESS-"),
    "delete by a walk": (_delete_of_a_signal, "(True, "),
    "mind-mem-compact": (cli("compaction", "$WS"), "T-20250101-001"),
    "review preview": (_preview, "+Status: revoked"),
}


def _sealed_files(ws: Path) -> set[str]:
    from mind_mem.encryption import has_magic

    return {p.relative_to(ws).as_posix() for p in ws.rglob("*.md") if has_magic(p.read_bytes())}


@pytest.fixture
def day_file(twins: tuple[Path, Path]) -> tuple[Path, Path]:  # noqa: F811
    """The twins with a summary file of today that holds one entry already, sealed on the sealed side."""
    from mind_mem.encryption import EncryptionManager

    for ws in twins:
        path = ws / "summaries" / "daily" / f"{TODAY}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# Session Summaries\n\n---\n\n[SESS-{TODAY.replace('-', '')}-004]\nStatus: active\n\n---\n\n", encoding="utf-8")
    EncryptionManager(str(twins[0]), PASSPHRASE).encrypt_file(str(twins[0] / "summaries" / "daily" / f"{TODAY}.md"))
    return twins


@pytest.mark.parametrize("door", list(DOORS))
def test_the_door_writes_as_on_the_plain_twin_and_each_file_stays_sealed(day_file: tuple[Path, Path], door: str) -> None:
    sealed, plain = day_file
    before = _sealed_files(sealed)
    run, work = DOORS[door]
    want = answer(run, plain)
    assert work in want
    assert answer(run, sealed) == want
    gone = {rel for rel in before if not (sealed / rel).exists()}
    assert gone == {rel for rel in before if not (plain / rel).exists()}
    assert before - gone <= _sealed_files(sealed)
    assert [rel for rel in plain_files_with(sealed, TOKEN) if not rel.startswith(_JOURNAL)] == []


@pytest.mark.parametrize("door", list(DOORS))
def test_with_no_key_the_door_refuses_and_changes_no_file(
    day_file: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], door: str
) -> None:
    sealed, _plain = day_file
    without_key(sealed, monkeypatch)
    before = {p: p.read_bytes() for p in sealed.rglob("*.md")}
    try:
        got = answer(DOORS[door][0], sealed)
    except (StoreRefused, GovernanceBypassError) as refused:  # an erase refuses in its own class, from the store's refusal
        store = refused if isinstance(refused, StoreRefused) else refused.__cause__
        assert isinstance(store, StoreRefused) and store.cause == "passphrase_missing"
    else:
        assert got.startswith("exit ") and "passphrase_missing" in got + capsys.readouterr().err
    assert {p: p.read_bytes() for p in sealed.rglob("*.md")} == before


def test_an_archive_made_from_a_sealed_file_is_sealed_and_keeps_what_a_plain_one_held(twins: tuple[Path, Path]) -> None:  # noqa: F811
    for ws in twins:
        (ws / "tasks" / "TASKS_ARCHIVE.md").write_text("[T-20240101-001]\nStatus: done\nTitle: older\n\n---\n", encoding="utf-8")
        answer(DOORS["mind-mem-compact"][0], ws)
    sealed, plain = twins
    text = (plain / "tasks" / "TASKS_ARCHIVE.md").read_text(encoding="utf-8")
    assert "T-20240101-001" in text and TOKEN in text
    assert sealed_text(sealed, "tasks/TASKS_ARCHIVE.md") == text


STAGED = "P-20260101-002"


def _may_apply(ws: Path) -> None:
    """Put *ws* in the mode in which an apply runs."""
    import json

    from mind_mem.spec_binding import SpecBindingManager

    config = ws / "mind-mem.json"
    config.write_text(json.dumps({**json.loads(config.read_text(encoding="utf-8")), "governance_mode": "propose"}), encoding="utf-8")
    SpecBindingManager(str(config)).rebind(str(config))


def _stage(ws: Path, *ops: str) -> None:
    """Stage a proposal with *ops* on the decisions file of *ws*, in a file that keeps its state (plain or sealed)."""
    from mind_mem.apply_engine import compute_fingerprint
    from mind_mem.block_parser import parse_blocks
    from mind_mem.sealed_text import append_text, write_lock

    _may_apply(ws)
    head = (
        f"\n[{STAGED}]\nProposalId: {STAGED}\nProposedBy: test-proposer\nType: edit\nTargetBlock: {LIVE}\nRisk: low\n"
        "Evidence:\n- seed\nRollback: restore_snapshot\n"
    )
    body = head + "Ops:\n" + "".join(ops) + f"FilesTouched:\n- {DECISIONS}\nStatus: staged\n"
    print_ = compute_fingerprint(parse_blocks(body)[0])
    path = str(ws / "intelligence" / "proposed" / "EDITS_PROPOSED.md")
    with write_lock(path):
        append_text(path, body + f"Fingerprint: {print_}\n")


def _set_status(target: str, status: str) -> str:
    return f"- op: set_status\n  file: {DECISIONS}\n  target: {target}\n  status: {status}\n"


def _apply(ws: Path) -> Any:
    from mind_mem.apply_engine import apply_proposal

    return apply_proposal(str(ws), STAGED)


@pytest.fixture
def checks_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """The twins hold findings for the validator on purpose, and an apply runs only on a workspace with none."""
    monkeypatch.setattr("mind_mem.apply_engine.check_preconditions", lambda _ws: (True, ["validate: PASS"]))


@pytest.mark.usefixtures("checks_pass")
def test_an_op_that_fails_leaves_the_records_of_a_sealed_file_as_they_were(twins: tuple[Path, Path]) -> None:  # noqa: F811
    answers = {}
    for ws in twins:
        _stage(ws, _set_status(LIVE, "revoked"), _set_status("D-20990101-404", "revoked"))
        before = _records(str(ws))
        ok, said = _apply(ws)
        answers[ws] = (ok, "Op 1 failed" in said, _records(str(ws)) == before)
    assert answers[twins[0]] == answers[twins[1]] == (False, True, True)
    assert DECISIONS in _sealed_files(twins[0])


@pytest.mark.usefixtures("checks_pass")
def test_the_receipt_of_an_apply_holds_no_line_of_a_sealed_file(twins: tuple[Path, Path]) -> None:  # noqa: F811
    receipts = {}
    for ws in twins:
        _stage(ws, _set_status(TARGET, "revoked"))
        assert _apply(ws)[0], "the apply did not run"
        (receipt,) = ws.glob("intelligence/applied/*/APPLY_RECEIPT.md")
        receipts[ws] = receipt.read_text(encoding="utf-8")
    sealed, plain = twins
    assert "+Status: revoked" in receipts[plain]
    assert "Status: revoked" not in receipts[sealed]
    assert f"({DECISIONS} is sealed: its text is not copied into this plain receipt)" in receipts[sealed]


def test_a_refused_old_write_ahead_entry_is_read_and_put_back_on_a_sealed_file(twins: tuple[Path, Path]) -> None:  # noqa: F811
    import json

    from mind_mem.wal_resolve import wal_resolve, wal_status

    states = {}
    for ws in twins:
        wal = ws / ".mind-mem-wal"
        wal.mkdir(exist_ok=True)
        shutil.copy2(ws / DECISIONS, wal / "e1.bak")
        entry = {"id": "e1", "status": "pending", "target": DECISIONS, "backup": "e1.bak", "replay_refused": "differs"}
        (wal / "e1.json").write_text(json.dumps(entry), encoding="utf-8")
        answer(_op(op="set_status", target=LIVE, status="revoked"), ws)
        (row,) = [r for r in wal_status(str(ws)) if r["entry"] == "e1"]
        want = {r["id"]: r["live"] for r in row["records"]}
        ok, _said = wal_resolve(str(ws), "e1", restore=want)
        states[ws] = (sorted(want), ok, _records(str(ws)))
    sealed, plain = twins
    assert states[plain][:2] == ([LIVE], True)
    assert states[sealed] == states[plain]
    assert DECISIONS in _sealed_files(sealed)


def test_a_file_sealed_while_a_door_changes_it_stays_sealed(twins: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The door holds the rotation lock before it reads, so a seal that comes late is kept and nothing lands plain."""
    from mind_mem import apply_engine
    from mind_mem.encryption import EncryptionManager

    sealed, _plain = twins
    path = sealed / DECISIONS
    manager = EncryptionManager(str(sealed), PASSPHRASE)
    manager.decrypt_file_in_place(str(path))
    read = apply_engine._read_corpus_for_edit

    def read_then_seal(name: str) -> str:
        text = read(name)
        path.write_bytes(manager.encrypt(path.read_bytes()))  # a writer that does not take the lock of the file
        return text

    monkeypatch.setattr(apply_engine, "_read_corpus_for_edit", read_then_seal)
    done, said = _op(op="insert_after_block", target=LIVE, patch=_BLOCK)(str(sealed))[0]
    assert done, said
    assert DECISIONS in _sealed_files(sealed)
    assert _BLOCK.strip().splitlines()[0] in manager.decrypt_file(str(path)).decode("utf-8")


def test_a_delete_of_an_id_whose_prefix_names_no_file_keeps_its_file_sealed(twins: tuple[Path, Path]) -> None:  # noqa: F811
    """The store unseals no file for such an id: the walk finds the block in a sealed file, and takes the locks there."""
    from mind_mem.encryption import EncryptionManager
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    sealed, gone = twins[0], "NOTE-20200101-001"
    path = sealed / "entities" / "notes.md"
    path.write_text(f"[{gone}]\nStatus: active\nStatement: goes\n\n---\n[NOTE-20200101-002]\nStatement: stays\n", encoding="utf-8")
    manager = EncryptionManager(str(sealed), PASSPHRASE)
    manager.encrypt_file(str(path))
    with get_gate(str(sealed)).admit_delete(gone, actor="test", rationale="test"):
        assert get_block_store(str(sealed)).delete_block(gone) is True
    assert "entities/notes.md" in _sealed_files(sealed)
    text = manager.decrypt_file(str(path)).decode("utf-8")
    assert gone not in text and "NOTE-20200101-002" in text


def test_a_sealed_file_is_not_written_under_its_file_lock_alone(twins: tuple[Path, Path]) -> None:  # noqa: F811
    from mind_mem.block_store import _atomic_write
    from mind_mem.key_check import WorkspaceKeyError
    from mind_mem.mind_filelock import FileLock

    path = twins[0] / DECISIONS
    before = path.read_bytes()
    with FileLock(str(path)), pytest.raises(WorkspaceKeyError, match="nothing was written"):
        _atomic_write(str(path), "another text\n")
    assert path.read_bytes() == before


@pytest.mark.parametrize("door", [name for name in DOORS if name != "review preview"])  # the preview changes a copy only
def test_the_rotation_lock_is_taken_before_the_first_lock_of_a_sealed_file(
    day_file: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, door: str
) -> None:
    import os

    from mind_mem.key_check import ROTATION_LOCK
    from mind_mem.mind_filelock import FileLock

    sealed, _plain = day_file
    held: list[str] = []
    rotations: list[str] = []
    wrong: list[tuple[str, str]] = []
    acquire, release = FileLock.acquire, FileLock.release

    def name(lock: FileLock) -> str:
        return os.path.basename(lock.path)

    def note(lock: FileLock) -> None:
        if name(lock) == ROTATION_LOCK:
            wrong.extend((name(lock), other) for other in held if other.endswith(".md"))
            rotations.append(ROTATION_LOCK)
        acquire(lock)
        held.append(name(lock))

    def drop(lock: FileLock) -> None:
        release(lock)
        if name(lock) in held:
            held.remove(name(lock))

    monkeypatch.setattr(FileLock, "acquire", note)
    monkeypatch.setattr(FileLock, "release", drop)
    answer(DOORS[door][0], sealed)
    assert wrong == []
    assert rotations, "the door took no rotation lock: it sealed nothing"
