# Copyright 2026 STARGA, Inc.
"""An append to a file that may be sealed opens it with its key and writes it back whole, sealed.

A failed apply whose undo was pending, a seal of the workspace, then ``mm apply-undo``: the undo wrote plain lines after
the sealed bytes of ``APPLY_RECEIPT.md`` and said "done", and no passphrase opened the receipt any more. The last test
names every append of the package: one that is not in its list fails until somebody says why its file is never sealed.
"""

from __future__ import annotations

import ast
import multiprocessing
import os
from pathlib import Path

import pytest
from _write_workers import hold_lock_worker
from test_apply_rollback_rows import _apply, _stage, folders  # noqa: F401  (a fixture)
from test_failed_apply_keeps_later_writes import _post_check_fails_after
from test_failed_apply_window_doors import TARGET, _wait_for
from test_sealed_proposal_append import GOOD

import mind_mem
from mind_mem import apply_engine, mm_cli, record_undo, undo_journal
from mind_mem.block_store import BlockStoreError
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import EncryptionManager, has_magic
from mind_mem.sealed_text import text_of

RECEIPT = "APPLY_RECEIPT.md"
PLAIN_UPDATE = "PostChecks:\n- one\n- two\nDelta:\n- added: 1\nDIFF:\n  -old\n  +new\nResult: applied\n"


@pytest.fixture
def pending(folders, tmp_path, monkeypatch) -> tuple[str, str, str]:  # noqa: F811
    """A workspace, its snapshot and its proposal: the apply failed, and its undo could not take its locks."""
    ws, marks = folders[0], str(tmp_path / "marks")
    os.makedirs(marks)
    monkeypatch.setattr(record_undo, "UNDO_LOCK_WAIT", 0.3)
    proposal_id, _new = _stage(ws, TARGET, "alpha")
    decisions = os.path.realpath(os.path.join(ws, "decisions", "DECISIONS.md"))
    holder = multiprocessing.get_context("spawn").Process(target=hold_lock_worker, args=((decisions, marks, 30.0),))

    def hold() -> None:
        holder.start()
        _wait_for(os.path.join(marks, "held"))

    with pytest.MonkeyPatch.context() as patch:
        _post_check_fails_after(patch, hold)
        ok, message = _apply(ws, proposal_id)
    Path(marks, "go").write_text("", encoding="utf-8")
    holder.join(60)
    assert not ok and "undo did NOT run" in message, message
    snap = os.listdir(os.path.join(ws, "intelligence", "applied"))
    assert len(snap) == 1
    return ws, os.path.join(ws, "intelligence", "applied", snap[0]), proposal_id


def _seal_all(ws: str, monkeypatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    got = encrypt_workspace(ws)
    assert got["failed"] == 0 and got["encrypted"] > 5, got


def _status(ws: str, proposal_id: str) -> str:
    return str((apply_engine.find_proposal(ws, proposal_id, sealed=True)[0] or {}).get("Status"))


def _every_sealed_file_opens(ws: str) -> int:
    manager, count = EncryptionManager(ws, GOOD), 0
    for path in Path(ws).rglob("*.md"):
        if has_magic(path.read_bytes()[:6]):
            manager.decrypt_file(str(path))  # raises when it does not open
            count += 1
    return count


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_an_undo_after_the_seal_keeps_the_receipt_open(pending, monkeypatch, capsys) -> None:
    ws, snap_dir, proposal_id = pending
    _seal_all(ws, monkeypatch)
    sealed = _every_sealed_file_opens(ws)
    assert mm_cli.main(["apply-undo", ws, os.path.basename(snap_dir)]) in (0, None), capsys.readouterr()
    receipt = os.path.join(snap_dir, RECEIPT)
    assert has_magic(Path(receipt).read_bytes()[:6]) and _every_sealed_file_opens(ws) == sealed
    assert "UNDO COMPLETED" in text_of(receipt) and apply_engine._receipt_result(receipt) == "rolled_back"
    assert _status(ws, proposal_id) == "rolled_back"
    assert "not written" not in capsys.readouterr().out


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_an_undo_with_no_key_refuses_and_stays_pending(pending, monkeypatch, capsys) -> None:
    ws, snap_dir, _pid = pending
    _seal_all(ws, monkeypatch)
    before = Path(snap_dir, RECEIPT).read_bytes()
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    try:
        code = mm_cli.main(["apply-undo", ws, os.path.basename(snap_dir)])
    except (SystemExit, BlockStoreError) as exc:
        code = getattr(exc, "code", 1)
    assert code not in (0, None), capsys.readouterr()
    assert Path(snap_dir, RECEIPT).read_bytes() == before
    assert undo_journal.pending(ws), "the undo reads as done"


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_a_rollback_after_the_seal_keeps_the_receipt_open(folders, monkeypatch) -> None:  # noqa: F811
    ws = folders[0]
    proposal_id, _new = _stage(ws, TARGET, "alpha")
    ok, message = _apply(ws, proposal_id)
    assert ok, message
    snap = os.listdir(os.path.join(ws, "intelligence", "applied"))[0]
    _seal_all(ws, monkeypatch)
    assert apply_engine.rollback(ws, snap, reason="the plan was wrong\nand late")
    receipt = os.path.join(ws, "intelligence", "applied", snap, RECEIPT)
    assert has_magic(Path(receipt).read_bytes()[:6])
    assert text_of(receipt).endswith("Result: rolled_back\nReason: the plan was wrong\n  and late\n")
    assert _status(ws, proposal_id) == "rolled_back"


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_an_undo_says_when_the_status_of_its_proposal_is_not_written(pending, monkeypatch, capsys) -> None:
    from mind_mem import proposal_status

    ws, snap_dir, _pid = pending
    monkeypatch.setattr(proposal_status, "_mark_proposal_status", lambda *_a, **_k: False)
    mm_cli.main(["apply-undo", ws, os.path.basename(snap_dir)])
    assert "the status of its proposal is not written" in capsys.readouterr().out


def test_a_sealed_day_summary_takes_the_next_session(tmp_path: Path, monkeypatch) -> None:
    from mind_mem.init_workspace import init
    from mind_mem.session_summarizer import write_summary

    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    init(ws)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    talk = [{"role": "user", "content": f"we decided to use plan {n} for the plank service"} for n in range(6)]
    first = write_summary(ws, "one.jsonl", talk, transcript_hash="0123456789abcdef")
    day = next(Path(ws, "summaries", "daily").glob("*.md"))
    EncryptionManager(ws, GOOD).encrypt_file(str(day))
    second = write_summary(ws, "two.jsonl", talk, transcript_hash="fedcba9876543210")
    assert first and second and first != second
    assert has_magic(day.read_bytes()[:6]) and first in text_of(str(day)) and second in text_of(str(day))


def _sealed_twin(tmp_path: Path, monkeypatch, rel: str, text: str) -> tuple[Path, Path]:
    """Two workspaces with the file *rel* that holds *text*: one plain, one sealed."""
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    out = []
    for side in ("plain", "sealed"):
        path = tmp_path / side / rel
        path.parent.mkdir(parents=True)
        (tmp_path / side / "mind-mem.json").write_text("{}", encoding="utf-8")
        path.write_bytes(text.encode())
        out.append(path)
    EncryptionManager(str(tmp_path / "sealed"), GOOD).encrypt_file(str(out[1]))
    return out[0], out[1]


def test_a_receipt_update_is_the_same_text_plain_and_sealed(tmp_path: Path, monkeypatch) -> None:
    rel = f"intelligence/applied/20260101-000000/{RECEIPT}"
    plain, sealed = _sealed_twin(tmp_path, monkeypatch, rel, "[AR-1]\nResult: in_progress\n")
    for snap in (plain.parent, sealed.parent):
        (snap / "decisions").mkdir()  # a snapshot holds corpus folders, and is not a workspace with keys of its own
    for path in (plain, sealed):
        apply_engine.update_receipt(str(path), ["one", "two"], {"added": 1}, "applied", "-old\n+new")
    assert plain.read_bytes() == b"[AR-1]\nResult: in_progress\n" + PLAIN_UPDATE.encode().replace(b"\n", os.linesep.encode())
    assert has_magic(sealed.read_bytes()[:6]) and text_of(str(sealed)) == text_of(str(plain))
    assert not (sealed.parent / ".mind-mem-keys").exists()


def test_the_shared_ledger_keeps_its_seal(tmp_path: Path, monkeypatch) -> None:
    from mind_mem.namespaces import SharedLedger

    plain, sealed = _sealed_twin(tmp_path, monkeypatch, "shared/intelligence/LEDGER.md", "# Ledger\n")
    fact = {"text": "the plank is red", "source_block": "D-20260101-001"}
    for path in (plain, sealed):
        ledger = SharedLedger(str(path.parents[2]))
        assert ledger.append_fact(fact, "a1") and not ledger.append_fact(fact, "a1")
    lines = [line for line in text_of(str(plain)).split("\n") if not line.startswith(("[FACT-", "Date:"))]
    assert lines == [
        "# Ledger", "", "Source: a1", "Confidence: medium", "Type: observation", "Text: the plank is red",
        "SourceBlock: D-20260101-001", "Status: pending-review", "", "---", "",
    ]  # fmt: skip
    assert has_magic(sealed.read_bytes()[:6])
    opened = EncryptionManager(str(sealed.parents[2]), GOOD).decrypt_file(str(sealed)).decode().replace("\r\n", "\n")
    assert [line for line in opened.split("\n") if not line.startswith(("[FACT-", "Date:"))] == lines


#: Each append in text or byte mode of the package, and why its file never carries a seal (``encrypt_file`` and
#: ``encrypt_workspace`` take ``.md`` files of the corpus only).
APPENDS = {
    ("sealed_text.py", "append_text"): "the seam: only on a file that is plain",
    ("proposal_sink.py", "stage_proposal_block"): "only on a proposal file that is plain; a sealed one is written back whole",
    ("file_share.py", "open_append"): "the opener, no writer of its own",
    ("sealed_index.py", "store_count"): "a marker file that stays empty",
    ("audit_chain.py", "append"): "a ledger, JSON lines",
    ("deletion_journal.py", "record_deletion"): "the deletion journal, JSON lines",
    ("file_share.py", "append_whole"): "the evidence ledger, JSON lines",
    ("ingestion_pipeline.py", "append"): "the event log, JSON lines",
    ("interaction_signals.py", "observe"): "the signal log, JSON lines",
    ("ledger_anchor.py", "record"): "a ledger, JSON lines",
    ("mcp/tools/encryption.py", "_append_decrypt_audit"): "the audit trail of decrypt_file, JSON lines",
    ("online_trainer.py", "run_harvest_job"): "the training queue, JSON lines",
    ("served_ledger.py", "_write_row"): "a ledger, JSON lines",
    ("undo_journal.py", "_append"): "the undo journal, JSON lines",
}


def _appends() -> set[tuple[str, str]]:
    root, found = Path(mind_mem.__file__).parent, set()
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for function in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            for call in [n for n in ast.walk(function) if isinstance(n, ast.Call)]:
                name = getattr(call.func, "attr", getattr(call.func, "id", ""))
                modes = [a for a in [*call.args[:2], *(k.value for k in call.keywords if k.arg == "mode")] if isinstance(a, ast.Constant)]
                if "open" in name and any(isinstance(m.value, str) and m.value in {"a", "ab", "at", "a+", "a+b", "ab+"} for m in modes):
                    found.add((path.relative_to(root).as_posix(), function.name))
    return found


def test_every_append_of_the_package_is_named() -> None:
    assert _appends() == set(APPENDS)
