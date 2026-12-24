# Copyright 2026 STARGA, Inc.
"""The status write of a proposal and the staging of a proposal take one lock; no ``FileLock`` doubles its suffix.

Up to 5.0.3 ``_mark_proposal_status`` took
``FileLock(source_file + ".lock")``, whose lock file is ``<file>.lock.lock``,
while staging takes ``FileLock(source_file)`` (lock file ``<file>.lock``).
The two never excluded each other: a proposal staged while an apply, a
rejection or a rollback wrote a status was replaced by the status write, and
the staging caller had been told its proposal was staged. The rollback
receipt and the deletion journal had the same fault.
"""

from __future__ import annotations

import ast
import os
import threading
from pathlib import Path

from test_apply_rollback_rows import _propose_mode, _seed

from mind_mem import apply_engine
from mind_mem.init_workspace import init

SRC = Path(__file__).resolve().parent.parent / "src" / "mind_mem"


def _workspace(tmp_path, monkeypatch) -> str:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    _propose_mode(path)
    _seed(path, [("D-20261201-001", "The alpha service uses plan 1."), ("D-20261201-002", "The bravo service uses plan 2.")])
    return path


def _stage(path: str, target: str, who: str) -> str:
    return apply_engine.stage_supersede_decision(
        path, target=target, statement=f"The {who} service now uses plan nine.", rationale=f"{who} rationale long enough", tags=["x"]
    )["ProposalId"]


def test_a_proposal_staged_during_a_status_write_is_kept(tmp_path, monkeypatch):
    path = _workspace(tmp_path, monkeypatch)
    first = _stage(path, "D-20261201-001", "alpha")
    source = os.path.realpath(os.path.join(path, apply_engine.SUPERSEDE_PROPOSAL_FILE))
    real_replace, state = os.replace, {}

    def staging_before_the_status_lands(src, dst, *args, **kwargs):
        # The status write is about to replace the file; another agent stages into it now (own thread).
        if os.path.realpath(dst) == source and threading.current_thread() is threading.main_thread() and "thread" not in state:

            def other() -> None:
                state["second"] = _stage(path, "D-20261201-002", "bravo")

            state["thread"] = threading.Thread(target=other)
            state["thread"].start()
            state["thread"].join(1.0)  # with the shared lock the staging waits for the status write
            state["staged_inside_the_status_write"] = not state["thread"].is_alive()
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", staging_before_the_status_lands)
    assert apply_engine._mark_proposal_status(source, first, "rejected", reason="test") is True
    monkeypatch.setattr(os, "replace", real_replace)
    state["thread"].join(30)
    with open(source, encoding="utf-8") as handle:
        text = handle.read()
    assert state.get("second"), state  # the staging call reported success
    assert f"ProposalId: {state['second']}" in text, "a proposal staged during the status write was replaced by it"
    assert state["staged_inside_the_status_write"] is False  # it waited for the status write's lock
    found, _ = apply_engine.find_proposal(path, first)
    assert found is not None and found.get("Status") == "rejected"


def _doubled_suffix(call: ast.Call) -> bool:
    """``FileLock(<x> + ".lock")`` or ``FileLock(f"{x}.lock")``: a lock file named ``<x>.lock.lock``."""
    if not call.args:
        return False
    arg = call.args[0]
    if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Add) and isinstance(arg.right, ast.Constant):
        return str(arg.right.value).endswith(".lock")
    if isinstance(arg, ast.JoinedStr) and arg.values and isinstance(arg.values[-1], ast.Constant):
        return str(arg.values[-1].value).endswith(".lock")
    return False


def test_no_file_lock_in_src_doubles_its_lock_suffix():
    found = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            name = getattr(node.func, "id", getattr(node.func, "attr", "")) if isinstance(node, ast.Call) else ""
            if name == "FileLock" and _doubled_suffix(node):
                found.append(f"{path.relative_to(SRC)}:{node.lineno}")
    assert found == [], f"FileLock appends '.lock' itself; these lock '<file>.lock.lock', which no other writer takes: {found}"


def test_the_control_finds_a_doubled_suffix():
    call = ast.parse('FileLock(source_file + ".lock", timeout=5.0)').body[0].value
    assert _doubled_suffix(call) and not _doubled_suffix(ast.parse("FileLock(source_file)").body[0].value)


def test_a_deletion_journal_append_waits_for_the_journal_lock(tmp_path):
    """``record_deletion`` takes the lock that ``memory_ops.delete_memory_item`` holds on the journal."""
    from mind_mem.deletion_journal import record_deletion
    from mind_mem.mind_filelock import FileLock

    ws = str(tmp_path)
    journal = os.path.join(ws, "memory", "deleted_blocks.jsonl")
    os.makedirs(os.path.dirname(journal))
    held = FileLock(journal)
    held.acquire()
    append = threading.Thread(
        target=record_deletion, args=(ws, "D-20261201-001", "deleted content", os.path.join(ws, "decisions", "DECISIONS.md"))
    )
    append.start()
    try:
        append.join(0.5)
        assert append.is_alive() and not os.path.exists(journal), "the journal append did not wait for the journal lock"
    finally:
        held.release()
    append.join(15)
    with open(journal, encoding="utf-8") as handle:
        assert "D-20261201-001" in handle.read()
