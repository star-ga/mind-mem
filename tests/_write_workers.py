# Copyright 2026 STARGA, Inc.
"""Top-level worker functions for the governed-write concurrency tests.

They live in an importable module (not in a test file) so a ``spawn`` process
pool can import them: each worker is a fresh interpreter with no state shared
with the parent, which is what a second client or a second host looks like.
"""

from __future__ import annotations

from typing import Any


def _unlink_temp(temp: str) -> None:
    """Remove the worker's temp name. On Windows another process may hold the linked file open without
    share-delete for a moment (WinError 32): retry a bounded number of times, then raise."""
    import os
    import time

    for attempt in range(50):
        try:
            os.unlink(temp)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 49:
                raise
            time.sleep(0.02)


def signal_text(tag: str) -> str:
    return f"We decided that case {tag} keeps its own record of the decision."


def _signal(text: str) -> dict[str, Any]:
    return {
        "line": 1,
        "type": "decision",
        "text": text,
        "pattern": ".*",
        "confidence": "high",
        "priority": "P1",
        "structure": {"tags": ["t"]},
    }


def land_signals_worker(args: tuple[str, str, int, str]) -> list[tuple[str, int]]:
    """``(workspace, writer tag, writes, date)`` -> ``[(text, landed)]`` for each write."""
    from mind_mem.capture import land_signals

    workspace, tag, writes, date = args
    out: list[tuple[str, int]] = []
    for i in range(writes):
        text = signal_text(f"{tag}-{i}")
        out.append((text, len(land_signals(workspace, [_signal(text)], date).landed)))
    return out


def contradiction_worker(args: tuple[str, str, int]) -> int:
    from mind_mem import intel_scan

    workspace, tag, writes = args
    for i in range(writes):

        def side(s: str, i: int = i) -> dict[str, Any]:
            return {"sig": {"id": f"S-{tag}-{i}-{s}", "domain": "d", "modality": "must"}, "decision": f"D-{tag}-{i}-{s}"}

        found = {"severity": "high", "reason": f"contradiction {tag} {i}", "sig1": side("a"), "sig2": side("b")}
        intel_scan.write_contradictions([found], workspace, intel_scan.IntelReport())
    return writes


def proposal_worker(args: tuple[str, int, int]) -> int:
    from mind_mem import intel_scan

    workspace, wid, writes = args
    made = 0
    for i in range(writes):
        drift = [{"signal": "dead_decisions", "evidence": [f"D-20990101-{wid}{i:02d}"]}]
        made += intel_scan.generate_proposals([], drift, workspace, {}, intel_scan.IntelReport())
    return made


def summary_worker(args: tuple[str, str, int]) -> list[str | None]:
    """``(workspace, writer tag, writes)`` -> the session id each ``write_summary`` returned.

    The worker creates a transcript whole, in one step: it writes the bytes to
    a temp file in the same folder and links the temp file to the transcript
    path. ``os.link`` refuses a path that exists, so a reader never sees an
    empty or partial transcript, and the worker never opens a transcript for
    writing or replaces one. Only FileExistsError is ignored.
    """
    import os
    import tempfile

    from mind_mem.session_summarizer import write_summary

    workspace, tag, writes = args
    out: list[str | None] = []
    for i in range(writes):
        path = os.path.join(workspace, "transcripts", f"t-{tag}-{i}.jsonl")
        fd, temp = tempfile.mkstemp(suffix=".tmp", dir=os.path.dirname(path))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(summary_transcript_bytes(tag, i))
            try:
                os.link(temp, path)
            except FileExistsError:
                pass
        finally:
            _unlink_temp(temp)
        messages = [
            {"role": "user", "content": f"We decided to ship build {tag}-{i} on friday."},
            {"role": "assistant", "content": f"OK, build {tag}-{i} ships friday; task: write notes {tag}-{i}."},
            {"role": "user", "content": f"Also decide the {tag}-{i} rollout plan."},
        ]
        out.append(write_summary(workspace, path, messages))
    return out


def summary_transcript_bytes(tag: str, i: int) -> bytes:
    """The bytes ``summary_worker`` writes to the transcript it creates."""
    return f"transcript {tag} {i}\n".encode()


def apply_worker(args: tuple[str, str, Any]) -> tuple[str, bool, str]:
    """``(workspace, proposal id, barrier)`` -> ``(workspace, ok, message)`` of one apply started at the barrier."""
    import contextlib
    import io
    import os

    os.environ["MIND_MEM_SCOPE"] = "admin"
    from mind_mem.apply_engine import apply_proposal

    workspace, proposal_id, barrier = args
    barrier.wait()
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_proposal(workspace, proposal_id)
    return workspace, ok, message


def entity_merge_worker(args: tuple[str, str, Any]) -> tuple[str, str, str]:
    """``(graph path, rationale, barrier)`` -> ``(outcome, rationale stored, error)`` of one merge proposal of winner/loser."""
    from mind_mem.edge_proposal_claim import stage_entity_merge
    from mind_mem.knowledge_graph import EntityMergeError, KnowledgeGraph

    path, rationale, barrier = args
    kg = KnowledgeGraph(path)
    try:
        barrier.wait()
        proposal, duplicate = stage_entity_merge(kg, "winner", "loser", rationale, {})
        return ("duplicate" if duplicate else "created"), proposal.rationale, ""
    except EntityMergeError as exc:
        return "refused", "", str(exc)
    finally:
        kg.close()


def warm_worker() -> bool:
    """Import the store and the gate once, so the first door write of a test starts at once."""
    import mind_mem.governance_gate  # noqa: F401
    import mind_mem.storage  # noqa: F401

    return True


def other_writer_worker(args: tuple[str, dict[str, Any]]) -> None:
    """``(workspace, block)``: write *block* from a second process, under its own admission (another door)."""
    import os

    os.environ["MIND_MEM_SCOPE"] = "admin"
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    workspace, block = args
    with get_gate(workspace).admit_proposal(proposal_id="OTHER", content="[]", actor="other-writer"):
        get_block_store(workspace).write_block(block)


def inbox_drop_worker(args: tuple[str, str, Any]) -> str:
    """``(workspace, file, barrier)`` -> the id ``ingest_text_file`` returned, all workers in one frozen second."""
    import datetime as dt
    from unittest import mock

    from mind_mem import inbox

    class Frozen(dt.datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return dt.datetime(2026, 12, 4, 12, 0, 0, tzinfo=tz or dt.timezone.utc)

    workspace, path, barrier = args
    barrier.wait()
    with mock.patch.object(inbox, "datetime", Frozen):
        return str(inbox.ingest_text_file(workspace, path))


def other_delete_worker(args: tuple[str, ...]) -> bool:
    """``(workspace, block id[, marks])``: delete the record from a second process, under its own delete admission.

    With *marks*, the file ``marks/deleting`` says the worker is about to call ``delete_block`` (its admission is open).
    """
    import os

    os.environ["MIND_MEM_SCOPE"] = "admin"
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    workspace, block_id, *marks = args
    with get_gate(workspace).admit_delete(block_id, rationale="removed by another door during the apply", actor="other-writer"):
        store = get_block_store(workspace)
        if marks:
            open(os.path.join(marks[0], "deleting"), "w", encoding="utf-8").close()
        return bool(store.delete_block(block_id))


def other_cas_worker(args: tuple[str, str, str]) -> str:
    """``(workspace, block id, rationale)``: read, then rewrite the record only if unchanged, from a second process.

    Returns ``"ok"`` or ``"stale"`` (the store refused the write: the record changed after the read).
    """
    import os

    os.environ["MIND_MEM_SCOPE"] = "admin"
    from mind_mem.block_cas import StaleBlockError, read_for_write, write_unchanged
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    workspace, block_id, rationale = args
    store = get_block_store(workspace)
    block, seen = read_for_write(store, block_id)
    try:
        with get_gate(workspace).admit_proposal(proposal_id="OTHER-CAS", content="[]", actor="other-door"):
            write_unchanged(store, {**block, "Rationale": rationale}, seen)
    except StaleBlockError:
        return "stale"
    return "ok"


def signal_door_worker(args: tuple[str, str, str, bool]) -> str:
    """``(workspace, signal id, marker folder, pause)``: write one signal record from a second process; ``"ok"`` or the error.

    With *pause* the door holds the file lock of ``intelligence/SIGNALS.md``,
    writes ``<id>.ready`` and lands its write only after ``go`` appears; else
    it writes ``<id>.trying`` just before its write.
    """
    import os
    import time

    os.environ["MIND_MEM_SCOPE"] = "admin"
    from mind_mem import block_store
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    workspace, block_id, marks, pause = args
    real = block_store._atomic_write

    def paused(path: str, text: str, **kw: Any) -> None:
        if path.endswith("SIGNALS.md"):
            open(os.path.join(marks, block_id + ".ready"), "w", encoding="utf-8").close()
            end = time.monotonic() + 60
            while not os.path.exists(os.path.join(marks, "go")) and time.monotonic() < end:
                time.sleep(0.05)
        real(path, text, **kw)

    if pause:
        block_store._atomic_write = paused
    else:
        open(os.path.join(marks, block_id + ".trying"), "w", encoding="utf-8").close()
    block = {"_id": block_id, "Statement": f"signal of door {block_id}", "Date": "2026-12-04", "Status": "pending", "Type": "signal"}
    try:
        with get_gate(workspace).admit_proposal(proposal_id="DOOR-" + block_id, content="[]", actor="door-" + block_id):
            get_block_store(workspace).write_block({**block, "Source": "test", "Sources": ["test"]})
    except Exception as exc:  # the caller asserts on the text
        return repr(exc)
    return "ok"


def cas_after_read_worker(args: tuple[str, str, str, str]) -> str:
    """``(workspace, block id, rationale, marker folder)``: a compare-and-set door that writes ``read`` after its read.

    Returns ``"ok"`` or ``"stale"`` (the store refused the write: the record changed after the read).
    """
    import os

    os.environ["MIND_MEM_SCOPE"] = "admin"
    from mind_mem.block_cas import StaleBlockError, read_for_write, write_unchanged
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    workspace, block_id, rationale, marks = args
    store = get_block_store(workspace)
    block, seen = read_for_write(store, block_id)
    open(os.path.join(marks, "read"), "w", encoding="utf-8").close()
    try:
        with get_gate(workspace).admit_proposal(proposal_id="OTHER-CAS", content="[]", actor="other-door"):
            write_unchanged(store, {**block, "Rationale": rationale}, seen)
    except StaleBlockError:
        return "stale"
    return "ok"


def hold_lock_worker(args: tuple[str, str, float]) -> str:
    """``(path, marker folder, seconds)``: hold ``FileLock(path)``, write ``held``, release on ``go`` or after *seconds*."""
    import os
    import time

    from mind_mem.mind_filelock import FileLock

    path, marks, seconds = args
    with FileLock(path):
        open(os.path.join(marks, "held"), "w", encoding="utf-8").close()
        end = time.monotonic() + seconds
        while not os.path.exists(os.path.join(marks, "go")) and time.monotonic() < end:
            time.sleep(0.05)
    return "released"


def reextract_worker(args: tuple[str, str, str]) -> dict:
    """``(workspace, block id, marker folder)``: re-extract *block id* (a door); write ``read`` after its read, then go on."""
    import os
    import time

    from mind_mem import pipeline_hash

    path, block_id, marks = args
    os.environ["MIND_MEM_SCOPE"] = "admin"
    real = pipeline_hash.stamp_transform_hash
    pipeline_hash.pipeline_dirty_blocks = lambda _ws: [block_id]

    def stamp_after_read(workspace, block):
        open(os.path.join(marks, "read"), "w", encoding="utf-8").close()
        time.sleep(1.0)  # the write that follows waits for the lock the undo window holds
        return real(workspace, block)

    pipeline_hash.stamp_transform_hash = stamp_after_read
    return pipeline_hash.reextract_dirty_blocks(path)
