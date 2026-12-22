# Copyright 2026 STARGA, Inc.
"""Each reply of a delete door as a whole, and the log record that holds what the reply leaves out."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from _erase_doors import CLEAR, DER, LATE, SECRET, SRC, TSK, derived, make, mcp, planted, refuse_write, rest, write

from mind_mem import block_cas, http_transport
from mind_mem.block_create import WriteVerificationError
from mind_mem.block_store import CorpusEncodingError, MarkdownBlockStore
from mind_mem.governance_gate import GovernanceBypassError, GovernanceGate

AGAIN = "erase incomplete: the same call again finishes the erase (repair the cause that detail names first, if it stays)"
V = "1.0"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    return make(tmp_path, monkeypatch)


def _raw(block_id: str) -> str:
    from mind_mem.mcp.tools.memory_ops import delete_memory_item

    return delete_memory_item(block_id, "test")


def _failing_delete(monkeypatch: pytest.MonkeyPatch, *errors: tuple[str, Exception]) -> None:
    real, failing = MarkdownBlockStore.delete_block, dict(errors)

    def delete_block(self: MarkdownBlockStore, block_id: str) -> bool:
        if block_id in failing:
            raise failing[block_id]
        return real(self, block_id)

    monkeypatch.setattr(MarkdownBlockStore, "delete_block", delete_block)


def _record(caplog: pytest.LogCaptureFixture, event: str) -> dict[str, Any]:
    found = [record.__dict__ for record in caplog.records if record.getMessage() == event]
    assert len(found) == 1, [record.getMessage() for record in caplog.records]
    return found[0]


def test_the_mcp_replies(ws: str, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        done = _raw(DER)
    body = json.loads(done)
    assert done == json.dumps(body, indent=2), "a success reply keeps its two-space form"
    assert body == {"_schema_version": V, "status": "deleted", "block_id": DER, "file": "DECISIONS.md", "lines_removed": 7} | {
        "admission": body["admission"]
    }
    assert _record(caplog, "mcp_delete_memory_item")["data"] == {"block_id": DER, "admission": body["admission"], "file": "DECISIONS.md"}
    missing = {"_schema_version": V, "error": f"Block {DER} not found in DECISIONS.md", "block_id": DER}
    assert _raw(DER) == json.dumps(missing, indent=2)
    Path(ws, "tasks", "TASKS.md").unlink()
    assert mcp(ws, TSK)[1] == {"_schema_version": V, "error": "Source file not found: tasks/TASKS.md", "block_id": TSK}


def test_the_chain_names_the_file_of_an_mcp_delete(ws: str) -> None:
    assert mcp(ws)[0] == 200
    rows = [json.loads(line) for line in Path(ws, "memory", "evidence_chain.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {row["target_file"].replace("\\", "/") for row in rows} == {"decisions/DECISIONS.md"}


def test_the_finishing_reply_of_the_mcp_door(ws: str) -> None:
    write(ws, "decisions/DECISIONS.md", derived(DER))  # an earlier call removed the source and stopped there
    body = mcp(ws)[1]
    assert body == {"_schema_version": V, "status": "deleted", "block_id": SRC, "file": "DECISIONS.md", "lines_removed": 0} | {
        "admission": body["admission"],
        "source_removed": True,
        "tombstoned": [DER, TSK],
        "still_live": [],
    }


def test_the_refusals_of_both_doors(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    refuse_write(monkeypatch, ws, DER)
    detail = f"refusing the erase: derived block {DER} in the workspace root cannot be tombstoned (PermissionError, see the server log)"
    detail += "; the source was not removed"
    assert rest(ws) == (403, {"error": "delete refused by governance", "detail": detail, "id": SRC})
    assert mcp(ws)[1] == {"_schema_version": V, "error": "Delete refused by governance.", "detail": detail, "block_id": SRC}
    monkeypatch.setattr(GovernanceGate, "admit", lambda *_a, **_k: (_ for _ in ()).throw(GovernanceBypassError(f"drift in {ws}")))
    named = "GovernanceBypassError, see the server log"
    assert rest(ws) == (403, {"error": "delete refused by governance", "detail": named, "id": SRC})
    monkeypatch.undo()


def test_the_partial_and_failed_replies_of_both_doors(ws: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    _failing_delete(monkeypatch, (SRC, planted(ws)))
    state = {"source_removed": False, "tombstoned": [DER, TSK], "still_live": [], "verified": True}
    detail = "PermissionError, see the server log"
    with caplog.at_level(logging.ERROR):
        assert rest(ws) == (409, {"error": AGAIN, "detail": detail, "erase_incomplete": state, "id": SRC})
    logged = _record(caplog, "delete_memory_failed")
    assert (logged["block_id"], logged["status"], logged["exc_info"]) == (SRC, 409, False) or logged["exc_info"] is None
    assert logged["error"] == f"the erase stopped after its first write: {detail}"
    write(ws, "decisions/DECISIONS.md", derived(SRC, "D-20260101-900"))  # nothing is derived from it now
    write(ws, "tasks/TASKS.md", "")
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        assert mcp(ws)[1] == {"_schema_version": V, "error": "internal block store error", "block_id": SRC}
        assert rest(ws) == (500, {"error": "internal block store error", "id": SRC})
    logged = _record(caplog, "delete_memory_failed")
    assert SECRET in logged["error"] and logged["status"] == 500 and logged["exc_info"], "the traceback is in the server log"
    data = _record(caplog, "mcp_delete_memory_item_failed")["data"]
    assert data == {"block_id": SRC, "error": str(planted(ws)), "cause": ""}


def test_the_mcp_log_holds_the_cause_of_a_partial_erase(ws: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    _failing_delete(monkeypatch, (SRC, planted(ws)))
    with caplog.at_level(logging.ERROR):
        assert mcp(ws)[1]["error"] == AGAIN
    data = _record(caplog, "mcp_delete_memory_item_failed")["data"]
    assert data["cause"] == str(planted(ws)) and data["block_id"] == SRC and SECRET not in data["error"]


def test_the_encoding_and_read_back_replies(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    write(ws, "decisions/DECISIONS.md", derived(SRC, "D-20260101-900"))
    write(ws, "tasks/TASKS.md", "")
    legacy = CorpusEncodingError(str(Path(ws, "decisions", "LEGACY.md")), "byte 0x97 at position 3")
    _failing_delete(monkeypatch, (SRC, legacy))
    body = {"error": "corpus file is not valid UTF-8", "code": "corpus_encoding", "detail": "byte 0x97 at position 3"}
    assert rest(ws) == (500, {**body, "file": "decisions/LEGACY.md", "id": SRC})
    _failing_delete(monkeypatch, (SRC, WriteVerificationError(f"still there {SECRET}")))
    dropped = "the store reported a delete, and the block is still in the store: nothing was removed"
    assert rest(ws) == (500, {"error": dropped, "id": SRC})
    assert http_transport._handle_clear(ws, dict(CLEAR), actor="alice") == (500, {"error": dropped, "removed": []})


def test_the_whole_reply_of_a_clear_that_kept_blocks(ws: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    ids = [SRC, DER, LATE, "D-20260101-005", "D-20260101-006", "D-20260101-007", TSK]
    write(ws, "decisions/DECISIONS.md", "".join(derived(bid, "D-20260101-900") for bid in ids[:-1]))
    write(ws, "tasks/TASKS.md", derived(TSK, "D-20260101-900"))
    legacy = [CorpusEncodingError(str(Path(ws, "decisions", f"L{n}.md")), f"byte {n}") for n in (1, 2)]
    _failing_delete(monkeypatch, ("D-20260101-006", legacy[0]), (DER, legacy[1]), (TSK, planted(ws)), (LATE, planted(ws)))
    real = block_cas.door_read
    stale = {SRC, "D-20260101-005"}
    monkeypatch.setattr(block_cas, "door_read", lambda store, bid: "0" * 32 if bid in stale else real(store, bid))
    with caplog.at_level(logging.WARNING):
        code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert (code, body) == (
        200,
        {
            "ok": False,
            "deleted": 1,
            "rationale": CLEAR["rationale"],
            "admission": body["admission"],
            "refused": sorted(stale),
            "failed": [LATE, TSK],
            "undecodable": [
                {"id": DER, "file": "L2.md", "detail": "byte 2"},
                {"id": "D-20260101-006", "file": "L1.md", "detail": "byte 1"},
            ],
        },
    )
    skipped = [record.__dict__ for record in caplog.records if record.getMessage() == "clear_block_skip"]
    assert {record["block_id"] for record in skipped} == {LATE, TSK} and all(SECRET in record["error"] for record in skipped)


def test_a_refused_clear_and_its_log(ws: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    refuse_write(monkeypatch, ws, LATE)
    write(ws, "shared/decisions/DECISIONS.md", derived(LATE))
    with caplog.at_level(logging.ERROR):
        code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    detail = f"refusing the erase: derived block {LATE} in shared cannot be tombstoned (PermissionError, see the server log)"
    assert (code, body) == (
        403,
        {"error": "clear refused by governance", "detail": f"{detail}; the source was not removed", "removed": []},
    )
    logged = _record(caplog, "clear_failed")
    assert SECRET in logged["error"] and logged["exc_info"]


def test_every_failed_step_of_a_compaction_is_named(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import compaction
    from mind_mem.mcp.tools.memory_ops import compact

    errors = {
        "archive_completed_blocks": OSError,
        "cleanup_snapshots": ValueError,
        "compact_signals": ValueError,
        "cleanup_daily_logs": OSError,
    }
    for step, error in errors.items():
        monkeypatch.setattr(compaction, step, lambda *_a, error=error, **_k: (_ for _ in ()).throw(error(f"in {ws}")))
    actions = json.loads(compact(dry_run=False))["actions"]
    assert actions == {
        "archived_blocks_error": ["OSError, see the server log"],
        "cleaned_snapshots_error": ["ValueError, see the server log"],
        "compacted_signals_error": ["ValueError, see the server log"],
        "archived_logs_error": ["OSError, see the server log"],
    }
