# Copyright 2026 STARGA, Inc.
"""No reply of a delete door holds an absolute path, a stored secret or the text of an error; the local log does.

Each test plants an error whose text holds a server path and a value shaped like an API key at one step of the
erase, and reads the whole reply of every door.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from _erase_doors import CANARY, CLEAR, DER, DOORS, SRC, TSK, assert_no_leak, blk, make, mcp, planted, refuse_write, write

from mind_mem import http_transport
from mind_mem.block_store import MarkdownBlockStore


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = make(tmp_path, monkeypatch)
    write(root, "intelligence/SIGNALS.md", blk("SIG-20260101-001", f"Excerpt: note {CANARY}\n"))
    return root


def _clear(root: str, _block_id: str = SRC) -> tuple[int, dict[str, Any]]:
    return http_transport._handle_clear(root, dict(CLEAR), actor="alice")


EVERY_DOOR = {**DOORS, "clear": _clear}


def _corpus_read(monkeypatch: pytest.MonkeyPatch, root: str) -> None:
    from mind_mem import block_parser

    real = block_parser.parse_file

    def parse_file(path: str, *args: Any, **kwargs: Any) -> Any:
        if str(path).endswith("SIGNALS.md"):
            raise planted(root)
        return real(path, *args, **kwargs)

    def parse_bytes(data: bytes, path: str) -> Any:  # a reader that looked at the bytes first parses them here
        if str(path).endswith("SIGNALS.md"):
            raise planted(root)
        return real_bytes(data, path)

    real_bytes = block_parser.parse_bytes
    monkeypatch.setattr(block_parser, "parse_file", parse_file)
    monkeypatch.setattr(block_parser, "parse_bytes", parse_bytes)


def _edge_read(monkeypatch: pytest.MonkeyPatch, root: str) -> None:
    db = Path(root, ".mind-mem-index", "recall.db")
    db.parent.mkdir(exist_ok=True)
    db.write_bytes(f"not a database {CANARY}".encode() * 60)


def _tombstone_write(monkeypatch: pytest.MonkeyPatch, root: str) -> None:
    refuse_write(monkeypatch, root, TSK)


def _source_delete(monkeypatch: pytest.MonkeyPatch, root: str) -> None:
    def delete_block(self: MarkdownBlockStore, block_id: str) -> bool:
        raise planted(root)

    monkeypatch.setattr(MarkdownBlockStore, "delete_block", delete_block)


def _store_open(monkeypatch: pytest.MonkeyPatch, root: str) -> None:
    def get_block_store(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError(f"cannot open postgresql://ops:{CANARY}@db/{root}")

    monkeypatch.setattr("mind_mem.mcp.tools.memory_ops.get_block_store", get_block_store)  # first: its import binds the real one
    monkeypatch.setattr("mind_mem.storage.get_block_store", get_block_store)


def _gate_refusal(monkeypatch: pytest.MonkeyPatch, root: str) -> None:
    from mind_mem.governance_gate import GovernanceBypassError, GovernanceGate

    def admit(self: GovernanceGate, **_kwargs: Any) -> Any:
        raise GovernanceBypassError(f"the binding of {root} drifted {CANARY}")

    monkeypatch.setattr(GovernanceGate, "admit", admit)


def _legacy_file(monkeypatch: pytest.MonkeyPatch, root: str) -> None:
    Path(root, "decisions", "LEGACY.md").write_bytes(b"[D-20260101-050]\nStatement: a \x97 " + CANARY.encode() + b"\n")


STEPS: dict[str, Callable[[pytest.MonkeyPatch, str], None]] = {
    "corpus-read": _corpus_read,
    "edge-read": _edge_read,
    "tombstone-write": _tombstone_write,
    "source-delete": _source_delete,
    "store-open": _store_open,
    "gate-refusal": _gate_refusal,
    "legacy-file": _legacy_file,
}


@pytest.mark.parametrize("step", sorted(STEPS))
@pytest.mark.parametrize("door", sorted(EVERY_DOOR))
def test_a_failed_erase_names_no_path_and_no_value(ws: str, monkeypatch: pytest.MonkeyPatch, door: str, step: str) -> None:
    STEPS[step](monkeypatch, ws)
    code, body = EVERY_DOOR[door](ws, "D-20260101-060" if step == "legacy-file" else SRC)
    assert code != 200 or body["ok"] is False or (door, step) == ("clear", "tombstone-write"), body  # a clear has no TSK to tombstone
    assert_no_leak(ws, body)


@pytest.mark.parametrize("door", sorted(DOORS))
def test_the_refusal_names_the_step_and_the_log_keeps_the_text(
    ws: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, door: str
) -> None:
    _corpus_read(monkeypatch, ws)
    with caplog.at_level(logging.ERROR):
        _code, body = DOORS[door](ws)
    assert body["detail"] == (
        "refusing the erase: the workspace root cannot be read (PermissionError, see the server log), so its closure is unknown"
    )
    fields = [record.__dict__ for record in caplog.records]
    logged = " ".join(f"{field.get('data', '')} {field.get('error', '')}" for field in fields)
    assert "Permission denied by policy [REDACTED:" in logged and "DECISIONS.md" in logged, "the detail is in no local log record"
    assert CANARY not in logged and ws not in logged, "the log holds a secret or a folder of the server"


@pytest.mark.parametrize("door", sorted(EVERY_DOOR))
def test_a_corpus_file_that_is_not_utf8_is_named_from_the_workspace(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    _legacy_file(monkeypatch, ws)
    _code, body = EVERY_DOOR[door](ws, "D-20260101-060")
    text = json.dumps(body)
    assert "LEGACY.md" in text and "0x97" in text and CANARY not in text and ws not in text, body
    if door != "clear":
        assert (body["file"], body["code"]) == ("decisions/LEGACY.md", "corpus_encoding")


def test_a_corpus_file_outside_the_workspace_is_named_by_its_base_name(tmp_path: Path) -> None:
    from mind_mem.block_store import CorpusEncodingError
    from mind_mem.erase_door import failure_reply

    body = failure_reply(CorpusEncodingError(str(tmp_path / "elsewhere" / "X.md"), "byte 0x97"), str(tmp_path / "ws"))[1]
    assert body["file"] == "X.md"


def test_a_missing_source_file_is_named_from_the_workspace(ws: str) -> None:
    Path(ws, "tasks", "TASKS.md").unlink()
    body = mcp(ws, TSK)[1]
    assert body["error"] == "Source file not found: tasks/TASKS.md"
    assert_no_leak(ws, body)


def test_the_reasons_of_the_refusal_types(ws: str) -> None:
    """The full text goes to the log; the reason and the public text name the cause by its class."""
    from mind_mem.block_store import CorpusEncodingError
    from mind_mem.derivation_closure import ClosureRefused
    from mind_mem.erase_door import public_reason

    cause = planted(ws)
    refused = ClosureRefused(f"refusing the erase: derived block {DER} cannot be tombstoned", "; the source was not removed", cause)
    assert str(refused) == f"refusing the erase: derived block {DER} cannot be tombstoned ({cause}); the source was not removed"
    named = f"derived block {DER} cannot be tombstoned (PermissionError, see the server log)"
    assert (refused.reason, refused.public) == (f"refusing the erase: {named}", f"refusing the erase: {named}; the source was not removed")
    assert public_reason(refused, ws) == named and public_reason(cause, ws) == "PermissionError, see the server log"
    legacy = CorpusEncodingError(str(Path(ws, "decisions", "LEGACY.md")), "byte 0x97 at position 3")
    assert public_reason(legacy, ws) == "decisions/LEGACY.md: byte 0x97 at position 3"
    plain = ClosureRefused("a reason with no colon", "; nothing was removed")
    assert str(plain) == plain.public == "a reason with no colon; nothing was removed"
    assert public_reason(plain, ws) == "a reason with no colon"


@pytest.mark.parametrize("refused", [False, True], ids=["error", "refusal"])
def test_the_expiry_sweep_names_its_failure_by_class(ws: str, monkeypatch: pytest.MonkeyPatch, refused: bool) -> None:
    from mind_mem import compaction
    from mind_mem.governance_gate import GovernanceBypassError
    from mind_mem.mcp.tools.memory_ops import compact

    def fails(*_args: Any, **_kwargs: Any) -> list[str]:
        raise GovernanceBypassError(f"refused in {ws}") if refused else planted(ws)

    for step in ("archive_completed_blocks", "cleanup_snapshots", "compact_signals", "cleanup_daily_logs"):
        monkeypatch.setattr(compaction, step, fails if step == "compact_signals" or not refused else lambda *_a, **_k: [])
    body = json.loads(compact(dry_run=False))
    assert_no_leak(ws, body)
    name = "GovernanceBypassError" if refused else "PermissionError"
    assert body["actions"]["compacted_signals_error"] == [f"signal compaction failed ({name}); the server log holds the cause"], body
