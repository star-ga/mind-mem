# Copyright 2026 STARGA, Inc.
"""What the local log of a delete door holds: the error and every error behind it, with no secret and no folder of the server."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from _erase_doors import CANARY, CLEAR, DOORS, SRC, blk, make, write

from mind_mem import erase_log, http_transport
from mind_mem.block_store import MarkdownBlockStore
from mind_mem.erase_log import logged_cause, logged_trace
from mind_mem.path_redact import redact_host_paths

DSN = "postgresql://writer:" + "hunter2hunter2" + "@db.internal:5432/memory"
EVERY_DOOR = {**DOORS, "clear": lambda ws: http_transport._handle_clear(ws, dict(CLEAR), actor="alice")}


def _raised(ws: str, *, cut: bool = False) -> Exception:
    """An error raised from one that was raised while a third was handled, each with a path and a secret."""
    try:
        try:
            try:
                raise PermissionError(13, f"no entry {CANARY}", f"{ws}/tasks/TASKS.md")
            except OSError as first:
                raise ValueError(f"cannot connect to {DSN}") from (None if cut else first)
        except ValueError:
            raise KeyError(f"no row in {ws}/memory")  # noqa: B904 - the implicit context is what is read here
    except KeyError as last:
        return last


def test_the_fields_name_each_error_of_the_chain_in_its_order(tmp_path: Path) -> None:
    ws = str(tmp_path / "ws")
    fields = logged_cause(_raised(ws), ws)
    assert fields["error"] == "KeyError: 'no row in memory'"
    second, third = fields["cause"].split(" <- ")
    assert second.startswith("ValueError: cannot connect to ") and third.startswith("PermissionError: [Errno 13] no entry [REDACTED:")
    assert third.endswith("'tasks/TASKS.md'")
    assert not any(hidden in str(fields) for hidden in (ws, CANARY, "hunter2"))


def test_a_cut_chain_and_a_chain_that_returns_to_its_start_end(tmp_path: Path) -> None:
    ws = str(tmp_path / "ws")
    assert " <- " not in logged_cause(_raised(ws, cut=True), ws)["cause"], "an error raised from None hides the one before it"
    first, second = ValueError("one"), ValueError("two")
    first.__cause__, second.__cause__ = second, first
    assert logged_cause(first, ws) == {"error": "ValueError: one", "cause": "ValueError: two"}
    assert logged_cause(ValueError("alone"), ws) == {"error": "ValueError: alone", "cause": ""}


def test_the_trace_has_the_frames_and_the_redacted_texts(tmp_path: Path) -> None:
    ws = str(tmp_path / "ws")
    record = logging.LogRecord("t", logging.ERROR, "", 0, "event", (), None)
    twin = logged_trace(_raised(ws), ws)
    record.exc_info = (type(twin), twin, twin.__traceback__)
    text = logging.Formatter().format(record)
    assert text.count("Traceback (most recent call last)") == 3 and text.count("in _raised") == 3, text
    order = [text.index(word) for word in ("PermissionError: [Errno 13]", "ValueError: cannot connect", "KeyError: 'no row in memory'")]
    assert order == sorted(order)
    assert not any(hidden in text for hidden in (ws, CANARY, "hunter2")), text


def test_a_path_that_an_error_quotes_with_its_backslashes_doubled_is_relative_too() -> None:
    ws = "C:\\srv\\private\\ws"
    text = str(PermissionError(13, "Permission denied", ws + "\\tasks\\TASKS.md"))
    assert "private" in text and "private" not in redact_host_paths(text, workspace=ws)
    assert redact_host_paths(f"in {ws}\\tasks", workspace=ws) == "in .\\tasks"


@pytest.mark.parametrize("door", sorted(EVERY_DOOR))
def test_no_log_line_of_a_door_holds_a_secret_or_a_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, door: str
) -> None:
    ws = make(tmp_path, monkeypatch)
    write(ws, "decisions/DECISIONS.md", blk(SRC))
    write(ws, "tasks/TASKS.md", "")
    error = _raised(ws)

    def fails(_store: MarkdownBlockStore, _block_id: str) -> bool:
        raise error

    monkeypatch.setattr(MarkdownBlockStore, "delete_block", fails)
    with caplog.at_level(logging.INFO):
        _code, body = EVERY_DOOR[door](ws)
    lines = [logging.Formatter().format(record) + json.dumps(record.__dict__, default=str) for record in caplog.records]
    assert any("cannot connect to " in line and "no entry [REDACTED:" in line for line in lines), "the log lost the cause"
    for text in (*lines, json.dumps(body)):
        assert not any(hidden in text for hidden in (CANARY, "hunter2", f"{ws}/tasks", f"{ws}/memory")), text


def test_a_clear_that_cannot_open_its_store_logs_the_cause_in_the_same_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ws = make(tmp_path, monkeypatch)
    error = _raised(ws)

    def fails(*_args: object, **_kwargs: object) -> object:
        raise error

    monkeypatch.setattr("mind_mem.storage.get_block_store", fails)
    with caplog.at_level(logging.ERROR):
        assert EVERY_DOOR["clear"](ws) == (500, {"error": "internal block store error", "verified": False})
    (record,) = [item for item in caplog.records if item.getMessage() == "clear_failed"]
    assert {key: record.__dict__[key] for key in ("error", "cause")} == logged_cause(error, ws)
    text = logging.Formatter().format(record)
    assert text.count("Traceback (most recent call last)") == 3 and not any(hidden in text for hidden in (CANARY, "hunter2", f"{ws}/"))


@pytest.mark.parametrize("door", sorted(EVERY_DOOR))
def test_a_redaction_that_fails_hides_the_text_and_not_the_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, door: str
) -> None:
    ws = make(tmp_path, monkeypatch)
    error = _raised(ws)

    def fails(*_args: object, **_kwargs: object) -> str:
        raise LookupError("a broken detector")

    monkeypatch.setattr(erase_log, "redacted_cause", fails)
    assert logged_cause(error, ws)["error"] == "KeyError: text withheld, the redaction failed (LookupError)"
    monkeypatch.setattr("mind_mem.governance_gate.get_gate", lambda _ws: (_ for _ in ()).throw(error))
    with caplog.at_level(logging.INFO):
        code, body = EVERY_DOOR[door](ws)
    assert code in (0, 500) and body["error"] in ("delete_failed", "internal block store error"), body
    text = "".join(logging.Formatter().format(record) + json.dumps(record.__dict__, default=str) for record in caplog.records)
    assert "KeyError: text withheld" in text and CANARY not in text and "hunter2" not in text
