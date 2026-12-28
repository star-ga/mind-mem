# Copyright 2026 STARGA, Inc.
"""A summary writer that waits too long for a lock says so in one line, and the next run writes what is missing."""

from __future__ import annotations

import json
import os
import re
import sys

import pytest

from mind_mem import session_summarizer
from mind_mem.init_workspace import init
from mind_mem.mind_filelock import LockTimeout
from mind_mem.storage.corpus_files import cli_door


@pytest.fixture
def ws(tmp_path) -> str:
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    return path


@pytest.fixture
def transcript(tmp_path) -> str:
    path = tmp_path / "talk.jsonl"
    rows = [
        {"type": role, "message": {"role": role, "content": f"We decided on tool {n}."}} for n, role in enumerate(["user", "assistant"] * 3)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def _summaries(ws: str) -> list[str]:
    folder = os.path.join(ws, "summaries", "daily")
    names = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    return re.findall(
        r"^\[(SESS-[\d-]+)\]", "".join(open(os.path.join(folder, n), encoding="utf-8").read() for n in names if n.endswith(".md")), re.M
    )


def _links(ws: str) -> list[str]:
    with open(os.path.join(ws, "intelligence", "SIGNALS.md"), encoding="utf-8") as handle:
        return re.findall(r"^Excerpt: Session summary (SESS-[\d-]+) from", handle.read(), re.M)


def _write(ws: str, transcript: str, **more: bool) -> str | None:
    messages, digest = session_summarizer.read_transcript(transcript)
    return session_summarizer.write_summary(ws, transcript, messages, transcript_hash=digest, **more)


def _busy(*_args: object, **_kwargs: object) -> int:
    raise LockTimeout("Lock timeout (10.0s) for: SIGNALS.md.lock")


@pytest.fixture
def unlinked(ws: str, transcript: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """A workspace whose signal list was busy when the summary landed: the summary is there, its signal is not."""
    with monkeypatch.context() as patch:
        patch.setattr(session_summarizer, "append_signals", _busy)
        with pytest.raises(LockTimeout):
            _write(ws, transcript)
    assert len(_summaries(ws)) == 1 and _links(ws) == []
    return ws


def test_the_next_run_writes_the_signal_that_a_busy_list_refused(unlinked: str, transcript: str) -> None:
    assert _write(unlinked, transcript) is None
    assert _links(unlinked) == _summaries(unlinked) and len(_links(unlinked)) == 1
    assert _write(unlinked, transcript) is None
    assert len(_links(unlinked)) == 1


def test_the_signal_names_its_own_summary_among_others(unlinked: str, transcript: str, tmp_path) -> None:
    other = tmp_path / "other.jsonl"
    other.write_text(open(transcript, encoding="utf-8").read().replace("tool", "part"), encoding="utf-8")
    second = _write(unlinked, str(other))
    assert _links(unlinked) == [second]
    _write(unlinked, transcript)
    assert sorted(_links(unlinked)) == _summaries(unlinked) and len(_links(unlinked)) == 2


def test_a_dry_run_writes_no_missing_signal(unlinked: str, transcript: str) -> None:
    assert _write(unlinked, transcript, dry_run=True) is None
    assert _links(unlinked) == []


def test_a_skip_with_its_signal_in_place_takes_no_lock(ws: str, transcript: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _write(ws, transcript)
    monkeypatch.setattr(session_summarizer, "append_signals", _busy)
    assert _write(ws, transcript) is None


def test_a_command_that_waits_too_long_says_so_in_one_line(ws: str, transcript: str, monkeypatch, capsys) -> None:
    monkeypatch.setattr(session_summarizer, "append_signals", _busy)
    monkeypatch.setattr(sys, "argv", ["session_summarizer", ws, "--transcript", transcript])
    with pytest.raises(SystemExit) as end:
        session_summarizer.main()
    lines = [line for line in capsys.readouterr().err.splitlines() if not line.startswith("{")]
    assert end.value.code == 1 and len(lines) == 1
    assert lines[0].startswith("ERROR: ") and "SIGNALS.md.lock" in lines[0] and "run the command again" in lines[0]


def test_any_other_error_still_passes_the_door(ws: str) -> None:
    with pytest.raises(ZeroDivisionError), cli_door(ws):
        raise ZeroDivisionError
