# Copyright 2026 STARGA, Inc.
"""A failed check or read on the summary and bootstrap paths reaches the caller.

A governed write that fails its read-after-write check, a summary door with no
gate, a transcript that cannot be read for its digest, and a log or Markdown
file that cannot be read for its entity text each raise to the caller. None of
them turns into a skip, a stand-in digest or a quiet success. Each test has a
positive control: the same call without the fault succeeds.
"""

from __future__ import annotations

import io
import json
import os
import sys
from typing import Any

import pytest

from mind_mem import bootstrap_corpus, session_summarizer, transcript_capture
from mind_mem.init_workspace import init
from mind_mem.transcript_capture import read_transcript


def _workspace(tmp_path: Any) -> tuple[str, str]:
    workspace, transcript = str(tmp_path / "ws"), str(tmp_path / "t.jsonl")
    init(workspace)
    with open(transcript, "w", encoding="utf-8") as handle:
        handle.write("".join(json.dumps({"role": "user", "content": f"We decided to ship W{k} on friday."}) + "\n" for k in range(4)))
    return workspace, transcript


def _fail_check(*_args: Any, **_kwargs: Any) -> None:
    raise ValueError("the block did not read back")


def _summaries(workspace: str) -> str:
    folder = os.path.join(workspace, "summaries", "daily")
    return "".join(open(os.path.join(folder, n), encoding="utf-8").read() for n in sorted(os.listdir(folder)) if n.endswith(".md"))


def test_a_failed_read_after_write_check_reaches_the_caller(tmp_path, monkeypatch) -> None:
    workspace, transcript = _workspace(tmp_path)
    messages, digest = read_transcript(transcript)
    monkeypatch.setattr(session_summarizer, "verify_text_block", _fail_check)
    with pytest.raises(ValueError, match="did not read back"):
        session_summarizer.write_summary(workspace, transcript, messages, transcript_hash=digest)
    monkeypatch.undo()
    (tmp_path / "control").mkdir()
    other, again = _workspace(tmp_path / "control")
    messages, digest = read_transcript(again)
    assert session_summarizer.write_summary(other, again, messages, transcript_hash=digest), "the positive control"


@pytest.mark.parametrize("entry", ["cli", "bootstrap"])
def test_a_failed_read_after_write_check_reaches_each_entry(entry, tmp_path, monkeypatch) -> None:
    workspace, transcript = _workspace(tmp_path)
    monkeypatch.setattr(session_summarizer, "verify_text_block", _fail_check)
    monkeypatch.setattr(bootstrap_corpus, "find_recent_transcripts", lambda days: [transcript])
    monkeypatch.setattr(sys, "argv", ["session_summarizer", workspace, "--transcript", transcript])
    with pytest.raises(ValueError, match="did not read back"):
        if entry == "cli":
            session_summarizer.main()
        else:
            bootstrap_corpus._phase_transcripts(
                workspace, dry_run=False, max_transcripts=0, today="2026-01-01", entity_text=[], out=io.StringIO()
            )


def test_a_summary_door_with_no_gate_raises_and_writes_nothing(tmp_path, monkeypatch) -> None:
    workspace, transcript = _workspace(tmp_path)
    messages, digest = read_transcript(transcript)

    def no_gate(_workspace: str) -> None:
        raise RuntimeError("gate unavailable")

    monkeypatch.setattr("mind_mem.governance_gate.get_gate", no_gate)
    with pytest.raises(RuntimeError, match="gate unavailable"):
        bootstrap_corpus._write_summary_admitted(workspace, transcript, messages, digest)
    assert digest not in _summaries(workspace)
    monkeypatch.undo()
    assert bootstrap_corpus._write_summary_admitted(workspace, transcript, messages, digest)
    assert digest in _summaries(workspace), "the positive control: with a gate the door writes"


def test_an_unreadable_transcript_gives_no_stand_in_digest(tmp_path) -> None:
    workspace, transcript = _workspace(tmp_path)
    messages = read_transcript(transcript)[0]
    missing = str(tmp_path / "missing.jsonl")
    with pytest.raises(FileNotFoundError):
        session_summarizer.file_hash(missing)
    with pytest.raises(FileNotFoundError):
        session_summarizer.write_summary(workspace, missing, messages)
    assert _summaries(workspace) == ""
    assert session_summarizer.file_hash(transcript) == read_transcript(transcript)[1], "the positive control"


def _refuse(path: str) -> Any:
    real = open

    want = os.path.normcase(os.path.normpath(path))

    def opener(name: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(name, (str, os.PathLike)) and os.path.normcase(os.path.normpath(os.fspath(name))) == want:
            raise PermissionError(13, "refused by the test", name)
        return real(name, *args, **kwargs)

    return opener


def test_an_unreadable_log_reaches_the_bootstrap_caller(tmp_path, monkeypatch) -> None:
    workspace, _ = _workspace(tmp_path)
    log = str(tmp_path / "2026-01-01.md")
    with open(log, "w", encoding="utf-8") as handle:
        handle.write("We decided to keep the log.\n")
    monkeypatch.setattr(bootstrap_corpus, "find_all_logs", lambda ws, days: [(log, "2026-01-01")])
    entity_text: list[str] = []
    bootstrap_corpus._phase_logs(workspace, dry_run=True, entity_text=entity_text, out=io.StringIO())
    assert entity_text == ["We decided to keep the log.\n"], "the positive control"
    monkeypatch.setattr(bootstrap_corpus, "scan_log", lambda path, read: [])
    monkeypatch.setattr("mind_mem.file_share.open", _refuse(log), raising=False)
    with pytest.raises(PermissionError):
        bootstrap_corpus._phase_logs(workspace, dry_run=True, entity_text=[], out=io.StringIO())


def test_an_unreadable_markdown_file_reaches_the_bootstrap_caller(tmp_path, monkeypatch) -> None:
    workspace, _ = _workspace(tmp_path)
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    (home / "CLAUDE.md").write_text("- We decided to use Postgres.\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    entity_text: list[str] = []
    bootstrap_corpus._phase_markdown(workspace, dry_run=True, today="2026-01-01", entity_text=entity_text, out=io.StringIO())
    assert entity_text == ["- We decided to use Postgres.\n"], "the positive control"
    monkeypatch.setattr(bootstrap_corpus, "scan_markdown_file", lambda path: [])
    monkeypatch.setattr(bootstrap_corpus, "open", _refuse(str(home / "CLAUDE.md")), raising=False)
    with pytest.raises(PermissionError):
        bootstrap_corpus._phase_markdown(workspace, dry_run=True, today="2026-01-01", entity_text=[], out=io.StringIO())


@pytest.mark.parametrize("error", [PermissionError, FileNotFoundError])
def test_a_stat_error_of_a_recent_transcript(error, tmp_path, monkeypatch) -> None:
    """A transcript removed after the walk listed it is skipped; every other stat error reaches the caller."""
    folder = tmp_path / "home" / ".claude" / "projects" / "p"
    folder.mkdir(parents=True)
    bad, good = str(folder / "a.jsonl"), str(folder / "b.jsonl")
    for path in (bad, good):
        open(path, "w", encoding="utf-8").close()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))  # Windows reads the home folder from here
    found = transcript_capture.find_recent_transcripts(days=1)
    assert sorted(os.path.normcase(os.path.normpath(p)) for p in found) == sorted(
        os.path.normcase(os.path.normpath(p)) for p in (bad, good)
    ), "the positive control"
    real = os.path.getmtime

    def getmtime(path: Any) -> float:
        if os.path.normcase(os.path.normpath(os.fspath(path))) == os.path.normcase(os.path.normpath(bad)):
            raise error(2, "the stat of the test", path)
        return real(path)

    monkeypatch.setattr(os.path, "getmtime", getmtime)
    if error is FileNotFoundError:
        found = transcript_capture.find_recent_transcripts(days=1)
        assert [os.path.normcase(os.path.normpath(p)) for p in found] == [os.path.normcase(os.path.normpath(good))]
    else:
        with pytest.raises(PermissionError):
            transcript_capture.find_recent_transcripts(days=1)
