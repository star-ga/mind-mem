# Copyright 2026 STARGA, Inc.
"""Every transcript entry opens each transcript exactly once.

The count comes from a process audit hook (``_open_audit``), so it sees every
way to open a file: ``builtins.open``, ``io.open``, ``os.open``,
``io.FileIO``, ``pathlib`` and ``os.fdopen``. The first test is the positive
control: each of those ways, aimed at the transcript, counts. A second open
of a transcript is a second read of bytes that can change between the two.
"""

from __future__ import annotations

import io
import json
import os
import pathlib
import sys
from collections.abc import Callable
from typing import Any

import pytest
from _open_audit import OpenAudit

from mind_mem import bootstrap_corpus, session_summarizer, transcript_capture
from mind_mem.init_workspace import init


def _transcript(folder: Any, name: str, tag: str) -> str:
    path = str(folder / name)
    rows = [json.dumps({"role": "user", "content": f"We decided to ship {tag}{k} on friday."}) for k in range(4)]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(rows) + "\n")
    return path


def _relative_with_dir_fd(path: str) -> None:
    folder = os.open(os.path.dirname(path), os.O_RDONLY)
    try:
        os.close(os.open(os.path.basename(path), os.O_RDONLY, dir_fd=folder))
    finally:
        os.close(folder)


def _fdopen_of_a_dup(path: str) -> None:
    with open(path, "rb", buffering=0) as handle:
        os.fdopen(os.dup(handle.fileno()), "rb").close()


_WAYS: dict[str, tuple[Callable[[str], Any], int]] = {
    "builtins.open": (lambda p: open(p, "rb").close(), 1),
    "io.open": (lambda p: io.open(p, "rb").close(), 1),
    "os.open": (lambda p: os.close(os.open(p, os.O_RDONLY)), 1),
    "io.FileIO": (lambda p: io.FileIO(p).read(1), 1),
    "pathlib.read_bytes": (lambda p: pathlib.Path(p).read_bytes(), 1),
    "pathlib.open": (lambda p: pathlib.Path(p).open("rb").close(), 1),
    "os.open+os.fdopen": (lambda p: os.fdopen(os.open(p, os.O_RDONLY), "rb").close(), 2),
    "os.fdopen-of-a-dup": (_fdopen_of_a_dup, 2),
    "dir_fd-relative": (_relative_with_dir_fd, 1),
    "symbolic-link": (lambda p: open(p + ".link", "rb").close(), 1),
}


@pytest.mark.parametrize("way", sorted(_WAYS))
def test_the_audit_sees_every_way_to_open_a_file(way, tmp_path) -> None:
    transcript = _transcript(tmp_path, "t.jsonl", "A")
    other = _transcript(tmp_path, "other.jsonl", "B")
    if way == "symbolic-link":
        if not hasattr(os, "symlink") or sys.platform == "win32":
            pytest.skip("needs a symbolic link")
        for target in (transcript, other):
            os.symlink(target, target + ".link")
    if way == "dir_fd-relative" and os.open not in os.supports_dir_fd:
        pytest.skip("this platform has no dir_fd for os.open")
    action, want = _WAYS[way]
    with OpenAudit([transcript]) as audit:
        action(other)
        assert audit.opens == {transcript: 0}, "an open of another file counted"
        action(transcript)
    assert audit.opens == {transcript: want}, way


def _env(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> tuple[str, list[str]]:
    workspace = str(tmp_path / "ws")
    init(workspace)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    transcripts = [_transcript(tmp_path, f"t{k}.jsonl", f"Part{k}x") for k in range(2)]
    for module in (session_summarizer, transcript_capture, bootstrap_corpus):
        monkeypatch.setattr(module, "find_recent_transcripts", lambda days=3: list(transcripts))
    return workspace, transcripts


def _cli(module: Any, monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    module.main()


def _phase(workspace: str, dry: bool) -> None:
    bootstrap_corpus._phase_transcripts(workspace, dry_run=dry, max_transcripts=0, today="2026-01-01", entity_text=[], out=io.StringIO())


_ENTRIES: dict[str, Callable[[str, list[str], pytest.MonkeyPatch], Any]] = {
    "read_transcript": lambda ws, ts, mp: [transcript_capture.read_transcript(t) for t in ts],
    "parse_transcript": lambda ws, ts, mp: [transcript_capture.parse_transcript(t) for t in ts],
    "scan_transcript": lambda ws, ts, mp: [transcript_capture.scan_transcript(t) for t in ts],
    "file_hash": lambda ws, ts, mp: [session_summarizer.file_hash(t) for t in ts],
    "write_summary-no-hash": lambda ws, ts, mp: [session_summarizer.write_summary(ws, t, [], dry_run=True) for t in ts],
    "summary_cli": lambda ws, ts, mp: _cli(session_summarizer, mp, ws, "--scan-recent"),
    "summary_cli_dry": lambda ws, ts, mp: _cli(session_summarizer, mp, ws, "--scan-recent", "--dry-run"),
    "capture_cli": lambda ws, ts, mp: _cli(transcript_capture, mp, ws, "--scan-recent"),
    "bootstrap_phase": lambda ws, ts, mp: _phase(ws, False),
    "bootstrap_phase_dry": lambda ws, ts, mp: _phase(ws, True),
    "run_bootstrap": lambda ws, ts, mp: bootstrap_corpus.run_bootstrap(ws, dry_run=False, out=io.StringIO()),
    "run_bootstrap_dry": lambda ws, ts, mp: bootstrap_corpus.run_bootstrap(ws, dry_run=True, out=io.StringIO()),
}


@pytest.mark.parametrize("entry", sorted(_ENTRIES))
def test_each_entry_opens_each_transcript_once(entry, tmp_path, monkeypatch) -> None:
    workspace, transcripts = _env(tmp_path, monkeypatch)
    with OpenAudit(transcripts) as audit:
        _ENTRIES[entry](workspace, transcripts, monkeypatch)
    assert audit.opens == dict.fromkeys(transcripts, 1), (entry, audit.opens)
