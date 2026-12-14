# Copyright 2026 STARGA, Inc.
"""Every transcript entry raises on a transcript it cannot read; none skips it.

The entries are the summary CLI and the corpus bootstrap, each as a dry run
and as a real run, and the capture CLI. The faults are a missing transcript,
a folder where the transcript should be, invalid UTF-8 and an I/O error in
the middle of the read, inside the 64 KB digest prefix and after it. Each fault is tried alone and as the second of three
transcripts, so an entry that skips the bad one and goes on shows.
"""

from __future__ import annotations

import errno
import io
import json
import os
import sys
from typing import Any

import pytest
from _transcript_hook import ReadHook

from mind_mem import bootstrap_corpus, session_summarizer, transcript_capture
from mind_mem.init_workspace import init

_ENTRIES = ("summary_cli", "summary_cli_dry", "capture_cli", "bootstrap", "bootstrap_dry")
_FAULTS = ("missing", "folder", "invalid_utf8", "read_error_in_prefix", "read_error_after_prefix")


def _good(path: str, tag: str, count: int = 4) -> None:
    rows = [json.dumps({"role": "user", "content": f"We decided to use {tag}{k} for the build, row {k}."}) for k in range(count)]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(rows) + "\n")


def _bad(fault: str, folder: str, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Any]:
    """The path of a transcript with *fault*, and the error type it must raise."""
    path = os.path.join(folder, "bad.jsonl")
    if fault == "missing":
        return path, FileNotFoundError
    if fault == "folder":
        os.mkdir(path)
        return path, PermissionError if sys.platform == "win32" else IsADirectoryError
    if fault == "invalid_utf8":
        _good(path, "Bad")
        with open(path, "ab") as handle:
            handle.write(b'{"role": "user", "content": "We decided to use \xff here"}\n')
        return path, UnicodeDecodeError
    _good(path, "Slow", count=io.DEFAULT_BUFFER_SIZE // 12)  # many read chunks
    assert os.path.getsize(path) > 3 * io.DEFAULT_BUFFER_SIZE
    # The first read after the first chunk fails, or the first after the 64 KB digest prefix.
    ReadHook(path, None, b"", fail_after=1 if fault == "read_error_in_prefix" else 100_000).install(monkeypatch)
    return path, OSError


def _run(entry: str, workspace: str, paths: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    dry = entry.endswith("_dry")
    for module in (session_summarizer, transcript_capture, bootstrap_corpus):
        monkeypatch.setattr(module, "find_recent_transcripts", lambda days=3: list(paths))
    source = ["--transcript", paths[0]] if len(paths) == 1 else ["--scan-recent"]
    if entry.startswith("summary_cli"):
        monkeypatch.setattr(sys, "argv", ["session_summarizer", workspace, *source] + (["--dry-run"] if dry else []))
        session_summarizer.main()
    elif entry == "capture_cli":
        monkeypatch.setattr(sys, "argv", ["transcript_capture", workspace, *source])
        transcript_capture.main()
    else:
        bootstrap_corpus.run_bootstrap(workspace, dry_run=dry, out=io.StringIO())


@pytest.mark.parametrize("among_others", [False, True])
@pytest.mark.parametrize("fault", _FAULTS)
@pytest.mark.parametrize("entry", _ENTRIES)
def test_an_unreadable_transcript_raises(entry, fault, among_others, tmp_path, monkeypatch) -> None:
    workspace = str(tmp_path / "ws")
    init(workspace)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    bad, error = _bad(fault, str(tmp_path), monkeypatch)
    paths = [bad]
    if among_others:
        first, last = str(tmp_path / "first.jsonl"), str(tmp_path / "last.jsonl")
        _good(first, "First")
        _good(last, "Last")
        paths = [first, bad, last]
    with pytest.raises(error) as caught:
        _run(entry, workspace, paths, monkeypatch)
    if fault.startswith("read_error"):
        assert caught.value.errno == errno.EIO
    folder = os.path.join(workspace, "summaries", "daily")
    written = "".join(open(os.path.join(folder, name), encoding="utf-8").read() for name in os.listdir(folder))
    assert f"Source: {bad}\n" not in written and "Last" not in written, "nothing after the bad transcript was summarised"
