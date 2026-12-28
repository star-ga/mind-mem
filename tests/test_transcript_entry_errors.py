# Copyright 2026 STARGA, Inc.
"""Every transcript entry raises on a transcript it cannot read; none skips it.

The entries are the summary CLI and the corpus bootstrap, each as a dry run
and as a real run, and the capture CLI. The faults are one per error the read
can raise: a missing transcript (FileNotFoundError), a folder where the
transcript should be (IsADirectoryError), a file as a folder of the path
(NotADirectoryError), a transcript with mode 000 (PermissionError), invalid
UTF-8 (UnicodeDecodeError), a JSON line with more digits than int() takes
(ValueError) or nested deeper than the recursion limit (RecursionError), and an
I/O error (EIO) in the middle of the read, inside the 64 KB digest prefix and
after it. The two JSON faults also reach the caller of each reader function. Each fault is tried alone and as
the second of three transcripts, so an entry that skips the bad one and goes
on shows; the raise must be of the exact type. A structural check finds no
exception handler in the transcript loop of any entry or in the read.
"""

from __future__ import annotations

import ast
import errno
import functools
import inspect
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
_FAULTS = (
    "missing",
    "folder",
    "not_a_folder",
    "no_permission",
    "invalid_utf8",
    "huge_int",
    "deep_nesting",
    "read_error_in_prefix",
    "read_error_after_prefix",
)
#: A JSON line that json.loads refuses with an error that is not JSONDecodeError: more digits than int() takes, or nesting
#: deeper than the recursion limit. The line is not a bad line to skip: the error must reach the caller.
_JSON_FAULTS = {"huge_int": ValueError, "deep_nesting": RecursionError}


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
    if fault == "not_a_folder":
        _good(path, "Plain")
        return os.path.join(path, "inner.jsonl"), FileNotFoundError if sys.platform == "win32" else NotADirectoryError
    if fault == "no_permission":
        if sys.platform == "win32" or os.geteuid() == 0:
            pytest.skip("mode 000 stops no read on Windows or for root")
        _good(path, "Locked")
        os.chmod(path, 0)
        return path, PermissionError
    if fault in _JSON_FAULTS:
        _good(path, "Json")
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(_json_fault_line(fault) + "\n")
        return path, _JSON_FAULTS[fault]
    if fault == "invalid_utf8":
        _good(path, "Bad")
        with open(path, "ab") as handle:
            handle.write(b'{"role": "user", "content": "We decided to use \xff here"}\n')
        return path, UnicodeDecodeError
    fail_after = 1 if fault == "read_error_in_prefix" else 100_000
    # Many read chunks on every Python (the buffer size differs: 8 KB before 3.14, 128 KB from it), and a file
    # long enough that the read after the 64 KB digest prefix is reached.
    _good(path, "Slow", count=max(io.DEFAULT_BUFFER_SIZE // 12, 4_000))
    assert os.path.getsize(path) > max(3 * io.DEFAULT_BUFFER_SIZE, 2 * fail_after)
    # The first read after the first chunk fails, or the first after the 64 KB digest prefix.
    ReadHook(path, None, b"", fail_after=fail_after).install(monkeypatch)
    return path, OSError


def _json_fault_line(fault: str) -> str:
    if fault == "huge_int":
        digits = sys.get_int_max_str_digits()
        if digits == 0:
            pytest.skip("int() takes any number of digits here (no limit set)")
        return '{"role": "user", "content": "We decided to ship it.", "n": ' + "7" * (digits + 1) + "}"
    depth = _recursion_depth()
    return '{"role": "user", "content": "We decided to ship it.", "n": ' + "[" * depth + "]" * depth + "}"


@functools.cache
def _recursion_depth() -> int:
    """The smallest tried nesting depth this interpreter's json refuses with RecursionError.

    The C decoder's limit follows the interpreter build and the C stack size, so one fixed depth does not
    raise everywhere; a platform that parses every tried depth skips the case.
    """
    for depth in (100_000, 1_000_000, 4_000_000):
        try:
            json.loads("[" * depth + "]" * depth)
        except RecursionError:
            return depth
    pytest.skip("json parses 4,000,000 nested lists here (no recursion limit reached)")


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
        bootstrap_corpus.run_bootstrap(workspace, dry_run=dry, out=sys.stdout)


@pytest.mark.parametrize("among_others", [False, True])
@pytest.mark.parametrize("fault", _FAULTS)
@pytest.mark.parametrize("entry", _ENTRIES)
def test_an_unreadable_transcript_raises(entry, fault, among_others, tmp_path, monkeypatch, capsys) -> None:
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
    if fault in ("missing", "not_a_folder") and (among_others or entry.startswith("bootstrap")):
        # A scan listed it and it is gone: named, and the others are read. Only a file that the user names must be there.
        _run(entry, workspace, paths, monkeypatch)
        assert f"Gone since it was listed: {bad}" in capsys.readouterr().out
        return
    with pytest.raises(error) as caught:
        _run(entry, workspace, paths, monkeypatch)
    assert type(caught.value) is (OSError if fault.startswith("read_error") else error), caught.value
    if fault.startswith("read_error"):
        assert caught.value.errno == errno.EIO
    folder = os.path.join(workspace, "summaries", "daily")
    written = "".join(open(os.path.join(folder, name), encoding="utf-8").read() for name in os.listdir(folder))
    assert f"Source: {bad}\n" not in written and "Last" not in written, "nothing after the bad transcript was summarised"


def _handlers(function: object, loop_only: bool) -> list[str]:
    """The exception handlers of *function*: in its transcript loop, or anywhere in it."""
    tree = ast.parse(inspect.getsource(function).lstrip())  # type: ignore[arg-type]
    roots = [n for n in ast.walk(tree) if isinstance(n, ast.For) and "transcripts" in ast.unparse(n.iter)] if loop_only else [tree]
    assert roots, f"no transcript loop in {function}"
    return [ast.unparse(h.type) if h.type else "bare" for root in roots for h in ast.walk(root) if isinstance(h, ast.ExceptHandler)]


@pytest.mark.parametrize(
    ("function", "loop_only"),
    [
        (session_summarizer.main, True),
        (transcript_capture.main, True),
        (bootstrap_corpus._phase_transcripts, True),
        (transcript_capture.read_transcript, False),
        (transcript_capture.decode_transcript, False),
    ],
)
def test_no_entry_catches_an_error_of_the_read(function, loop_only) -> None:
    assert _handlers(function, loop_only) == []
    assert _handlers(transcript_capture._parse_lines, False) == ["json.JSONDecodeError"]


_MESSAGES = [{"role": "user", "content": f"We decided to ship part {k}."} for k in range(3)]
_DIRECT = {
    "read_transcript": lambda ws, path: transcript_capture.read_transcript(path),
    "parse_transcript": lambda ws, path: transcript_capture.parse_transcript(path),
    "scan_transcript": lambda ws, path: transcript_capture.scan_transcript(path),
    "file_hash": lambda ws, path: session_summarizer.file_hash(path),
    "write_summary-no-hash": lambda ws, path: session_summarizer.write_summary(ws, path, _MESSAGES),
    "write_summary-no-hash-dry": lambda ws, path: session_summarizer.write_summary(ws, path, _MESSAGES, dry_run=True),
}


@pytest.mark.parametrize("fault", sorted(_JSON_FAULTS))
@pytest.mark.parametrize("reader", sorted(_DIRECT))
def test_a_json_line_that_raises_reaches_the_caller_of_every_reader(reader, fault, tmp_path, monkeypatch) -> None:
    """The positive control is the same file without the line: it reads."""
    workspace = str(tmp_path / "ws")
    init(workspace)
    path, error = _bad(fault, str(tmp_path), monkeypatch)
    with pytest.raises(error) as caught:
        _DIRECT[reader](workspace, path)
    assert type(caught.value) is error, caught.value
    _good(path, "Json")
    _DIRECT[reader](workspace, path)
