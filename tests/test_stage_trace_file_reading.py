"""Stage trace: how a trace file is read before it is parsed.

At most the cap plus one byte is read, whatever the file is, so a stream with
no size (a named pipe) that runs past the cap exits 2; a file of exactly the
cap is read. A file that cannot be read or decoded exits 2 with its cause. The
depth scan skips the text of strings, so brackets inside a text field do not
count as nesting and a valid trace with them is compared.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest
from _stage_trace_fixture import diff, make, trace

from mind_mem import stage_trace, stage_trace_schema

pytestmark = pytest.mark.timeout(240)


@pytest.fixture(scope="module")
def traced(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("fx")
    ws, queries = make(root / "fx")
    return trace(ws, queries, root / "a.json")


def _write(path: Path, doc: dict) -> bytes:
    data = json.dumps(doc).encode("utf-8")
    path.write_bytes(data)
    return data


def test_a_file_of_exactly_the_cap_is_read_and_one_byte_more_is_refused(
    traced: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    data = _write(a, traced)
    b.write_bytes(data)
    monkeypatch.setattr(stage_trace_schema, "MAX_FILE_BYTES", len(data))
    code, lines = diff(a, b)
    assert code == 0, lines
    b.write_bytes(data + b" ")
    code, lines = diff(a, b)
    assert code == 2 and lines[0].startswith("unverified: B is larger than"), lines


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes are a POSIX feature")
def test_a_stream_that_runs_past_the_cap_exits_2(traced: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = tmp_path / "a.json", tmp_path / "pipe.json"
    data = _write(a, traced)
    monkeypatch.setattr(stage_trace_schema, "MAX_FILE_BYTES", len(data) + 1000)
    os.mkfifo(b)
    stream = b" " * 5000 + data  # valid JSON after the spaces, longer than the cap

    def feed() -> None:
        try:
            with open(b, "wb") as fh:
                fh.write(stream)
        except BrokenPipeError:
            pass  # the reader stopped at the cap

    writer = threading.Thread(target=feed, daemon=True)
    writer.start()
    try:
        code, lines = diff(a, b)
    finally:
        writer.join(timeout=30)
    assert code == 2 and lines[0].startswith("unverified: B is larger than"), lines


@pytest.mark.parametrize(
    ("make_b", "cause"),
    [
        (lambda p: p.write_bytes(b'{"schema": "\xff\xfe"}'), "UnicodeDecodeError"),
        (lambda p: None, "FileNotFoundError"),
    ],
    ids=["bad bytes", "missing"],
)
def test_a_file_that_cannot_be_read_exits_2_with_its_cause(traced: dict, tmp_path: Path, make_b, cause: str) -> None:  # type: ignore[no-untyped-def]
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    _write(a, traced)
    make_b(b)
    code, lines = diff(a, b)
    assert code == 2 and lines[0] == f"unverified: B is not a readable trace file ({cause})", lines


def test_a_folder_in_place_of_a_trace_file_exits_2_with_one_text_on_every_system(traced: dict, tmp_path: Path) -> None:
    """The type is tested before the open, so the cause is not the system's own error (a folder gives another on Windows)."""
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    _write(a, traced)
    b.mkdir()
    code, lines = diff(a, b)
    assert code == 2 and lines[0] == "unverified: B is not a regular file", lines


@pytest.mark.parametrize("reason", ["[" * 40, 'q" ' + "[" * 40, "q\\ " + "{" * 40], ids=["plain", "after a quote", "after a backslash"])
def test_brackets_inside_a_text_field_are_not_nesting(traced: dict, tmp_path: Path, reason: str) -> None:
    doc = json.loads(json.dumps(traced))
    doc["queries"][0]["reason"] = reason
    doc["file_sha256"] = stage_trace.file_sha256(doc)
    doc["document_sha256"] = stage_trace.document_sha256(doc)
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    _write(a, doc)
    _write(b, doc)
    code, lines = diff(a, b)
    assert code == 0, lines
