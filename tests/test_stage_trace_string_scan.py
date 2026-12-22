"""The nesting scan reads each character once: a string that never closes is refused at once.

A trace file is JSON, and a string that never closes is not JSON. The scan
that counts nesting before the parse refuses such a string where it finds it,
with the reason, and never scans the rest of the text again, so the time it
takes grows with the length of the file and no faster, whatever the file holds.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from mind_mem import stage_trace_diff, stage_trace_schema

pytestmark = pytest.mark.timeout(60)

_MIB = 1024 * 1024


def _timed_read(path: Path) -> tuple[float, object]:
    start = time.monotonic()
    try:
        result: object = stage_trace_schema.read_document(str(path))
    except stage_trace_schema.FileProblem as exc:
        result = exc
    return time.monotonic() - start, result


@pytest.mark.parametrize(
    "body",
    ['"' + '\\"' * (_MIB // 2), '"' + "\\\\" * (_MIB // 2), '[["a", "' + "x" * _MIB],
    ids=["escaped quotes", "escaped backslashes", "plain text"],
)
def test_a_string_that_never_closes_is_refused_at_once(tmp_path: Path, body: str) -> None:
    path = tmp_path / "open.json"
    path.write_text(body, encoding="utf-8")
    took, result = _timed_read(path)
    assert isinstance(result, stage_trace_schema.FileProblem) and str(result) == "has a string that never closes", result
    assert took < 2.0, took
    other = tmp_path / "other.json"
    other.write_text(body, encoding="utf-8")
    code, lines = stage_trace_diff.compare(str(path), str(other))
    assert code == 2 and len(lines) == 1 and "has a string that never closes" in lines[0], lines


@pytest.mark.parametrize(
    "body",
    ["[" + '"a\\"b",' * (_MIB // 7) + '"a"]', '["' + "\\\\" * (_MIB // 2) + '"]', "[" + '"",' * (_MIB // 3) + '""]'],
    ids=["many short strings with escapes", "one long run of backslashes", "many empty strings"],
)
def test_long_valid_texts_are_scanned_in_linear_time(tmp_path: Path, body: str) -> None:
    path = tmp_path / "long.json"
    path.write_text(body, encoding="utf-8")
    took, result = _timed_read(path)
    assert isinstance(result, list), result
    assert took < 2.0, took


@pytest.mark.parametrize("text", ['"open [[[', '["a", "b', '"\\"', '{"k": "\\\\\\"}'])
def test_the_nesting_scan_refuses_each_unclosed_string(text: str) -> None:
    with pytest.raises(stage_trace_schema.FileProblem, match="^has a string that never closes$"):
        stage_trace_schema._depth(text)
