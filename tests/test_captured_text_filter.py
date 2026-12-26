# Copyright 2026 STARGA, Inc.
"""Captured text is filtered before it is stored, and the session-end hook reads the transcript of its own session only."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

import pytest

from mind_mem.capture import append_signals, scan_log
from mind_mem.compliance.detectors import scan_text
from mind_mem.init_workspace import init
from mind_mem.secret_text import privacy_filter, scrubbed
from mind_mem.session_summarizer import extract_summary
from mind_mem.transcript_capture import scan_messages

ROOT = pathlib.Path(__file__).resolve().parents[1]
BODY = "Q7" * 18  # no credential: the shape only

SHAPES = [
    "AKIA" + BODY[:16],
    "sk-" + "ant-" + BODY,
    "ghp_" + BODY,
    "gho_" + BODY,
    "hf_" + BODY,
    "xoxb-" + BODY,
    "eyJ" + BODY + "." + BODY + "." + BODY,
    "-----BEGIN PRIVATE" + " KEY-----\n" + BODY + "\n-----END PRIVATE" + " KEY-----",
]


@pytest.fixture
def ws(tmp_path: pathlib.Path) -> str:
    path = tmp_path / "ws"
    init(str(path))
    return str(path)


def _signal(text: str) -> dict:
    return {
        "line": 1,
        "type": "decision",
        "text": text,
        "pattern": "test",
        "confidence": "high",
        "priority": "P1",
        "structure": {"subject": text, "object": text, "tags": [text], "rationale": text},
    }


def _stored(ws: str) -> str:
    return (pathlib.Path(ws) / "intelligence" / "SIGNALS.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("shape", SHAPES)
def test_a_signal_is_stored_without_the_credential(ws: str, shape: str) -> None:
    given = _signal(f"we decided to use {shape} for the build")
    assert append_signals(ws, [given], "2026-12-23") == 1
    stored = _stored(ws)
    assert BODY[:16] not in stored
    assert "[REDACTED]" in stored
    assert "we decided to use" in stored and "for the build" in stored


def test_a_plain_signal_is_stored_as_written(ws: str) -> None:
    text = "we decided to keep password rules: 12 signs, and task-" + "a1" * 12
    append_signals(ws, [_signal(text)], "2026-12-23")
    assert text in _stored(ws) and "[REDACTED]" not in _stored(ws)


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("password: hunter2hunter2 now", "password: [REDACTED] now"),
        ('"password": "abc12345"', '"password": [REDACTED]'),
        ("at postgres://me:word@db/x", "at postgres://[REDACTED]@db/x"),
        ("a\n<private>b\nc</private>\nd", "a\n[REDACTED]\n\nd"),
    ],
)
def test_the_filter_keeps_the_text_and_the_lines_around(text: str, kept: str) -> None:
    assert privacy_filter(text) == kept


@pytest.mark.parametrize("before", ["\\n", "\\t", "KEY_", "'", "="])
@pytest.mark.parametrize("shape", SHAPES[:-1])
def test_a_credential_is_found_behind_an_escape_or_a_name(before: str, shape: str) -> None:
    assert privacy_filter(f"the log has {before}{shape} in it") == f"the log has {before}[REDACTED] in it"


#: Text that begins the shape of a credential again and again and never ends one.
STARTS = ["<private>", "sk-ab-", "-eyJ", "eyJ" + "a" * 12 + ".", "-----BEGIN PRIVATE" + " KEY-----", "password=", "://a:"]


@pytest.mark.parametrize("start", STARTS)
def test_the_filter_is_linear(start: str) -> None:
    text = start * (400_000 // len(start))
    begin = time.perf_counter()
    privacy_filter(text)
    scan_text(text)
    assert time.perf_counter() - begin < 5


def test_a_long_scan_for_addresses_is_linear() -> None:
    begin = time.perf_counter()
    assert scan_text("a." * 200_000) == []
    assert time.perf_counter() - begin < 5


@pytest.mark.parametrize("text", ["a <private> tag alone", "sk-learn-" + "wide-word-" * 4, "eyJ" + BODY + "." + BODY, "eyJ" + BODY])
def test_a_shape_without_its_end_stays_as_written(text: str) -> None:
    assert privacy_filter(text) == text


@pytest.mark.parametrize("shape", SHAPES)
def test_a_credential_behind_a_shape_without_its_end_is_found(shape: str) -> None:
    for lead in ("sk-learn-" + "wide-word-" * 4, "eyJ" + BODY + "." + BODY):
        assert privacy_filter(f"{lead} {shape} <private> x") == f"{lead} [REDACTED]{chr(10) * shape.count(chr(10))} <private> x"


def test_the_filter_leaves_its_input_alone() -> None:
    given = _signal(SHAPES[0])
    assert scrubbed(given) != given
    assert given == _signal(SHAPES[0])


def test_a_cut_line_does_not_keep_half_of_a_credential(tmp_path: pathlib.Path) -> None:
    log = tmp_path / "log.md"
    line = "we decided to go with " + "x" * 110 + " sk-ant-" + BODY
    log.write_text(f"# day\n{line}\n", encoding="utf-8")
    signals = scan_log(str(log)) + scan_messages([{"line": 1, "role": "user", "content": "y" * 40 + line}], "t.jsonl")
    assert len(signals) == 2 and signals[0]["line"] == 2
    assert "Q7Q7" not in json.dumps(signals)


def test_a_private_part_over_several_lines_gives_no_signal() -> None:
    content = "<private>\nwe decided to move the office\n</private>\nwe decided to keep the plan"
    assert [s["text"] for s in scan_messages([{"line": 1, "role": "user", "content": content}], "t.jsonl")] == [
        "we decided to keep the plan"
    ]


def test_a_session_summary_holds_no_credential() -> None:
    summary = extract_summary([{"line": 1, "role": "user", "content": f"we decided to use {SHAPES[0]} here"}])
    assert summary["decisions"] and BODY[:16] not in json.dumps(summary)


def _transcript(path: pathlib.Path, word: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"role": "user", "content": f"we decided to adopt the {word} plan"}) + "\n", encoding="utf-8")
    return path


def _end_session(ws: str, home: pathlib.Path, stdin: str) -> subprocess.CompletedProcess[str]:
    config = pathlib.Path(ws) / "mind-mem.json"
    data = json.loads(config.read_text(encoding="utf-8"))
    config.write_text(json.dumps({**data, "auto_ingest": {"enabled": True}}), encoding="utf-8")
    # USERPROFILE: the home of a Windows program, which does not read HOME
    env = {**os.environ, "HOME": str(home), "USERPROFILE": str(home), "MIND_MEM_WORKSPACE": ws, "PYTHONPATH": str(ROOT / "src")}
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env["PATH"]
    # the bash of PATH: for the bare name, Windows takes the WSL starter in System32 first
    hook = [shutil.which("bash") or "bash", str(ROOT / "hooks" / "session-end.sh")]
    # the output is read to its end, which is the end of the jobs that the hook leaves behind
    return subprocess.run(hook, input=stdin, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)


def test_the_session_end_hook_reads_the_transcript_it_is_given(ws: str, tmp_path: pathlib.Path) -> None:
    home = tmp_path / "home"
    own = _transcript(home / ".claude" / "projects" / "own" / "a.jsonl", "own")
    os.utime(own, (time.time() - 60, time.time() - 60))
    _transcript(home / ".claude" / "projects" / "other" / "b.jsonl", "neighbour")
    done = _end_session(ws, home, json.dumps({"transcript_path": str(own)}))
    assert done.returncode == 0, done.stderr
    assert "own plan" in _stored(ws) and "neighbour" not in _stored(ws)


@pytest.mark.parametrize("stdin", ["", "no json", "{}", '{"transcript_path": 7}', '{"transcript_path": "/no/such.jsonl"}'])
def test_the_session_end_hook_reads_no_transcript_without_a_name(ws: str, tmp_path: pathlib.Path, stdin: str) -> None:
    home = tmp_path / "home"
    _transcript(home / ".claude" / "projects" / "other" / "b.jsonl", "neighbour")
    done = _end_session(ws, home, stdin)
    assert done.returncode == 0, done.stderr
    assert "neighbour" not in _stored(ws)
    assert "no transcript named" in done.stderr
