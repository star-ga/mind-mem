# Copyright 2026 STARGA, Inc.
"""Every transcript reader equals an independent reference on a seeded corpus.

The corpus (``_transcript_corpus``) holds 320 generated files, two of them
over 16 MiB with messages after 8 MiB and at the very end, and 11 files that
test the JSON grammar of one line and the role and content text a reader keeps
as written (``_transcript_grammar``). The reference
(``_transcript_reference``) shares no code with ``mind_mem``. For each file,
``read_transcript``, ``parse_transcript``, the summary CLI and the bootstrap
transcript phase must give what the reference gives: the messages, their
count, the digest, or the decode error. Each run goes through the read hook
(``_transcript_hook``), which renames, rewrites, appends to, truncates or
unlinks the file during the read. The expected result is the reference result
for the bytes a whole read of the one open returns (it follows from the hook
mode), so a second read of the file, or a read that stops early, shows.
"""

from __future__ import annotations

import collections
import copy
import io
import json
import os
import random
import re
import sys
from dataclasses import dataclass, field
from typing import Any

import pytest
from _transcript_corpus import CASES, Case, generate
from _transcript_hook import MODES, ReadHook
from _transcript_reference import Expected, reference_read

from mind_mem import bootstrap_corpus, session_summarizer
from mind_mem.init_workspace import init
from mind_mem.transcript_capture import parse_transcript, read_transcript, scan_messages

CHUNKS = 8
_ENTRIES = ("read", "parse", "cli", "bootstrap")
_REPLACEMENT = "".join(
    json.dumps({"role": "user", "content": f"Replacement Version9 row {k}: we decided to use Other{k}"}) + "\n" for k in range(250)
).encode()
#: Each feature and the least number of cases that must carry it.
_REQUIRED = {
    "encoded_surrogate": 5,
    "decomposed_raw": 50,
    "composed_raw": 50,
    "line_over_1mib": 10,
    "file_over_2mib": 10,
    "messages_after_2mib": 10,
    "up_to_5_messages": 20,
    "over_400_messages": 10,
    "lf": 30,
    "crlf": 30,
    "cr": 30,
    "mixed": 30,
    "bom": 20,
    "invalid": 30,
    "empty_lines": 50,
    "char_across_64k": 5,
    "unicode_padding": 30,
    "no_final_newline": 10,
    "separator_raw": 50,
    "empty_file": 1,
    "lone_surrogate": 10,
    "file_over_16mib": 2,
    "messages_after_8mib": 2,
    "message_at_the_end": 2,
    "over_16000_lines": 1,
    "json_raw_control": 2,
    "json_duplicate_key": 2,
    "json_nan_infinity": 2,
    "json_big_number": 2,
    "json_non_ascii": 2,
    "json_nested_content": 2,
    "json_whitespace": 2,
    "json_top_level_non_object": 2,
    "json_role_text": 2,
    "json_content_text": 2,
}


@dataclass
class _Outcome:
    value: Any = None
    error: BaseException | None = None
    summarised: list[list[dict]] = field(default_factory=list)
    entity_text: list[str] = field(default_factory=list)
    printed: str = ""


def _write(path: str, data: bytes) -> None:
    with open(path, "wb") as handle:
        handle.write(data)


def _run(entry: str, path: str, workspace: str, patch: pytest.MonkeyPatch, capsys: Any, *, dry_run: bool = True) -> _Outcome:
    """Run one entry on *path*; spy on the messages it summarises."""
    out = _Outcome()
    real_extract = session_summarizer.extract_summary

    def spy(messages: list[dict]) -> dict:
        out.summarised.append(copy.deepcopy(messages))
        return real_extract(messages)

    patch.setattr(session_summarizer, "extract_summary", spy)
    patch.setattr(bootstrap_corpus, "find_recent_transcripts", lambda days: [path])
    capsys.readouterr()
    try:
        if entry == "read":
            out.value = read_transcript(path)
        elif entry == "parse":
            out.value = parse_transcript(path)
        elif entry == "cli":
            patch.setattr(sys, "argv", ["session_summarizer", workspace, "--transcript", path] + (["--dry-run"] if dry_run else []))
            session_summarizer.main()
        else:
            out.value = bootstrap_corpus._phase_transcripts(
                workspace, dry_run=dry_run, max_transcripts=0, today="2026-01-01", entity_text=out.entity_text, out=io.StringIO()
            )
    except Exception as exc:  # noqa: BLE001 - every raise is compared with the reference
        out.error = exc
    out.printed = capsys.readouterr().out
    return out


def _compare(entry: str, got: _Outcome, want: Expected, path: str) -> list[str]:
    if want.error is not None:
        return [] if isinstance(got.error, want.error) else [f"{entry}: expected {want.error.__name__}, got {got.error!r}"]
    if got.error is not None:
        return [f"{entry}: raised {got.error!r}"]
    messages = list(want.messages)
    if entry == "read":
        return [] if got.value == (messages, want.digest) else [f"read: messages or digest differ ({len(got.value[0])} vs {len(messages)})"]
    if entry == "parse":
        return [] if got.value == messages else [f"parse: {len(got.value)} messages vs {len(messages)}"]
    problems = []
    if got.summarised != ([messages] if messages else []):
        problems.append(f"{entry}: summarised {[len(m) for m in got.summarised]} vs {len(messages)} reference messages")
    full = len(messages) >= 3
    hashes = re.findall(r"^TranscriptHash: (\w+)$", got.printed, re.M)
    counts = re.findall(r"^Messages: (\d+)$", got.printed, re.M)
    if (hashes, counts) != (([want.digest], [str(len(messages))]) if full else ([], [])):
        problems.append(f"{entry}: printed hash {hashes} count {counts}, reference {want.digest} {len(messages)}")
    if entry == "cli":
        line = f"Summaries: {int(full)} written, {int(bool(messages) and not full)} skipped"
        if line not in got.printed:
            problems.append(f"cli: no line {line!r}")
    else:
        signals = len(scan_messages(messages, path))
        if got.value != (1, signals, 0, int(full)):
            problems.append(f"bootstrap: returned {got.value}, reference (1, {signals}, 0, {int(full)})")
        if got.entity_text != ([" ".join(m["content"] for m in messages[:50])] if messages else []):
            problems.append("bootstrap: the entity text is not the first 50 reference messages")
    return problems


def _check_case(case: Case, folder: str, workspace: str, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> tuple[list[str], int]:
    """Problems of one case, and how many of its runs left other bytes on disk than the read returned."""
    path, side = os.path.join(folder, "t.jsonl"), os.path.join(folder, "side.jsonl")
    _write(path, case.data)
    built = reference_read(path)
    problems = []
    if built.error is None and "invalid" not in case.features and tuple(m["line"] for m in built.messages) != case.message_lines:
        problems.append("the reference differs from the construction")
    pick, moved = random.Random(f"hook:{case.index}"), 0
    for entry in _ENTRIES:
        _write(path, case.data)
        hook = ReadHook(path, pick.choice(MODES), _REPLACEMENT)
        with monkeypatch.context() as patch:
            hook.install(patch)
            got = _run(entry, path, workspace, patch, capsys)
        if hook.opens != 1:
            problems.append(f"{entry} [{hook.mode}]: {hook.opens} opens of the transcript, not 1")
            continue
        whole = hook.whole_read(case.data)
        _write(side, whole)
        want = reference_read(side)
        if not whole.startswith(hook.recorded) or (want.error is None and hook.recorded != whole):
            problems.append(f"{entry} [{hook.mode}]: read {len(hook.recorded)} bytes, the one open holds {len(whole)}")
        moved += not os.path.exists(path) or open(path, "rb").read() != whole
        problems += [f"{p} [{hook.mode}]" for p in _compare(entry, got, want, path)]
    return problems, moved


@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_every_reader_equals_the_reference(chunk, tmp_path, monkeypatch, capsys) -> None:
    workspace = str(tmp_path / "ws")
    init(workspace)
    problems: list[str] = []
    moved = 0
    for index in range(chunk, CASES, CHUNKS):
        case_problems, case_moved = _check_case(generate(index), str(tmp_path), workspace, monkeypatch, capsys)
        problems += [f"case {index}: {p}" for p in case_problems]
        moved += case_moved
    assert not problems, "\n".join(problems[:25])
    assert moved >= 10, "the positive control: the hook changed the file under the read"


@pytest.mark.parametrize("index", range(0, CASES, 20))
def test_a_written_summary_records_the_reference_of_the_one_read(index, tmp_path, monkeypatch, capsys) -> None:
    case = generate(index)
    workspace, path, side = str(tmp_path / "ws"), str(tmp_path / "t.jsonl"), str(tmp_path / "side.jsonl")
    init(workspace)
    _write(path, case.data)
    hook = ReadHook(path, random.Random(f"write:{index}").choice(MODES), _REPLACEMENT)
    with monkeypatch.context() as patch:
        hook.install(patch)
        got = _run("cli", path, workspace, patch, capsys, dry_run=False)
    _write(side, hook.whole_read(case.data))
    want = reference_read(side)
    assert hook.opens == 1
    if want.error is not None:
        assert isinstance(got.error, want.error), got.error
        return
    assert got.error is None, got.error
    messages = list(want.messages)
    assert got.summarised == ([messages] if messages else [])
    folder = os.path.join(workspace, "summaries", "daily")
    written = "".join(open(os.path.join(folder, n), encoding="utf-8").read() for n in sorted(os.listdir(folder)))
    full = len(messages) >= 3
    assert re.findall(r"^TranscriptHash: (\w+)$", written, re.M) == ([want.digest] if full else [])
    assert re.findall(r"^Messages: (\d+)$", written, re.M) == ([str(len(messages))] if full else [])


def test_the_corpus_covers_every_class(tmp_path) -> None:
    tally: collections.Counter[str] = collections.Counter()
    raised = 0
    path = str(tmp_path / "t.jsonl")
    for index in range(CASES):
        case = generate(index)
        tally.update(case.features)
        _write(path, case.data)
        raised += reference_read(path).error is not None
    short = {name: tally[name] for name, least in _REQUIRED.items() if tally[name] < least}
    assert CASES >= 331 and not short, short
    assert 30 <= raised <= CASES - 200, raised


_ROW = b'{"role": "user", "content": "We decided to use the first rows"}\n'


@pytest.mark.parametrize(
    ("tail", "appended"),
    [
        (b'{"role": "user", "content": "We decided to use a cut', b' line"}\n' + _REPLACEMENT),
        (b'{"role": "user", "content": "We decided to use a CR line"}\r', b"\n" + _REPLACEMENT),
    ],
    ids=["cut_line", "cr_then_lf"],
)
def test_the_read_ends_at_the_first_end_of_file(tail, appended, tmp_path, monkeypatch) -> None:
    """A writer appends just as the read reaches the end: the read takes none of those bytes."""
    path, side = str(tmp_path / "t.jsonl"), str(tmp_path / "side.jsonl")
    data = _ROW * 3 + tail
    _write(path, data)
    hook = ReadHook(path, "append@eof", appended)
    with monkeypatch.context() as patch:
        hook.install(patch)
        messages, digest = read_transcript(path)
    assert hook.changed, "the positive control: the hook appended at the end of the file"
    assert hook.recorded == data == hook.whole_read(data), "the read asked for bytes after the end of the file"
    _write(side, data)
    want = reference_read(side)
    assert (messages, digest) == (list(want.messages), want.digest)
