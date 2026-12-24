# Copyright 2026 STARGA, Inc.
"""Every record of a transcript run describes the bytes of its one read.

The hook wraps ``read_transcript`` where the caller looks it up. It writes a
new version of the file just before the real read and another just after it.
A second read made with any interface (a plain open, a raw file object, an
os-level descriptor, a memory map) then sees other bytes than the real read
returned, so a hash, a dedup check, a signal or an entity text taken from it
differs from the expected value. The tests do not watch how the file is opened.
"""

from __future__ import annotations

import copy
import errno
import hashlib
import io
import json
import os
import re
import sys
from typing import Any

import pytest

from mind_mem import bootstrap_corpus, governance_gate, sealed_text, session_summarizer
from mind_mem.init_workspace import init
from mind_mem.transcript_capture import parse_transcript, scan_messages

_BEFORE, _READ, _AFTER = 0, 1, 2  # the version on disk before the hook, at the real read, after it


def _content(version: int, count: int = 3) -> bytes:
    turns = [f"We decided to ship Version{version} part {k} on friday." for k in range(count)]
    return "".join(json.dumps({"role": "user", "content": text}) + "\n" for text in turns).encode()


def _digest(data: bytes) -> str:
    return hashlib.sha256(data[:65536]).hexdigest()[:16]


def _write(path: str, data: bytes) -> None:
    with open(path, "wb") as handle:
        handle.write(data)


def _blocks(workspace: str) -> list[str]:
    folder = os.path.join(workspace, "summaries", "daily")
    if not os.path.isdir(folder):
        return []
    text = "".join(open(os.path.join(folder, n), encoding="utf-8").read() for n in sorted(os.listdir(folder)))
    return re.findall(r"^\[SESS-\d{8}-\d{3}\].*?(?=^---$)", text, re.M | re.S)


class _Run:
    """One summary run with the hook on ``read_transcript`` and spies on every record it makes."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, module: Any, transcript: str) -> None:
        self.returned: list[tuple[list[dict], str]] = []
        self.signals: list[dict] = []
        self.admissions: list[dict[str, Any]] = []
        real_read, real_admit = module.read_transcript, governance_gate.GovernanceGate.admit_block
        real_append = bootstrap_corpus.append_signals

        def hooked_read(path: str) -> tuple[list[dict], str]:
            _write(transcript, _content(_READ))
            out = real_read(path)
            self.returned.append(out)
            _write(transcript, _content(_AFTER))
            return out

        def spy_admit(gate: Any, *args: Any, **kwargs: Any) -> Any:
            self.admissions.append(kwargs)
            return real_admit(gate, *args, **kwargs)

        def spy_append(workspace: str, signals: list[dict], *args: Any, **kwargs: Any) -> int:
            self.signals.extend(copy.deepcopy(signals))  # before the landing adds its fields
            return real_append(workspace, signals, *args, **kwargs)

        monkeypatch.setattr(module, "read_transcript", hooked_read)
        monkeypatch.setattr(governance_gate.GovernanceGate, "admit_block", spy_admit)
        monkeypatch.setattr(bootstrap_corpus, "append_signals", spy_append)


def _run(
    entry: str, workspace: str, transcript: str, monkeypatch: pytest.MonkeyPatch, entity_text: list[str], dry_run: bool = False
) -> None:
    if entry == "cli":
        argv = ["session_summarizer", workspace, "--transcript", transcript] + (["--dry-run"] if dry_run else [])
        monkeypatch.setattr(sys, "argv", argv)
        session_summarizer.main()
        return
    monkeypatch.setattr(bootstrap_corpus, "find_recent_transcripts", lambda days: [transcript])
    bootstrap_corpus._phase_transcripts(
        workspace, dry_run=dry_run, max_transcripts=0, today="2026-01-01", entity_text=entity_text, out=io.StringIO()
    )


def _setup(tmp_path: Any) -> tuple[str, str]:
    workspace, transcript = str(tmp_path / "ws"), str(tmp_path / "t.jsonl")
    init(workspace)
    _write(transcript, _content(_BEFORE))
    return workspace, transcript


_ENTRIES = [("cli", session_summarizer), ("bootstrap", bootstrap_corpus)]


@pytest.mark.parametrize(("entry", "module"), _ENTRIES)
def test_every_record_describes_the_bytes_of_the_real_read(entry, module, tmp_path, monkeypatch) -> None:
    workspace, transcript = _setup(tmp_path)
    entity_text: list[str] = []
    with monkeypatch.context() as patch:
        run = _Run(patch, module, transcript)
        _run(entry, workspace, transcript, patch, entity_text)
    [(messages, digest)] = run.returned
    want = _digest(_content(_READ))
    assert digest == want, "the positive control: the real read returned the version written just before it"
    [block] = _blocks(workspace)
    assert set(re.findall(r"Version(\d+)", block)) == {str(_READ)}, block
    assert re.search(r"^TranscriptHash: (\w+)$", block, re.M).group(1) == want  # type: ignore[union-attr]
    hashes = [a["metadata"]["transcript_hash"] for a in run.admissions if "transcript_hash" in (a.get("metadata") or {})]
    assert hashes and set(hashes) == {want}, hashes
    if entry == "bootstrap":
        ids = [a["block_id"] for a in run.admissions if a["block_id"].startswith("SESS-BOOTSTRAP-")]
        assert ids == [f"SESS-BOOTSTRAP-{want}"], ids
        transcript_signals = [s for s in run.signals if s.get("pattern") != "auto-capture-summary"]
        assert transcript_signals == scan_messages(messages, transcript) and len(transcript_signals) == 3
        assert entity_text == [" ".join(m["content"] for m in messages)]


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize(("entry", "module"), _ENTRIES)
def test_the_dedup_checks_the_bytes_of_the_real_read(entry, module, dry_run, tmp_path, monkeypatch, capsys) -> None:
    """A summary of the version the real read returns is already stored: the run writes and offers nothing."""
    workspace, transcript = _setup(tmp_path)
    _write(transcript, _content(_READ))
    _run(entry, workspace, transcript, monkeypatch, [])
    assert len(_blocks(workspace)) == 1, "the positive control: the first run wrote one block"
    capsys.readouterr()
    _write(transcript, _content(_BEFORE))
    with monkeypatch.context() as patch:
        run = _Run(patch, module, transcript)
        _run(entry, workspace, transcript, patch, [], dry_run=dry_run)
    assert len(run.returned) == 1
    assert len(_blocks(workspace)) == 1, "the dedup used other bytes than the real read returned"
    assert "Would write" not in capsys.readouterr().out, "the dry-run dedup used other bytes than the real read returned"


# -- a write error inside the bootstrap admission reaches the caller ----------------------------


def _bootstrap(workspace: str, transcript: str, monkeypatch: pytest.MonkeyPatch, *, dry_run: bool = False) -> Any:
    monkeypatch.setattr(bootstrap_corpus, "find_recent_transcripts", lambda days: [transcript])
    return bootstrap_corpus._phase_transcripts(
        workspace, dry_run=dry_run, max_transcripts=0, today="2026-01-01", entity_text=[], out=io.StringIO()
    )


@pytest.mark.parametrize("target", ["write_summary", "append_signals"])
def test_a_bootstrap_write_error_reaches_the_caller(target, tmp_path, monkeypatch) -> None:
    workspace, transcript = _setup(tmp_path)
    calls: list[int] = []

    def full_disk(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(bootstrap_corpus, target, full_disk)
    with pytest.raises(OSError) as caught:
        _bootstrap(workspace, transcript, monkeypatch)
    assert caught.value.errno == errno.ENOSPC and calls == [1]
    assert _blocks(workspace) == []


def test_a_summary_append_error_reaches_the_caller(tmp_path, monkeypatch) -> None:
    """The append inside ``write_summary`` fails: the error reaches the bootstrap caller, no id comes back."""
    workspace, transcript = _setup(tmp_path)
    real_open = open
    summary_dir = os.path.join(workspace, "summaries", "daily")

    def failing_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if "a" in mode and os.path.dirname(os.path.abspath(os.fsdecode(file))) == summary_dir:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(sealed_text, "open", failing_open, raising=False)  # the seam appends to a file that may be sealed
    with pytest.raises(OSError) as caught:
        _bootstrap(workspace, transcript, monkeypatch)
    assert caught.value.errno == errno.ENOSPC


# -- the bootstrap mines every message, not a prefix --------------------------------------------


@pytest.mark.parametrize("dry_run", [True, False])
def test_the_bootstrap_takes_signals_from_every_message(dry_run, tmp_path, monkeypatch, capsys) -> None:
    workspace, transcript = str(tmp_path / "ws"), str(tmp_path / "t.jsonl")
    init(workspace)
    _write(transcript, _content(0, count=200))
    every = scan_messages(parse_transcript(transcript), transcript)
    assert len(every) == 200, "the positive control: one signal per message"
    seen: list[dict] = []
    real_append = bootstrap_corpus.append_signals

    def spy_append(ws: str, signals: list[dict], *args: Any, **kwargs: Any) -> int:
        seen.extend(copy.deepcopy(signals))
        return real_append(ws, signals, *args, **kwargs)

    monkeypatch.setattr(bootstrap_corpus, "append_signals", spy_append)
    found, detected, _written, summaries = _bootstrap(workspace, transcript, monkeypatch, dry_run=dry_run)
    assert (found, detected, summaries) == (1, 200, 1)
    printed = capsys.readouterr().out if dry_run else "".join(_blocks(workspace))
    assert re.search(r"^Messages: 200$", printed, re.M), printed[:400]
    if not dry_run:
        mined = [s for s in seen if s.get("pattern") != "auto-capture-summary"]
        assert mined == every
        assert {s["line"] for s in mined} == set(range(1, 201))
