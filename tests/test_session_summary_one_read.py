# Copyright 2026 STARGA, Inc.
"""A summary's TranscriptHash describes the bytes it summarised.

A summary that parses the transcript in one read and hashes it in another can
record the digest of content it never summarised, when the file changes in
between. Its dedup key then misses the next summary of the summarised content.
The hook below gives every later read of the transcript a new version of the
file, so a second read is visible whatever function makes it.
"""

from __future__ import annotations

import builtins
import hashlib
import inspect
import io
import json
import os
import re
import sys
from typing import Any

import pytest

from mind_mem import bootstrap_corpus, governance_gate, session_summarizer
from mind_mem.init_workspace import init
from mind_mem.session_summarizer import file_hash
from mind_mem.transcript_capture import parse_transcript, read_transcript


def _content(version: int) -> bytes:
    turns = [
        ("user", f"We decided to ship Version{version} on friday."),
        ("assistant", f"OK, Version{version} ships friday; task: write the notes."),
        ("user", f"Also decide the Version{version} rollout plan."),
    ]
    return "".join(json.dumps({"role": r, "content": c}) + "\n" for r, c in turns).encode()


def _digest(data: bytes) -> str:
    return hashlib.sha256(data[:65536]).hexdigest()[:16]


def _blocks(workspace: str) -> list[str]:
    folder = os.path.join(workspace, "summaries", "daily")
    text = "".join(open(os.path.join(folder, n), encoding="utf-8").read() for n in sorted(os.listdir(folder)))
    return re.findall(r"^\[SESS-\d{8}-\d{3}\].*?(?=^---$)", text, re.M | re.S)


def _new_version_on_each_reread(monkeypatch: pytest.MonkeyPatch, target: str) -> list[int]:
    """Before the k-th read-open of *target* (k >= 2), write version k - 1 over it."""
    reads: list[int] = []
    real_open = builtins.open

    def spy_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if not isinstance(file, int) and os.path.abspath(os.fsdecode(file)) == target and "r" in mode and "+" not in mode:
            reads.append(1)
            if len(reads) >= 2:
                with real_open(target, "wb") as handle:
                    handle.write(_content(len(reads) - 1))
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(io, "open", spy_open)
    return reads


def _summarise(entry: str, workspace: str, transcript: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if entry == "cli":
        monkeypatch.setattr(sys, "argv", ["session_summarizer", workspace, "--transcript", transcript])
        session_summarizer.main()
        return
    monkeypatch.setattr(bootstrap_corpus, "find_recent_transcripts", lambda days: [transcript])
    out = io.StringIO()
    bootstrap_corpus._phase_transcripts(workspace, dry_run=False, max_transcripts=0, today="2026-01-01", entity_text=[], out=out)


@pytest.mark.parametrize("entry", ["cli", "bootstrap"])
def test_the_block_hash_is_the_digest_of_the_summarised_bytes(entry, tmp_path, monkeypatch) -> None:
    workspace, transcript = str(tmp_path / "ws"), str(tmp_path / "t.jsonl")
    init(workspace)
    with open(transcript, "wb") as handle:
        handle.write(_content(0))
    with monkeypatch.context() as patch:
        reads = _new_version_on_each_reread(patch, transcript)
        _summarise(entry, workspace, transcript, patch)
    assert reads, "the summary never read the transcript"
    [block] = _blocks(workspace)
    recorded = re.search(r"^TranscriptHash: (\w+)$", block, re.M)
    assert recorded is not None, block
    summarised = sorted(set(re.findall(r"Version(\d+)", block)))
    assert len(summarised) == 1, ("the block mixes transcript versions", summarised, block)
    version = int(summarised[0])
    assert recorded.group(1) == _digest(_content(version)), (
        f"the block summarises version {version} but records the digest of other bytes",
        {v: _digest(_content(v)) for v in range(len(reads))},
        block,
    )

    with open(transcript, "wb") as handle:  # the summarised content again, read with no hook
        handle.write(_content(version))
    _summarise(entry, workspace, transcript, monkeypatch)
    assert len(_blocks(workspace)) == 1, "a second summary of the summarised content missed the dedup"


def test_read_transcript_parses_and_hashes_like_the_two_read_path(tmp_path) -> None:
    """One read gives the messages of ``parse_transcript`` and the digest of ``file_hash``."""
    path = tmp_path / "t.jsonl"
    lines = [
        json.dumps({"role": "user", "content": "line sep stays one message"}, ensure_ascii=False),
        "not json",
        json.dumps({"message": {"role": "assistant", "content": [{"type": "text", "text": "nested"}]}}),
    ]
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode() + b"x" * 70000)
    messages, digest = read_transcript(str(path))
    assert messages == parse_transcript(str(path))
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert digest == file_hash(str(path)) == _digest(path.read_bytes())


def _workspace(tmp_path, version: int = 0) -> tuple[str, str]:
    workspace, transcript = str(tmp_path / "ws"), str(tmp_path / "t.jsonl")
    init(workspace)
    with open(transcript, "wb") as handle:
        handle.write(_content(version))
    return workspace, transcript


def _admissions(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record the arguments of every ``admit_block`` call."""
    seen: list[dict[str, Any]] = []
    real = governance_gate.GovernanceGate.admit_block

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(dict(inspect.signature(real).bind(self, *args, **kwargs).arguments))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(governance_gate.GovernanceGate, "admit_block", spy)
    return seen


def test_a_writer_that_lands_first_under_the_lock_is_deduplicated(tmp_path, monkeypatch) -> None:
    """Both dedup checks use the digest of the parsed bytes, not of the file as it is now."""
    workspace, transcript = _workspace(tmp_path)
    messages, digest = read_transcript(transcript)
    with open(transcript, "wb") as handle:  # the file changes after the parse
        handle.write(_content(1))
    real_lock, raced, started = session_summarizer.FileLock, [], []

    class OtherWriterFirst:
        """Before the first lock is taken, another writer lands the same summary."""

        def __init__(self, path: str) -> None:
            self._inner = real_lock(path)

        def __enter__(self) -> Any:
            if not started:
                started.append(True)
                raced.append(session_summarizer.write_summary(workspace, transcript, messages, transcript_hash=digest))
            return self._inner.__enter__()

        def __exit__(self, *exc: object) -> Any:
            return self._inner.__exit__(*exc)

    monkeypatch.setattr(session_summarizer, "FileLock", OtherWriterFirst)
    late = session_summarizer.write_summary(workspace, transcript, messages, transcript_hash=digest)
    assert raced[0] is not None and late is None, (raced, late)
    assert len(_blocks(workspace)) == 1, "the dedup under the lock missed a summary of the same parsed bytes"


def test_a_summary_of_older_bytes_is_written_after_one_of_newer_bytes(tmp_path) -> None:
    """A summary of other bytes than the file holds now is not skipped as a duplicate."""
    workspace, transcript = _workspace(tmp_path)
    old_messages, old_digest = read_transcript(transcript)
    with open(transcript, "wb") as handle:
        handle.write(_content(1))
    new_messages, new_digest = read_transcript(transcript)
    assert session_summarizer.write_summary(workspace, transcript, new_messages, transcript_hash=new_digest)
    assert session_summarizer.write_summary(workspace, transcript, old_messages, transcript_hash=old_digest)
    assert [re.findall(r"Version(\d+)", b)[0] for b in _blocks(workspace)] == ["1", "0"]


@pytest.mark.parametrize("entry", ["cli", "bootstrap"])
def test_every_recorded_hash_is_the_digest_of_the_summarised_bytes(entry, tmp_path, monkeypatch) -> None:
    """The admission metadata and the bootstrap block id use the one-read digest, as the block does."""
    workspace, transcript = _workspace(tmp_path)
    with monkeypatch.context() as patch:
        admissions = _admissions(patch)
        _new_version_on_each_reread(patch, transcript)
        _summarise(entry, workspace, transcript, patch)
    [block] = _blocks(workspace)
    want = _digest(_content(int(re.findall(r"Version(\d+)", block)[0])))
    recorded = [a["metadata"]["transcript_hash"] for a in admissions if "transcript_hash" in (a.get("metadata") or {})]
    assert recorded and set(recorded) == {want}, (want, recorded)
    if entry == "bootstrap":
        assert [a["block_id"] for a in admissions if a["block_id"].startswith("SESS-BOOTSTRAP-")] == [f"SESS-BOOTSTRAP-{want}"]


def test_the_bootstrap_dry_run_prints_the_digest_of_the_summarised_bytes(tmp_path, monkeypatch, capsys) -> None:
    workspace, transcript = _workspace(tmp_path)
    monkeypatch.setattr(bootstrap_corpus, "find_recent_transcripts", lambda days: [transcript])
    with monkeypatch.context() as patch:
        _new_version_on_each_reread(patch, transcript)
        bootstrap_corpus._phase_transcripts(
            workspace, dry_run=True, max_transcripts=0, today="2026-01-01", entity_text=[], out=io.StringIO()
        )
    printed = capsys.readouterr().out
    recorded = re.search(r"^TranscriptHash: (\w+)$", printed, re.M)
    versions = set(re.findall(r"Version(\d+)", printed))
    assert recorded is not None and len(versions) == 1, printed
    assert recorded.group(1) == _digest(_content(int(versions.pop()))), printed


def test_with_no_hash_given_the_transcript_is_hashed_in_one_read(tmp_path, monkeypatch) -> None:
    """The fallback for callers whose messages do not come from the file reads it once, for every record."""
    workspace, transcript = _workspace(tmp_path)
    messages = parse_transcript(transcript)
    with monkeypatch.context() as patch:
        admissions = _admissions(patch)
        reads = _new_version_on_each_reread(patch, transcript)
        assert session_summarizer.write_summary(workspace, transcript, messages)
    assert len(reads) == 1, f"write_summary read the transcript {len(reads)} times"
    [block] = _blocks(workspace)
    assert re.search(r"^TranscriptHash: (\w+)$", block, re.M).group(1) == _digest(_content(0))  # type: ignore[union-attr]
    assert [a["metadata"]["transcript_hash"] for a in admissions] == [_digest(_content(0))]
    assert session_summarizer.write_summary(workspace, transcript, messages) is None, "the fallback digest missed the dedup"
