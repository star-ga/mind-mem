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
import io
import json
import os
import re
import sys
from typing import Any

import pytest

from mind_mem import bootstrap_corpus, session_summarizer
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
