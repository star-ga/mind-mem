# Copyright 2026 STARGA, Inc.
"""A dry run leaves every byte and every folder under the test folder as it was.

The test hashes every file and records the modification time of every file and
folder under the test folder (the workspace, the transcript and the home
folder) before and after a dry run of the summary CLI, the capture CLI and the
corpus bootstrap. A lock file made and removed again changes the time of its
folder. It does so for a transcript that is new and for one that a real run
already summarised, in an initialised workspace and in an empty folder, and
again with the summary folder read-only (mode 0555): a dry run takes no lock
and writes nothing, so it must not raise there. The real run is the positive
control: the same record must see its writes.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from mind_mem import bootstrap_corpus, session_summarizer, transcript_capture
from mind_mem.init_workspace import init

_ENTRIES = ("summary_cli", "capture_cli", "bootstrap")


def _tree(root: str) -> dict[str, str]:
    """Every folder and file under *root*, with *root*: its modification time and, for a file, the SHA-256 of its bytes."""
    found: dict[str, str] = {".": f"folder {os.stat(root).st_mtime_ns}"}
    for folder, folders, files in os.walk(root):
        for name in folders:
            path = os.path.join(folder, name)
            found[os.path.relpath(path, root)] = f"folder {os.stat(path).st_mtime_ns}"
        for name in files:
            path = os.path.join(folder, name)
            with open(path, "rb") as handle:
                found[os.path.relpath(path, root)] = f"{hashlib.sha256(handle.read()).hexdigest()} {os.stat(path).st_mtime_ns}"
    return found


@contextmanager
def _summary_folder(workspace: str, mode: str) -> Iterator[None]:
    """With *mode* "read-only", the summary folder is mode 0555 for the block; its mode comes back after."""
    folder = os.path.join(workspace, "summaries", "daily")
    if mode != "read-only":
        yield
        return
    assert os.path.isdir(folder), "the read-only case needs the summary folder"
    os.chmod(folder, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    try:
        if os.access(folder, os.W_OK):  # the control: the mode must refuse a create
            pytest.skip("this user can write to a mode 0555 folder")
        yield
    finally:
        os.chmod(folder, stat.S_IRWXU)


def _changes(before: dict[str, str], after: dict[str, str]) -> list[str]:
    return sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))


def _setup(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, kind: str) -> tuple[str, str]:
    workspace, transcript, home = str(tmp_path / "ws"), str(tmp_path / "t.jsonl"), tmp_path / "home"
    if kind == "initialised":
        init(workspace)
    else:
        os.mkdir(workspace)
    turns = [f"We decided to use Engine{k} for the build of ./src/part{k}.py today." for k in range(5)]
    with open(transcript, "w", encoding="utf-8", newline="") as handle:
        handle.write("".join(json.dumps({"role": "user", "content": text}) + "\r\n" for text in turns))
    (home / ".claude").mkdir(parents=True)
    (home / "CLAUDE.md").write_text("# Notes\n\n- We decided to use Postgres for the store.\n", encoding="utf-8")
    (home / ".claude" / "MEMORY.md").write_text("- Always use the gate for writes.\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(bootstrap_corpus, "find_recent_transcripts", lambda days: [transcript])
    return workspace, transcript


def _run(entry: str, workspace: str, transcript: str, monkeypatch: pytest.MonkeyPatch, *, dry_run: bool) -> None:
    flag = ["--dry-run"] if dry_run else []
    if entry == "summary_cli":
        monkeypatch.setattr(sys, "argv", ["session_summarizer", workspace, "--transcript", transcript] + flag)
        session_summarizer.main()
    elif entry == "capture_cli":
        monkeypatch.setattr(sys, "argv", ["transcript_capture", workspace, "--transcript", transcript] + flag)
        transcript_capture.main()
    else:
        bootstrap_corpus.run_bootstrap(workspace, dry_run=dry_run, out=io.StringIO())


@pytest.mark.parametrize(("kind", "mode"), [("initialised", "writable"), ("initialised", "read-only"), ("empty", "writable")])
@pytest.mark.parametrize("entry", _ENTRIES)
def test_a_dry_run_of_a_new_transcript_changes_no_byte(entry, kind, mode, tmp_path, monkeypatch, capsys) -> None:
    workspace, transcript = _setup(tmp_path, monkeypatch, kind)
    with _summary_folder(workspace, mode):
        before = _tree(str(tmp_path))
        _run(entry, workspace, transcript, monkeypatch, dry_run=True)
        assert _changes(before, _tree(str(tmp_path))) == []
    printed = capsys.readouterr().out
    want = "decision" if entry == "capture_cli" else "Would write"
    assert want in printed, "the positive control: the dry run found what a real run writes"


@pytest.mark.parametrize("mode", ["writable", "read-only"])
@pytest.mark.parametrize("entry", _ENTRIES)
def test_a_dry_run_of_a_summarised_transcript_changes_no_byte(entry, mode, tmp_path, monkeypatch, capsys) -> None:
    workspace, transcript = _setup(tmp_path, monkeypatch, "initialised")
    first = _tree(str(tmp_path))
    _run(entry, workspace, transcript, monkeypatch, dry_run=False)
    before = _tree(str(tmp_path))
    assert _changes(first, before), "the positive control: the hash sees the writes of the real run"
    capsys.readouterr()
    with _summary_folder(workspace, mode):
        before = _tree(str(tmp_path))
        _run(entry, workspace, transcript, monkeypatch, dry_run=True)
        assert _changes(before, _tree(str(tmp_path))) == []
    if entry != "capture_cli":
        assert "Would write" not in capsys.readouterr().out, "a summarised transcript is a dedup skip"


@pytest.mark.parametrize("entry", ["summary_cli", "bootstrap"])
def test_a_second_real_run_of_a_summarised_transcript_adds_no_block(entry, tmp_path, monkeypatch) -> None:
    workspace, transcript = _setup(tmp_path, monkeypatch, "initialised")
    _run(entry, workspace, transcript, monkeypatch, dry_run=False)
    folder = os.path.join(workspace, "summaries", "daily")
    before = {name: open(os.path.join(folder, name), "rb").read() for name in os.listdir(folder)}
    assert any(b"TranscriptHash: " in data for data in before.values()), "the positive control: the first run wrote a block"
    _run(entry, workspace, transcript, monkeypatch, dry_run=False)
    assert {name: open(os.path.join(folder, name), "rb").read() for name in os.listdir(folder)} == before


def test_the_record_sees_a_lock_file_made_and_removed(tmp_path, monkeypatch) -> None:
    """The control of the folder times: a file made and removed again leaves its folder changed."""
    workspace, _ = _setup(tmp_path, monkeypatch, "initialised")
    folder = os.path.join(workspace, "summaries", "daily")
    os.utime(folder, ns=(0, 0))
    before = _tree(str(tmp_path))
    open(os.path.join(folder, "x.lock"), "x", encoding="utf-8").close()
    os.unlink(os.path.join(folder, "x.lock"))
    assert _changes(before, _tree(str(tmp_path))) == [os.path.join("ws", "summaries", "daily")]
