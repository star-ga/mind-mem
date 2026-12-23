# Copyright 2026 STARGA, Inc.
"""The corpora of a workspace named as ``""`` (the working directory) are the corpora of its path.

A caller may name the workspace by an empty path while the process runs in it.
Each namespace corpus is then the same plain, writable Markdown corpus as for
the full path, in the same order, so an erase plan reads and writes the same files.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mind_mem.block_store import MarkdownBlockStore
from mind_mem.derivation_corpora import corpora
from mind_mem.init_workspace import init

BID = "D-20260101-751"


def test_each_namespace_corpus_of_the_working_directory_is_a_plain_writable_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    init(str(ws))
    shared = ws / "shared" / "decisions"
    shared.mkdir(parents=True, exist_ok=True)
    (shared / "DECISIONS.md").write_text(f"[{BID}]\nType: Decision\nDate: 2026-01-01\nStatement: s\nStatus: active\n\n", encoding="utf-8")
    by_path = corpora(str(ws))
    assert any(corpus.namespace == "shared" for corpus in by_path), "premise: the workspace has a namespace corpus"
    monkeypatch.chdir(ws)
    by_cwd = corpora("")
    assert [(c.namespace, c.root, c.writable) for c in by_cwd] == [(c.namespace, c.root, c.writable) for c in by_path]
    assert all(type(c.store) is MarkdownBlockStore for c in by_cwd[1:])
