"""A file with two names keeps the rows of each name in one live read.

The live read of a set of rows re-reads each source file once and keys its
rows by (namespace, source, id). It kept only the first spelling of a file
that two names reach (a link in the same namespace), so a row named by the
second spelling found no live row, and an admission that looked it up
withheld an active block. Each spelling of one real path now gets its rows,
and the file is still read once. A link into another namespace, and a
spelling that is no clean relative path, get none.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from mind_mem.content_lifecycle import content_identity, live_content_blocks

BLOCK = "[D-20260601-001]\nStatement: the decision stands\nStatus: active\nDate: 2026-06-01\n\n---\n"


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / "decisions").mkdir(parents=True)
    (root / "agents" / "bob" / "decisions").mkdir(parents=True)
    (root / "mind-mem.json").write_text(json.dumps({"recall": {"backend": "bm25"}}), encoding="utf-8")
    (root / "decisions" / "REAL.md").write_text(BLOCK, encoding="utf-8")
    os.symlink(root / "decisions" / "REAL.md", root / "decisions" / "ALIAS.md")
    os.symlink(root / "decisions" / "REAL.md", root / "agents" / "bob" / "decisions" / "ALIAS.md")
    return root


def _row(source: str) -> dict[str, str]:
    return {"_id": "D-20260601-001", "Status": "active", "_source_file": source}


def _live_for(ws: Path, sources: list[str]) -> dict[str, bool]:
    """For each source, whether one live read of all of them holds a row under that source's identity."""
    rows = [_row(s) for s in sources]
    live = live_content_blocks(str(ws), blocks=rows)
    return {s: (content_identity(r) in live) for s, r in zip(sources, rows)}


@pytest.mark.parametrize("order", ["real-first", "alias-first"])
def test_a_link_in_the_same_namespace_keeps_the_rows_of_each_name(ws: Path, order: str) -> None:
    sources = ["decisions/REAL.md", "decisions/ALIAS.md"]
    if order == "alias-first":
        sources.reverse()
    assert _live_for(ws, sources) == dict.fromkeys(sources, True)


def test_a_link_into_another_namespace_gets_no_row(ws: Path) -> None:
    assert _live_for(ws, ["decisions/REAL.md", "agents/bob/decisions/ALIAS.md"]) == {
        "decisions/REAL.md": True,
        "agents/bob/decisions/ALIAS.md": False,
    }


def test_a_backslash_spelling_is_the_same_name_and_a_dot_spelling_gets_no_row(ws: Path) -> None:
    found = _live_for(ws, ["decisions/REAL.md", "decisions\\ALIAS.md", "./decisions/ALIAS.md"])
    assert found == {"decisions/REAL.md": True, "decisions\\ALIAS.md": True, "./decisions/ALIAS.md": False}


def test_the_file_is_read_once_for_all_its_names(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import storage

    reads: list[str] = []
    real = storage._corpus_parse_fn

    def counting(*args, **kwargs):  # type: ignore[no-untyped-def]
        parse = real(*args, **kwargs)
        return lambda path: (reads.append(os.path.realpath(path)), parse(path))[1]

    monkeypatch.setattr(storage, "_corpus_parse_fn", counting)
    _live_for(ws, ["decisions/REAL.md", "decisions/ALIAS.md", "decisions\\ALIAS.md"])
    assert reads == [os.path.realpath(ws / "decisions" / "REAL.md")]


def test_each_live_row_carries_the_name_it_was_found_under(ws: Path) -> None:
    rows = [_row(s) for s in ["decisions/REAL.md", "decisions\\ALIAS.md"]]
    live = live_content_blocks(str(ws), blocks=rows)
    assert [live[content_identity(r)]["_source_file"] for r in rows] == ["decisions/REAL.md", "decisions/ALIAS.md"]
