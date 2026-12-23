# Copyright 2026 STARGA, Inc.
"""One read and one bind for each row of a search.

The leg of a search binds each of its rows to the block that its file holds now,
and marks it so; the exit takes such a row with no second read of the file and no
second bind of its text, and binds each row that no leg bound. The read admission
stays at the exit for every row. A vector row whose block changed after the vector
build waits for the next build, and every door says so with one fixed sentence.
"""

from __future__ import annotations

import builtins
import io
import json
import os
import re
from pathlib import Path
from typing import Any

import pytest
from _search_exits import BACKENDS, CHANGES, DECISIONS, KEPT, NEW, OTHER, QUERY, SRC, TEXT, blk, make, shown

from mind_mem import search_exits, sqlite_index, vector_row_source
from mind_mem.bound_rows import block_of
from mind_mem.hybrid_recall import HybridBackend
from mind_mem.recall_vector import VectorBackend
from mind_mem.storage.corpus_files import starts_once


def _opens(root: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each open of a Markdown file of *root* from now on, by its path in the workspace."""
    seen: list[str] = []
    real = builtins.open

    def counting(file: Any, *args: Any, **kwargs: Any) -> Any:
        path = os.fspath(file) if isinstance(file, (str, os.PathLike)) else ""
        if path.endswith(".md") and os.path.realpath(path).startswith(os.path.realpath(root) + os.sep):
            seen.append(os.path.relpath(os.path.realpath(path), os.path.realpath(root)).replace(os.sep, "/"))
        return real(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", counting)
    monkeypatch.setattr(io, "open", counting)
    return seen


def test_the_exit_takes_a_row_of_the_full_text_leg_with_no_second_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make(tmp_path, monkeypatch, "sqlite")
    hits = sqlite_index.query_index(root, QUERY, limit=10)
    assert hits and all(block_of(hit) is not None for hit in hits)
    opened = _opens(root, monkeypatch)
    kept = search_exits.current_rows(hits, root)
    assert opened == [] and [id(r) for r in kept] == [id(r) for r in hits]


@pytest.mark.parametrize("copy", ["dict", "json"], ids=["a copy of a bound row", "a row parsed from its text"])
def test_a_row_that_no_leg_marked_is_read_and_bound_at_the_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, copy: str) -> None:
    root = make(tmp_path, monkeypatch, "sqlite")
    hits = sqlite_index.query_index(root, QUERY, limit=10)
    rows = [dict(h) for h in hits] if copy == "dict" else json.loads(json.dumps(hits))
    assert all(block_of(r) is None for r in rows)
    CHANGES["edit"](root)
    opened = _opens(root, monkeypatch)
    kept = shown(search_exits.current_rows(rows, root))
    assert DECISIONS in opened and NEW in kept[SRC]  # the exit read the file and took the current text


def test_the_exit_runs_the_read_admission_on_a_row_that_its_leg_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make(tmp_path, monkeypatch, "local")
    Path(root, DECISIONS).write_text(blk(SRC).replace("active", "pending") + blk(KEPT), encoding="utf-8")
    VectorBackend(BACKENDS["local"]).index(root)
    hits = VectorBackend(BACKENDS["local"]).search(root, QUERY, 10)
    assert block_of(next(h for h in hits if h["_id"] == SRC)) is not None
    assert SRC not in shown(search_exits.current_rows(hits, root))
    assert SRC in shown(search_exits.current_rows(hits, root, allow=frozenset({"pending"})))


@pytest.mark.parametrize("backend", ["local", "sqlite_vec"])
def test_an_edited_block_is_named_then_comes_back_with_its_new_score_after_the_next_vector_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    root = make(tmp_path, monkeypatch, backend)
    vector = VectorBackend(BACKENDS[backend])
    before = {h["_id"]: h["score"] for h in vector.search(root, QUERY, 10)}
    CHANGES["edit"](root)
    withheld = vector.search(root, QUERY, 10)
    assert SRC not in shown(withheld) and vector_row_source.changed_note(withheld) == vector_row_source.CHANGED_SENTENCE
    vector.index(root)
    back = vector.search(root, QUERY, 10)
    assert NEW in shown(back)[SRC] and vector_row_source.changed_note(back) is None
    assert {h["_id"]: h["score"] for h in back}[SRC] != before[SRC]  # the score of the new text, not the old one


def test_an_empty_vector_answer_with_a_changed_block_is_partial_and_not_nothing_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from mind_mem import recall_vector

    root = make(tmp_path, monkeypatch, "local")
    for path in (DECISIONS, "tasks/TASKS.md"):  # every block changes: no vector row binds
        text = Path(root, path).read_text(encoding="utf-8")
        Path(root, path).write_text(re.sub(r"Statement: ", "Statement: changed ", text), encoding="utf-8")
    hits = VectorBackend(BACKENDS["local"]).search(root, QUERY, 10)
    assert list(hits) == [] and vector_row_source.changed_note(hits) == vector_row_source.CHANGED_SENTENCE
    monkeypatch.setattr("sys.argv", ["recall_vector", "--query", QUERY, "--workspace", root])
    recall_vector.main()
    out = capsys.readouterr()
    assert "No results found." not in out.out and vector_row_source.CHANGED_SENTENCE in out.err


def test_the_hybrid_search_serves_an_edited_block_by_its_words_with_no_vector_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make(tmp_path, monkeypatch, "hybrid")
    CHANGES["edit"](root)
    fused = HybridBackend(BACKENDS["hybrid"]).search(QUERY, root)
    assert NEW in shown(fused)[SRC] and vector_row_source.changed_note(fused) == vector_row_source.CHANGED_SENTENCE
    monkeypatch.setattr(HybridBackend, "_vector_search", lambda *_a, **_k: [])
    words_only = HybridBackend(BACKENDS["hybrid"]).search(QUERY, root)
    assert {h["_id"]: h["score"] for h in fused}[SRC] == {h["_id"]: h["score"] for h in words_only}[SRC]


def test_the_mcp_recall_door_gives_the_one_sentence_with_no_number(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import _recall_impl

    root = make(tmp_path, monkeypatch, "local")
    CHANGES["edit"](root)
    with use_workspace(root):
        envelope = json.loads(_recall_impl(QUERY, backend="hybrid"))
    marker = envelope.get("degraded") or {}
    assert vector_row_source.CHANGED in str(marker.get("reason", "")).split(",")
    assert not re.search(r"\d", vector_row_source.CHANGED_SENTENCE.split(":")[0])  # the same words for a bound agent too
    assert TEXT[SRC] not in json.dumps(envelope)


def test_one_indexed_search_opens_each_corpus_file_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make(tmp_path, monkeypatch, "sqlite")
    opened = _opens(root, monkeypatch)
    with starts_once(root):
        rows = search_exits.current_rows(sqlite_index.query_index(root, QUERY, limit=10), root)
    assert {KEPT, OTHER, SRC} <= set(shown(rows))
    assert len(opened) == len(set(opened)), sorted(opened)


def test_the_exit_binds_no_row_a_second_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make(tmp_path, monkeypatch, "local")
    hits = VectorBackend(BACKENDS["local"]).search(root, QUERY, 10)
    binds: list[str] = []
    real = search_exits._with_current_fields
    monkeypatch.setattr(search_exits, "_with_current_fields", lambda row, block: (binds.append(row["_id"]), real(row, block))[1])
    assert set(shown(search_exits.current_rows(hits, root))) == {SRC, KEPT, OTHER, "D-20260101-002"} and binds == []


@pytest.mark.parametrize("end", [b"\r\n", b"\r"], ids=["windows", "old mac"])
def test_a_file_with_other_line_ends_gives_the_same_rows_from_the_bytes_the_search_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, end: bytes
) -> None:
    root = make(tmp_path, monkeypatch, "sqlite")
    path = Path(root, DECISIONS)
    path.write_bytes(path.read_bytes().replace(b"\n", end))
    sqlite_index.build_index(root)
    hits = {h["_id"]: h for h in sqlite_index.query_index(root, QUERY, limit=10)}
    assert {SRC, KEPT} <= set(hits) and all(block_of(hits[i]) is not None for i in (SRC, KEPT))
    assert "\r" not in json.dumps(hits[SRC]) and hits[SRC]["excerpt"].endswith(TEXT[SRC])


def test_the_note_names_the_vector_build_of_the_workspace_as_a_command_to_paste(tmp_path: Path) -> None:
    from mind_mem.module_spawn import module_command

    ws = str(tmp_path / "a workspace")
    message = vector_row_source.changed_message(ws)
    assert message.startswith(vector_row_source.CHANGED_SENTENCE)
    assert all(part in message for part in module_command("mind_mem.recall_vector", "--index", "--workspace", ws).argv[1:])
    marked = vector_row_source.all_withheld([], 1, 1, ws)
    assert marked.degraded["message"] == message  # type: ignore[attr-defined]
