# Copyright 2026 STARGA, Inc.
"""Every door serves a vector row only as the block its file holds now gives it.

The hand-edit and legacy-index gates run through every door: the search, the
batch search, core recall, hybrid, MCP recall and both command lines. Each
served field comes from the current block, the speaker and dialogue id too,
and ``active_only`` reads the status of the current block, so an edited row
status never lets a block that is not active through. A sqlite-vec search
never asks ``vec0`` for more than its ``k`` limit, and still finds the active
rows past it. A remote row keeps its own branch: its date, line, type and file
come from the block and its digest stays for the admission. The withheld rows
of a search are logged in one warning with their count and their file and id
and no text, and counted under their own key in ``index_status``.
"""

from __future__ import annotations

import io
import json
import logging
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest
from test_vector_rows_bound import (  # noqa: F401
    EDITS,
    INTERNAL,
    WITHHELD,
    WORDS,
    _build,
    _configure,
    _decision,
    _edit_row,
    _fixed_embedder,
    _legacy,
    _two_blocks,
    opened,
)
from test_vector_rows_serve_current_text import DEC, FORMS, OLD, _block, _recall_cfg

from mind_mem import vector_row_source
from mind_mem.governance_gate import config_path_for, get_gate
from mind_mem.init_workspace import init
from mind_mem.spec_binding import SpecBindingManager
from mind_mem.storage import get_block_store

DOORS = ("search", "search_batch", "core recall", "hybrid", "mcp recall", "vector command line", "recall command line")


def _main(module: str, argv: list[str], monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    import importlib

    main = importlib.import_module(module).main
    monkeypatch.setattr(sys, "argv", [module, *argv])
    out = io.StringIO()
    with redirect_stdout(out):
        main()
    text = out.getvalue()
    reply = json.loads(text[text.index("[") if text.lstrip().startswith("[") else text.index("{") :])
    return reply.get("results", reply) if isinstance(reply, dict) else reply


def _door(door: str, ws: str, query: str, monkeypatch: pytest.MonkeyPatch, active_only: bool = False) -> list[dict]:
    from mind_mem.recall_vector import VectorBackend, search_batch

    if door == "search":
        return list(VectorBackend(_recall_cfg(ws)).search(ws, query, 5, active_only=active_only))
    if door == "search_batch":
        return list(search_batch(ws, query, limit=5, active_only=active_only, config=_recall_cfg(ws)))
    if door == "core recall":
        from mind_mem._recall_core import recall

        return list(recall(ws, query, limit=5, active_only=active_only))
    if door == "hybrid":
        from mind_mem.hybrid_recall import HybridBackend

        return list(HybridBackend(_recall_cfg(ws)).search(query, ws, limit=5, active_only=active_only))
    if door == "mcp recall":
        from mind_mem.mcp.infra.workspace import use_workspace
        from mind_mem.mcp.tools.recall import _recall_impl

        with use_workspace(ws):
            reply = json.loads(_recall_impl(query, backend="vector", active_only=active_only))
        return reply.get("results", []) if isinstance(reply, dict) else reply
    flags = ["--active-only"] if active_only else []
    if door == "vector command line":
        return _main("mind_mem.recall_vector", ["--workspace", ws, "--query", query, "--limit", "5", "--json", *flags], monkeypatch)
    return _main(
        "mind_mem._recall_core", ["--workspace", ws, "--query", query, "--limit", "5", "--json", "--backend", "auto", *flags], monkeypatch
    )


@pytest.mark.parametrize("door", [d for d in DOORS if d not in ("search", "core recall", "mcp recall")])
@pytest.mark.parametrize("edit", sorted(EDITS))
@pytest.mark.parametrize("form", FORMS)
def test_a_hand_edited_row_serves_no_edited_value_through_the_other_doors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str, edit: str, door: str
) -> None:
    ws = _two_blocks(tmp_path, form)
    _edit_row(ws, form, EDITS[edit])
    before = vector_row_source.withheld_count(ws)
    hits = _door(door, ws, OLD, monkeypatch)
    served = [h for h in hits if h.get("_id") == "D-20261201-001"]
    text = json.dumps(hits)
    assert "zebrafinch" not in text and "TASKS.md" not in text and "outside.md" not in text and "superseded" not in text
    assert not [h for h in hits for key in INTERNAL if key in h]
    if edit in WITHHELD and door != "hybrid":
        assert served == [] and vector_row_source.withheld_count(ws) > before
    elif edit in WITHHELD:
        assert vector_row_source.withheld_count(ws) > before  # the lexical leg may still find the block in its file
        assert all(h["excerpt"] == f"the {OLD} crane plan" for h in served)
    else:
        assert [(h["file"], h["status"]) for h in served] == [(DEC, "active")]


@pytest.mark.parametrize("door", DOORS)
@pytest.mark.parametrize("form", ["local index", "local rebuild"])
def test_a_hand_added_speaker_and_dialogue_id_are_not_served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str, door: str) -> None:
    ws = _two_blocks(tmp_path, form)
    _edit_row(ws, form, lambda row: row.update(speaker="zebrafinch", DiaID="zebradia"))
    text = json.dumps(_door(door, ws, OLD, monkeypatch))
    assert "zebrafinch" not in text and "zebradia" not in text


@pytest.mark.parametrize("door", DOORS)
@pytest.mark.parametrize("form", FORMS)
def test_active_only_reads_the_status_of_the_current_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str, door: str) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    _configure(ws, form)
    superseded = _block("D-20261201-001", f"the {OLD} crane plan").replace("Status: active", "Status: superseded")
    (Path(ws) / DEC).write_text(superseded + _block("D-20261201-002", f"the {OLD} harbour plan"), encoding="utf-8")
    _build(ws, form)
    _edit_row(ws, form, lambda row: row.update(status="active"))
    hits = _door(door, ws, OLD, monkeypatch, active_only=True)
    assert "D-20261201-001" not in [h.get("_id") for h in hits], hits


@pytest.mark.parametrize("door", DOORS)
@pytest.mark.parametrize("form", FORMS)
def test_an_index_with_no_digest_serves_nothing_from_the_vector_leg_through_each_door(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str, door: str
) -> None:
    ws = _two_blocks(tmp_path, form)
    text = (Path(ws) / DEC).read_text(encoding="utf-8")
    (Path(ws) / DEC).write_text(text.replace(f"the {OLD} crane plan", "the harrierroost crane plan"), encoding="utf-8")
    _legacy(ws, form)
    hits = _door(door, ws, OLD, monkeypatch)
    assert OLD not in json.dumps(hits)  # the stale row's text is never served


@pytest.mark.parametrize("form", FORMS)
def test_in_hybrid_each_of_five_governed_edits_is_found_by_its_new_word(tmp_path: Path, form: str) -> None:
    from mind_mem.hybrid_recall import HybridBackend

    ws = str(tmp_path / "ws")
    init(ws)
    _configure(ws, form, backend="hybrid")
    SpecBindingManager(config_path_for(ws)).rebind(config_path_for(ws))
    store = get_block_store(ws)
    for number, word in enumerate(WORDS, 1):
        with get_gate(ws).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
            store.write_block(_decision(number, f"The {word} team ships plan {number}."))
    _build(ws, form)
    for number in range(1, 6):
        with get_gate(ws).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
            store.write_block(_decision(number, f"The {WORDS[number - 1]}renamed group moved to plan {number + 100}."))
    for number in range(1, 6):
        word = f"{WORDS[number - 1]}renamed"
        hits = list(HybridBackend(_recall_cfg(ws)).search(word, ws, limit=5))
        found = [h for h in hits if h["_id"] == f"D-20261201-{number:03d}"]
        assert found and word in found[0]["excerpt"], (word, hits)


def test_a_sqlite_vec_search_past_the_k_limit_finds_the_active_rows(tmp_path: Path) -> None:
    from mind_mem.recall_vector import VectorBackend

    ws = str(tmp_path / "ws")
    init(ws)
    _configure(ws, "sqlite_vec")
    old = [_block(f"D-20261201-{n:04d}", f"harbour crane {n}").replace("Status: active", "Status: superseded") for n in range(4297)]
    new = [_block(f"D-20261202-{n:03d}", f"heron plan {n}") for n in range(3)]
    (Path(ws) / DEC).write_text("".join(old + new), encoding="utf-8")
    _build(ws, "sqlite_vec")
    hits = VectorBackend(_recall_cfg(ws)).search(ws, "harbour crane", 10, active_only=True)
    assert sorted(h["_id"] for h in hits) == [f"D-20261202-{n:03d}" for n in range(3)]


def _remote_row(ws: str, **change: object) -> dict:
    from mind_mem.content_lifecycle import live_content_blocks
    from mind_mem.recall_vector import source_content_digest

    current = next(b for b in live_content_blocks(ws, blocks=[{"_id": "", "file": DEC}]).values() if b["_id"] == "D-20261201-001")
    row = {"_id": "D-20261201-001", "_remote_vector": True, "_source_file": DEC, "file": DEC, "excerpt": "x", "status": "active"}
    row.update(type="decision", line=current.get("_line", 0), date="2026-12-01", _source_digest=source_content_digest(current), score=0.9)
    row.update(change)
    return row


@pytest.mark.parametrize(
    "change", [{"line": 999}, {"type": "zz"}, {"date": "1999-01-01"}, {"file": "tasks/TASKS.md"}], ids=["line", "type", "date", "file"]
)
def test_a_remote_row_serves_each_field_from_the_block(tmp_path: Path, change: dict) -> None:
    ws = _two_blocks(tmp_path, "local index")
    (Path(ws) / "tasks").mkdir(exist_ok=True)
    (Path(ws) / "tasks" / "TASKS.md").write_text(_block("T-20261201-001", "other"), encoding="utf-8")
    true = vector_row_source.bind_rows(ws, [_remote_row(ws)], "qdrant")
    bound = vector_row_source.bind_rows(ws, [_remote_row(ws, **change)], "qdrant")
    assert bound == true and len(bound) == 1
    assert (bound[0]["file"], bound[0]["_source_file"], bound[0]["type"], bound[0]["date"]) == (DEC, DEC, "decision", "2026-12-01")
    assert bound[0]["_source_digest"] == _remote_row(ws)["_source_digest"]  # kept for the admission


def test_a_local_row_serves_its_date_from_the_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _two_blocks(tmp_path, "local index")
    _edit_row(ws, "local index", lambda row: row.update(date="1999-01-01"))
    served = [h for h in _door("search", ws, OLD, monkeypatch) if h["_id"] == "D-20261201-001"]
    assert [h["Date"] for h in served] == ["2026-12-01"]


def _records(name: str) -> tuple[list[logging.LogRecord], logging.Handler]:
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    logging.getLogger(name).addHandler(handler)
    return records, handler


def test_a_withheld_row_is_a_warning_with_no_text_and_counted_under_its_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import sqlite_index

    ws = _two_blocks(tmp_path, "local index")
    _edit_row(ws, "local index", EDITS["digest"])
    records, handler = _records("mind-mem.vector_row_source")
    try:
        before = vector_row_source.withheld_count(ws)
        _door("search", ws, OLD, monkeypatch)
    finally:
        logging.getLogger("mind-mem.vector_row_source").removeHandler(handler)
    withheld = [r for r in records if r.getMessage() == "vector_rows_withheld"]
    assert [r.levelno for r in withheld] == [logging.WARNING]
    data = json.dumps(getattr(withheld[0], "data", {}))
    assert "D-20261201-001" in data and DEC in data and OLD not in data and "crane" not in data
    sqlite_index.build_index(ws, incremental=False)
    status = sqlite_index.index_status(ws)
    assert status["vector_rows_withheld_source_mismatch"] == vector_row_source.withheld_count(ws) == before + 1


def test_an_index_with_no_digest_is_a_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _two_blocks(tmp_path, "local index")
    _legacy(ws, "local index")
    records, handler = _records("mind-mem.vector_row_source")
    try:
        _door("search", ws, OLD, monkeypatch)
    finally:
        logging.getLogger("mind-mem.vector_row_source").removeHandler(handler)
    assert [r.levelno for r in records if r.getMessage() == "vector_index_has_no_source_digest"] == [logging.WARNING]


@pytest.mark.parametrize("form", ["local index", "local rebuild"])
def test_a_search_that_withholds_its_first_row_reads_the_named_file_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    opened: list[str],  # noqa: F811 - the fixture
    form: str,
) -> None:
    ws = _two_blocks(tmp_path, form)
    _edit_row(ws, form, EDITS["digest"])
    from mind_mem.recall_vector import VectorBackend

    opened.clear()
    hits = VectorBackend(_recall_cfg(ws)).search(ws, OLD, 1)  # the first slot is withheld and goes to the next row
    assert [h["_id"] for h in hits] == ["D-20261201-002"]
    assert len([p for p in opened if os.path.realpath(p) == os.path.realpath(os.path.join(ws, DEC))]) == 1
