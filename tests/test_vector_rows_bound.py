# Copyright 2026 STARGA, Inc.
"""Each local vector row is served bound to the block its file holds now, or withheld.

A row holds its block id, its file and the digest of the block's content. The
leg reads the named file, and a row is served only when the current block of
that id gives the same digest; every served field then comes from that block.
A row with another digest, no digest, a file claim to another root file or to a
path outside the workspace is withheld, counted and logged. An index in which
no row holds a digest serves nothing from the leg and says why. A fixed
embedder stands in for the model.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from test_vector_rows_serve_current_text import DEC, FORMS, OLD, _block, _recall_cfg, fixed_embed  # noqa: F401

from mind_mem import vector_row_source
from mind_mem.governance_gate import config_path_for, get_gate
from mind_mem.init_workspace import init
from mind_mem.spec_binding import SpecBindingManager
from mind_mem.storage import get_block_store

WORDS = ("alder", "birch", "cedar", "dogwood", "elm", "fir", "ginkgo", "hazel", "ilex", "juniper")
WORDS += ("larch", "maple", "nutmeg", "oak", "pine", "quince", "rowan", "spruce", "teak", "willow")
INTERNAL = ("_source_digest", "_remote_vector", "_source_file")
_OPENED: list[str] | None = None


def _note_open(event: str, args: tuple) -> None:
    if _OPENED is not None and event == "open" and args:
        _OPENED.append(str(args[0]))


sys.addaudithook(_note_open)  # one hook for the module; a test turns it on with _opened()


@pytest.fixture
def opened():  # type: ignore[no-untyped-def]
    global _OPENED
    _OPENED = []
    yield _OPENED
    _OPENED = None


@pytest.fixture(autouse=True)
def _fixed_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.recall_vector import VectorBackend

    for name in ("embed", "_embed_for_provider", "embed_llama_cpp"):
        monkeypatch.setattr(VectorBackend, name, lambda self, texts: fixed_embed(texts))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)


def _configure(ws: str, form: str, backend: str = "vector") -> dict:
    path = config_path_for(ws)
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    config.setdefault("recall", {}).update(
        {"backend": backend, "provider": "sqlite_vec" if form == "sqlite_vec" else "local", "vector_enabled": True}
    )
    Path(path).write_text(json.dumps(config), encoding="utf-8")
    return config


def _build(ws: str, form: str) -> None:
    from mind_mem.recall_vector import VectorBackend, rebuild_index

    if form == "local rebuild":
        rebuild_index(ws)
    else:
        VectorBackend(_recall_cfg(ws)).index(ws)


def _search(ws: str, query: str, limit: int = 5) -> list[dict]:
    from mind_mem.recall_vector import VectorBackend

    return list(VectorBackend(_recall_cfg(ws)).search(ws, query, limit))


def _decision(number: int, statement: str) -> dict:
    return {"_id": f"D-20261201-{number:03d}", "Statement": statement, "Date": "2026-12-01", "Status": "active", "Type": "decision"}


@pytest.mark.parametrize("form", FORMS)
def test_the_vector_form_of_probe_ii(tmp_path: Path, form: str) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    _configure(ws, form)
    SpecBindingManager(config_path_for(ws)).rebind(config_path_for(ws))
    store = get_block_store(ws)
    for number, word in enumerate(WORDS, 1):
        with get_gate(ws).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
            store.write_block(_decision(number, f"The {word} team ships plan {number}."))
    _build(ws, form)
    for number in range(1, 6):
        with get_gate(ws).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
            store.write_block(_decision(number, f"The {WORDS[number - 1]}renamed group moved to plan {number + 100}."))
    before = vector_row_source.withheld_count(ws)
    hits = _search(ws, " ".join(WORDS), limit=20)
    assert {h["_id"] for h in hits} == {f"D-20261201-{n:03d}" for n in range(6, 21)}
    assert all(h["excerpt"] == f"The {WORDS[int(h['_id'][-3:]) - 1]} team ships plan {int(h['_id'][-3:])}." for h in hits)
    assert vector_row_source.withheld_count(ws) - before == 5
    _build(ws, form)
    counted = vector_row_source.withheld_count(ws)
    assert {h["_id"] for h in _search(ws, " ".join(WORDS), limit=20)} == {f"D-20261201-{n:03d}" for n in range(1, 21)}
    assert vector_row_source.withheld_count(ws) == counted


def test_in_hybrid_the_new_words_find_the_edited_blocks_before_a_build(tmp_path: Path) -> None:
    from mind_mem.hybrid_recall import HybridBackend

    ws = _two_blocks(tmp_path, "local index", backend="hybrid")
    text = (Path(ws) / DEC).read_text(encoding="utf-8")
    (Path(ws) / DEC).write_text(text.replace(f"the {OLD} crane plan", "the harrierroost crane plan"), encoding="utf-8")
    hits = list(HybridBackend(_recall_cfg(ws)).search("harrierroost", ws, limit=5))
    assert [h["excerpt"] for h in hits if h["_id"] == "D-20261201-001"] == ["the harrierroost crane plan"]


def _two_blocks(tmp_path: Path, form: str, backend: str = "vector") -> str:
    ws = str(tmp_path / "ws")
    init(ws)
    _configure(ws, form, backend)
    (Path(ws) / DEC).write_text(
        _block("D-20261201-001", f"the {OLD} crane plan") + _block("D-20261201-002", "the osprey harbour plan"), encoding="utf-8"
    )
    _build(ws, form)
    return ws


def _rows_file(ws: str, form: str) -> Path:
    return Path(ws, ".mind-mem-index", "vec_meta.json") if form == "sqlite_vec" else Path(ws, ".mind-mem-vectors", "index.json")


def _edit_row(ws: str, form: str, change) -> None:  # type: ignore[no-untyped-def]
    path = _rows_file(ws, form)
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data if form == "sqlite_vec" else {r["_id"]: r for r in data["blocks"]}
    change(rows["D-20261201-001"])
    path.write_text(json.dumps(data), encoding="utf-8")


EDITS = {
    "excerpt": lambda row: row.update(excerpt="zebrafinch planted text"),
    "status": lambda row: row.update(status="superseded"),
    "digest": lambda row: row.update(source_digest="0" * 64),
    "other root file": lambda row: row.update(file="tasks/TASKS.md"),
    "outside the workspace": lambda row: row.update(file="../outside.md"),
    "no digest": lambda row: row.pop("source_digest"),
}
WITHHELD = ("digest", "other root file", "outside the workspace", "no digest")


def _door(door: str, ws: str) -> list[dict]:
    if door == "search":
        return _search(ws, OLD)
    if door == "core recall":
        from mind_mem._recall_core import recall

        return list(recall(ws, OLD, limit=5))
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import _recall_impl

    with use_workspace(ws):
        reply = json.loads(_recall_impl(OLD, backend="vector"))
    return reply.get("results", []) if isinstance(reply, dict) else reply


@pytest.mark.parametrize("door", ["search", "core recall", "mcp recall"])
@pytest.mark.parametrize("edit", sorted(EDITS))
@pytest.mark.parametrize("form", FORMS)
def test_a_hand_edited_row_serves_no_edited_value(tmp_path: Path, opened: list[str], form: str, edit: str, door: str) -> None:
    ws = _two_blocks(tmp_path, form)
    (tmp_path / "outside.md").write_text(_block("D-20261201-001", f"the {OLD} crane plan"), encoding="utf-8")
    _edit_row(ws, form, EDITS[edit])
    opened.clear()
    before = vector_row_source.withheld_count(ws)
    hits = _door(door, ws)
    served = [h for h in hits if h.get("_id") == "D-20261201-001"]
    text = json.dumps(hits)
    assert "zebrafinch" not in text and "TASKS.md" not in text and "outside.md" not in text and "superseded" not in text
    assert not [h for h in hits for key in INTERNAL if key in h]
    if edit in WITHHELD:
        assert served == [] and vector_row_source.withheld_count(ws) > before
    else:
        assert [(h["file"], h["status"]) for h in served] == [(DEC, "active")]
        assert served[0]["excerpt"] == f"the {OLD} crane plan"
    assert [path for path in opened if path.endswith("outside.md")] == []


@pytest.mark.parametrize("form", FORMS)
def test_control_with_the_check_removed_the_edited_value_is_served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str) -> None:
    from mind_mem import recall_vector

    monkeypatch.setattr(recall_vector, "bind_rows", lambda workspace, rows, leg, sources=None, **_kw: list(rows), raising=False)
    monkeypatch.setattr(vector_row_source, "bind_rows", lambda workspace, rows, leg, sources=None, **_kw: list(rows))
    monkeypatch.setattr(recall_vector, "bind_first", lambda workspace, rows, limit, leg, **_kw: list(rows), raising=False)
    ws = _two_blocks(tmp_path, form)
    _edit_row(ws, form, EDITS["excerpt"])
    assert "zebrafinch" in json.dumps(_search(ws, OLD))


def _legacy(ws: str, form: str) -> None:
    path = _rows_file(ws, form)
    if form == "sqlite_vec":
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data.values():
            row.pop("source_digest", None)
        path.write_text(json.dumps(data), encoding="utf-8")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    legacy = [{"_id": b["_id"], "embedding": e, "text": b["excerpt"]} for b, e in zip(data["blocks"], data["embeddings"])]
    path.write_text(json.dumps(legacy), encoding="utf-8")


@pytest.mark.parametrize("form", FORMS)
def test_an_index_with_no_digest_serves_nothing_from_the_leg_and_says_why(tmp_path: Path, form: str) -> None:
    from mind_mem._recall_core import recall
    from mind_mem.recall_vector import VectorBackend

    ws = _two_blocks(tmp_path, form)
    _legacy(ws, form)
    backend = VectorBackend(_recall_cfg(ws))
    hits = backend.search(ws, OLD, 5)
    assert list(hits) == [] and backend.last_index_diagnostic == vector_row_source.NO_DIGEST
    assert getattr(hits, "degraded", None) == {
        "leg": "vector",
        "reason": vector_row_source.NO_DIGEST,
        "index_shape": hits.degraded["index_shape"],
    }
    core = recall(ws, OLD, limit=5)
    assert (getattr(core, "degraded", None) or {}).get("reason") == vector_row_source.NO_DIGEST


@pytest.mark.parametrize("form", FORMS)
def test_off_path_a_fresh_index_serves_the_same_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str) -> None:
    from mind_mem import recall_vector
    from mind_mem._recall_core import recall

    ws = _two_blocks(tmp_path, form)
    before = vector_row_source.withheld_count(ws)
    checked = [json.dumps(_search(ws, OLD), sort_keys=True), json.dumps(list(recall(ws, OLD, limit=5)), sort_keys=True)]
    assert vector_row_source.withheld_count(ws) == before
    assert not any(key in text for text in checked for key in INTERNAL)

    def old(workspace, rows, *_args, **_kw):  # type: ignore[no-untyped-def]
        return [{k: v for k, v in r.items() if k != "_source_digest"} for r in rows]

    monkeypatch.setattr(recall_vector, "bind_rows", lambda workspace, rows, leg, sources=None, **_kw: old(workspace, rows), raising=False)
    monkeypatch.setattr(vector_row_source, "bind_rows", lambda workspace, rows, leg, sources=None, **_kw: old(workspace, rows))
    monkeypatch.setattr(recall_vector, "bind_first", lambda workspace, rows, limit, leg, **_kw: old(workspace, rows)[:limit], raising=False)
    assert [json.dumps(_search(ws, OLD), sort_keys=True), json.dumps(list(recall(ws, OLD, limit=5)), sort_keys=True)] == checked


@pytest.mark.parametrize("form", FORMS)
def test_one_search_reads_the_named_file_once(tmp_path: Path, opened: list[str], form: str) -> None:
    ws = _two_blocks(tmp_path, form)
    opened.clear()
    _search(ws, OLD)
    assert len([r for r in opened if os.path.realpath(r) == os.path.realpath(os.path.join(ws, DEC))]) == 1


@pytest.mark.xfail(strict=True, reason="open: the hybrid door makes a plain list of the vector leg's result and drops its marker")
@pytest.mark.parametrize("door", ["hybrid", "mcp recall"])
def test_the_no_digest_marker_reaches_a_hybrid_reply(tmp_path: Path, door: str) -> None:
    ws = _two_blocks(tmp_path, "local index", backend="hybrid")
    _legacy(ws, "local index")
    if door == "hybrid":
        from mind_mem.hybrid_recall import HybridBackend

        marker = getattr(HybridBackend(_recall_cfg(ws)).search(OLD, ws, limit=5), "degraded", None) or {}
    else:
        from mind_mem.mcp.infra.workspace import use_workspace
        from mind_mem.mcp.tools.recall import _recall_impl

        with use_workspace(ws):
            marker = json.loads(_recall_impl(OLD, backend="hybrid")).get("degraded") or {}
    assert marker.get("reason") == vector_row_source.NO_DIGEST


@pytest.mark.parametrize("form", FORMS)
def test_a_withheld_row_leaves_its_slot_to_the_next_one(tmp_path: Path, form: str) -> None:
    ws = _two_blocks(tmp_path, form)
    text = (Path(ws) / DEC).read_text(encoding="utf-8")
    (Path(ws) / DEC).write_text(text.replace(f"the {OLD} crane plan", "the harrierroost crane plan"), encoding="utf-8")
    assert [h["_id"] for h in _search(ws, OLD, limit=1)] == ["D-20261201-002"]
