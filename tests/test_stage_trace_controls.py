# Copyright 2026 STARGA, Inc.
"""Recall stage trace: each mutation of the pipeline is reported at the stage where it happens.

Every mutation is a monkeypatch in this test process. No production hook, no
environment variable and no config edit is used for a mutation, because a
config edit changes the input hashes and would make the pair unverified.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from _stage_trace_fixture import diff, first_stages, make, stages, trace

from mind_mem import hybrid_recall, search_exits, sqlite_index, stage_trace, stage_trace_run
from mind_mem.stage_trace import STAGES

pytestmark = pytest.mark.timeout(240)


@pytest.fixture()
def fixture(tmp_path: Path) -> tuple[str, str, Path]:
    ws, queries = make(tmp_path / "fx")
    base = tmp_path / "a.json"
    trace(ws, queries, base)
    return ws, queries, base


def _mutated(fixture: tuple[str, str, Path], tmp_path: Path) -> tuple[int, list[str], dict]:
    ws, queries, base = fixture
    out = tmp_path / "b.json"
    doc = trace(ws, queries, out)
    code, lines = diff(base, out)
    return code, lines, doc


def test_every_query_records_every_stage_once(fixture: tuple[str, str, Path]) -> None:
    doc = json.loads(fixture[2].read_text(encoding="utf-8"))
    assert doc["lexical"] == "fts5"
    for record in doc["queries"]:
        assert record["status"] == "ok", record
        assert [e["stage"] for e in record["stages"]] == list(STAGES)
        assert all(e["count"] > 0 for e in record["stages"])


def test_fusion_weight_mutation_shows_first_at_fuse(fixture, tmp_path, monkeypatch) -> None:
    real = hybrid_recall.rrf_fuse

    def heavier_bm25(ranked_lists, weights, **kw):
        return real(ranked_lists=ranked_lists, weights=[weights[0] * 1.5, *weights[1:]], **kw)

    monkeypatch.setattr(hybrid_recall, "rrf_fuse", heavier_bm25)
    code, lines, _doc = _mutated(fixture, tmp_path)
    assert code == 1, lines
    assert first_stages(lines) == {"fuse"}
    assert not any(line.startswith("stage final: 0 ") for line in lines), lines


def _legs_give_their_index_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each leg gives its index rows as they are, so a withheld block reaches the admission filter.

    A leg drops a withheld block itself (``search_exits.current_rows``). The filter after it is for a block that
    is withheld later than the leg read it, and only this state shows that the trace sees the filter work.
    """
    monkeypatch.setattr(search_exits, "current_rows", lambda rows, workspace, **_: rows)


def test_a_leg_gives_no_withheld_block_on_its_own(tmp_path) -> None:
    ws, queries = make(tmp_path / "stale", stale=True)
    doc = trace(ws, queries, tmp_path / "a.json")
    assert {q["status"] for q in doc["queries"]} == {"ok"}
    for q in doc["queries"]:
        for stage in ("retrieve.bm25", "retrieve.vector"):
            assert not {"D-20260101-009", "D-20260101-010"} & set(stages(doc, q["qid"])[stage]["ids"]), (q["qid"], stage)


def test_admission_identity_shows_first_at_admit_bm25(tmp_path, monkeypatch) -> None:
    ws, queries = make(tmp_path / "stale", stale=True)
    _legs_give_their_index_rows(monkeypatch)
    base = tmp_path / "a.json"
    a = trace(ws, queries, base)
    reached = [q["qid"] for q in a["queries"] if "D-20260101-009" in stages(a, q["qid"])["retrieve.bm25"]["ids"]]
    assert reached, "the stale index must give the lexical leg the withheld D-09"
    assert all("D-20260101-009" not in stages(a, qid)["admit.bm25"]["ids"] for qid in reached)
    monkeypatch.setattr(hybrid_recall.HybridBackend, "_admit", lambda self, results, *a, **k: results)
    out = tmp_path / "b.json"
    b = trace(ws, queries, out)
    code, lines = diff(base, out)
    assert code == 1, lines
    for qid in reached:
        assert any(line.strip().startswith(f"{qid} stage admit.bm25 ") for line in lines), lines
        assert "D-20260101-009" in stages(b, qid)["admit.bm25"]["ids"]
    assert first_stages(lines) <= {"admit.bm25", "admit.vector"}


def test_admission_identity_twin_shows_first_at_admit_vector(fixture, tmp_path, monkeypatch) -> None:
    ws, queries, base = fixture
    _legs_give_their_index_rows(monkeypatch)
    a = trace(ws, queries, base)
    assert "D-20260101-010" in stages(a, "q05")["retrieve.vector"]["ids"]
    assert "D-20260101-010" not in stages(a, "q05")["admit.vector"]["ids"]
    monkeypatch.setattr(hybrid_recall.HybridBackend, "_admit", lambda self, results, *a, **k: results)
    code, lines, doc = _mutated(fixture, tmp_path)
    assert code == 1, lines
    assert first_stages(lines) == {"admit.vector"}
    assert "D-20260101-010" in stages(doc, "q05")["admit.vector"]["ids"]
    assert "D-20260101-010" not in stages(doc, "q05")["retrieve.bm25"]["ids"]


def test_missing_stage_is_a_difference_at_that_stage(fixture, tmp_path, monkeypatch) -> None:
    real = stage_trace.seen

    def skip_admit(stage, items, lexical=None):
        return items if stage == "admit.bm25" else real(stage, items, lexical)

    monkeypatch.setattr(stage_trace, "seen", skip_admit)
    code, lines, _doc = _mutated(fixture, tmp_path)
    assert code == 1, lines
    assert first_stages(lines) == {"admit.bm25"}
    assert all("missing in B" in line for line in lines if " stage admit.bm25" in line)


def test_fan_out_makes_the_query_unverified(tmp_path, monkeypatch) -> None:
    from mind_mem import query_expansion

    ws, queries = make(tmp_path / "fx", expansion=True)
    monkeypatch.setattr(query_expansion, "expand_queries", lambda query, **kw: [query, f"{query} plan"])
    doc = stage_trace_run.run_trace(ws, queries)
    assert {(q["status"], q["reason"]) for q in doc["queries"]} == {("unverified", "fan-out not traced")}


def test_vector_only_perturbation_shows_first_at_retrieve_vector(fixture, tmp_path, monkeypatch) -> None:
    real = hybrid_recall.HybridBackend._vector_search

    def halved(self, *a, **k):
        results = real(self, *a, **k)
        for r in results:
            r["score"] = r["score"] * 0.5
        return results

    monkeypatch.setattr(hybrid_recall.HybridBackend, "_vector_search", halved)
    code, lines, _doc = _mutated(fixture, tmp_path)
    assert code == 1, lines
    assert first_stages(lines) == {"retrieve.vector"}


def test_tokenizer_mutation_shows_at_normalise(fixture, tmp_path, monkeypatch) -> None:
    real = sqlite_index.tokenize
    monkeypatch.setattr(sqlite_index, "tokenize", lambda text, *a, **k: [*real(text, *a, **k), "zzz"])
    code, lines, _doc = _mutated(fixture, tmp_path)
    assert code == 1, lines
    assert first_stages(lines) == {"normalise"}


def test_score_change_with_equal_order_names_item_and_both_scores(fixture, tmp_path, monkeypatch) -> None:
    real = hybrid_recall.HybridBackend._vector_search

    def nudged(self, *a, **k):
        results = real(self, *a, **k)
        if results:
            results[0]["score"] = results[0]["score"] + 1.0
        return results

    monkeypatch.setattr(hybrid_recall.HybridBackend, "_vector_search", nudged)
    code, lines, doc = _mutated(fixture, tmp_path)
    assert code == 1, lines
    a = json.loads(fixture[2].read_text(encoding="utf-8"))
    ea, eb = stages(a, "q01")["retrieve.vector"], stages(doc, "q01")["retrieve.vector"]
    assert ea["order_sha256"] == eb["order_sha256"] and ea["score_sha256"] != eb["score_sha256"]
    (line,) = [x for x in lines if x.strip().startswith("q01 stage")]
    assert "stage retrieve.vector score position 1:" in line
    assert ea["ids"][0] in line and ea["scores"][0] in line and eb["scores"][0] in line


def test_swapped_tie_break_changes_the_fuse_order_hash(fixture, tmp_path, monkeypatch) -> None:
    real = hybrid_recall.rrf_fuse

    def ties_reversed(**kw):
        fused = real(**kw)
        fused.reverse()
        fused.sort(key=lambda r: -r["score"])  # stable: equal scores keep the reversed order
        return fused

    monkeypatch.setattr(hybrid_recall, "rrf_fuse", ties_reversed)
    code, lines, doc = _mutated(fixture, tmp_path)
    assert code == 1, lines
    a = json.loads(fixture[2].read_text(encoding="utf-8"))
    sa, sb = stages(a, "q09"), stages(doc, "q09")
    assert sa["fuse"]["order_sha256"] != sb["fuse"]["order_sha256"]
    assert sorted(sa["fuse"]["scores"]) == sorted(sb["fuse"]["scores"])
    for stage in STAGES[: STAGES.index("fuse")]:
        assert sa[stage]["order_sha256"] == sb[stage]["order_sha256"], stage
    assert any(line.strip().startswith("q09 stage fuse order") for line in lines), lines


def test_unbound_recall_never_encodes_and_serves_what_the_trace_records(fixture, tmp_path, monkeypatch) -> None:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools import recall as recall_tool

    ws, queries, base = fixture
    traced = json.loads(base.read_text(encoding="utf-8"))
    doc = json.loads(Path(queries).read_text(encoding="utf-8"))

    def boom(*a, **k):
        raise AssertionError("the recorder ran with nothing bound")

    monkeypatch.setattr(stage_trace.Recorder, "add", boom)
    monkeypatch.setattr(stage_trace, "encode_stage", boom)
    for q in doc["queries"]:
        copy = tmp_path / f"copy-{q['qid']}"
        shutil.copytree(ws, copy)
        with stage_trace_run._fresh_router(str(copy)), stage_trace_run._query_vector(q["vector"]), use_workspace(str(copy)):
            served = json.loads(recall_tool.recall(q["text"], limit=doc["limit"], backend="hybrid", scoring_instant=doc["scoring_instant"]))
        final = stages(traced, q["qid"])["final"]
        assert [r["_id"] for r in served["results"]] == final["ids"]
        assert [stage_trace.score_bits(r["score"]) for r in served["results"]] == final["scores"]
    assert not list(tmp_path.glob("**/*.trace.json"))
