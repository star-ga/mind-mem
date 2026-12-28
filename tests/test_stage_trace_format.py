# Copyright 2026 STARGA, Inc.
"""Recall stage trace: the file encoding, the unverified rule and the exit codes of ``trace-diff``."""

from __future__ import annotations

import ast
import json
import struct
from pathlib import Path

import pytest
from _stage_trace_fixture import diff, make, stages, trace

from mind_mem import stage_trace, stage_trace_run
from mind_mem.stage_trace import STORED_CAP, Recorder, encode_stage, file_sha256, query_record, score_bits

pytestmark = pytest.mark.timeout(240)


def _write(doc: dict, path: Path) -> Path:
    doc["file_sha256"] = file_sha256(doc)
    doc["document_sha256"] = stage_trace.document_sha256(doc)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def traced(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str, dict]:
    root = tmp_path_factory.mktemp("fx")
    ws, queries = make(root / "fx")
    return ws, queries, trace(ws, queries, root / "a.json")


def test_score_bits_are_binary64_big_endian_with_one_zero() -> None:
    assert score_bits(1.0) == "3ff0000000000000"
    assert score_bits(-0.0) == score_bits(0.0) == "0000000000000000"
    assert score_bits(0.1) == struct.pack(">d", 0.1).hex()
    assert (score_bits(float("nan")), score_bits(float("inf")), score_bits(float("-inf"))) == ("nan", "inf", "-inf")
    assert score_bits(-float("nan")) == "nan"


@pytest.mark.parametrize("bad", ["", "a\nb", "a\tb", 7, None])
def test_an_id_the_encoding_cannot_carry_makes_the_query_unverified(bad) -> None:
    entry, problem = encode_stage("fuse", ["D-1", bad], [0.5, 0.25])
    assert problem == "id not encodable at fuse"
    assert entry["count"] == 2


def test_a_non_finite_score_makes_the_query_unverified() -> None:
    rec = Recorder()
    rec.add("fuse", [{"_id": "D-1", "score": float("nan")}])
    record = query_record("q", "x", rec, status="ok", reason=None)
    assert (record["status"], record["reason"]) == ("unverified", "non-finite score at fuse")


def test_a_stage_recorded_twice_makes_the_query_unverified() -> None:
    rec = Recorder()
    rec.add("fuse", [{"_id": "D-1", "score": 0.5}])
    rec.add("fuse", [{"_id": "D-2", "score": 0.5}])
    record = query_record("q", "x", rec, status="ok", reason=None)
    assert (record["status"], record["reason"]) == ("unverified", "stage recorded twice: fuse")


def test_the_text_leg_may_read_on_with_the_same_words_and_not_with_others() -> None:
    rec = Recorder()
    rec.add("normalise", ["lantern"])
    rec.add("normalise", ["lantern"])
    assert query_record("q", "x", rec, status="ok", reason=None)["status"] == "ok"
    rec.add("normalise", ["crane"])
    record = query_record("q", "x", rec, status="ok", reason=None)
    assert (record["status"], record["reason"]) == ("unverified", "stage recorded twice: normalise")


def test_stages_are_written_in_the_fixed_order_not_the_arrival_order() -> None:
    rec = Recorder()
    rec.add("fuse", [{"_id": "D-1", "score": 0.5}])
    rec.add("normalise", ["lantern"])
    record = query_record("q", "x", rec, status="ok", reason=None)
    assert [e["stage"] for e in record["stages"]] == ["normalise", "fuse"]


def test_both_hashes_cover_the_full_list_and_only_the_stored_part_stops() -> None:
    ids = [f"D-{i}" for i in range(STORED_CAP + 40)]
    a, _ = encode_stage("fuse", ids, [1.0] * len(ids))
    b, _ = encode_stage("fuse", ids[:-1] + ["D-other"], [1.0] * len(ids))
    assert a["truncated"] and len(a["ids"]) == len(a["scores"]) == STORED_CAP
    assert a["ids"] == b["ids"] and a["order_sha256"] != b["order_sha256"]


def test_a_difference_beyond_the_stored_part_exits_1(traced, tmp_path: Path) -> None:
    doc = json.loads(json.dumps(traced[2]))
    ids = [f"D-{i}" for i in range(STORED_CAP + 40)]
    q = doc["queries"][0]
    q["stages"][-1], _ = encode_stage("final", ids, [1.0] * len(ids))
    a = _write(doc, tmp_path / "a.json")
    q["stages"][-1], _ = encode_stage("final", ids[:-1] + ["D-other"], [1.0] * len(ids))
    b = _write(doc, tmp_path / "b.json")
    code, lines = diff(a, b)
    assert code == 1 and f"beyond position {STORED_CAP}" in lines[0], lines


def test_the_manifest_digest_ignores_host_fields(traced) -> None:
    doc = json.loads(json.dumps(traced[2]))
    before = file_sha256(doc)
    doc.update(arch="aarch64", versions={"python": "x"}, package_version="y", probes=[])
    assert file_sha256(doc) == before
    doc["queries"][0]["stages"][0]["count"] += 1
    assert file_sha256(doc) != before


def test_a_trace_equals_its_own_copy_and_the_golden_carries_no_truncated_stage(traced, tmp_path: Path) -> None:
    doc = traced[2]
    a, b = _write(json.loads(json.dumps(doc)), tmp_path / "a.json"), _write(json.loads(json.dumps(doc)), tmp_path / "b.json")
    code, lines = diff(a, b)
    assert code == 0 and lines[0].startswith(f"equal: {len(doc['queries'])} queries"), lines
    assert not any(e["truncated"] for q in doc["queries"] for e in q["stages"])


def test_the_fixture_holds_an_exact_tie_in_each_leg_and_at_fuse(tmp_path: Path) -> None:
    for lexical in ("fts5", "scan"):
        ws, queries = make(tmp_path / lexical, lexical)
        doc = stage_trace_run.run_trace(ws, queries)
        assert doc["lexical"] == lexical
        for stage in ("retrieve.bm25", "retrieve.vector", "fuse"):
            tied = [q["qid"] for q in doc["queries"] if _has_tie(stages(doc, q["qid"])[stage]["scores"])]
            assert tied, f"{lexical}: no exact tie at {stage}"


def _has_tie(scores: list[str]) -> bool:
    return any(x == y for x, y in zip(scores, scores[1:]))


def _crash_one(monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.tools import recall as recall_tool

    real = recall_tool.recall

    def crash_on_tripod(text, **k):
        if "tripod" in text:
            raise RuntimeError(text)
        return real(text, **k)

    monkeypatch.setattr(recall_tool, "recall", crash_on_tripod)


def test_unverified_pairs_exit_2_and_never_print_equal(traced, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, queries, doc = traced
    good = _write(json.loads(json.dumps(doc)), tmp_path / "good.json")
    cases: dict[str, Path] = {}
    with monkeypatch.context() as m:
        _crash_one(m)
        crashed = stage_trace_run.run_trace(ws, queries)
    assert {q["status"] for q in crashed["queries"]} == {"ok", "crashed"}
    assert "tripod" not in json.dumps(crashed)
    cases["crash"] = _write(crashed, tmp_path / "crash.json")
    empty_q = tmp_path / "empty.json"
    empty_q.write_text(json.dumps({"scoring_instant": "2026-06-01", "queries": []}), encoding="utf-8")
    cases["zero queries"] = _write(stage_trace_run.run_trace(ws, str(empty_q)), tmp_path / "zero.json")
    moved = json.loads(json.dumps(doc))
    moved["inputs"]["corpus_sha256"] = "0" * 64
    cases["input mismatch"] = _write(moved, tmp_path / "moved.json")
    tampered = json.loads(json.dumps(doc))
    tampered["queries"][0]["stages"][0]["count"] += 1
    (tmp_path / "tampered.json").write_text(json.dumps(tampered), encoding="utf-8")
    cases["tampered"] = tmp_path / "tampered.json"
    stored = json.loads(json.dumps(doc))
    stored["queries"][0]["stages"][1]["ids"][0] = "D-forged"
    cases["stored list forged"] = _write(stored, tmp_path / "stored.json")
    unpinned = json.loads(json.dumps(doc))
    unpinned["inputs"]["scoring_instant"] = None
    cases["unpinned"] = _write(unpinned, tmp_path / "unpinned.json")
    other = json.loads(json.dumps(doc))
    other["versions"]["sqlite"] = "0.0.0"
    cases["versions differ"] = _write(other, tmp_path / "versions.json")
    twice = json.loads(json.dumps(doc))
    twice["queries"].append(dict(twice["queries"][0]))
    cases["qid twice"] = _write(twice, tmp_path / "twice.json")
    for name, path in cases.items():
        for pair in ((good, path), (path, good)):
            code, lines = diff(*pair)
            assert code == 2, (name, lines)
            assert lines[0].startswith("unverified: ") and not any(line.startswith("equal") for line in lines), (name, lines)


def test_one_path_and_a_wrong_arch_pair_exit_2(traced, tmp_path: Path) -> None:
    a = _write(json.loads(json.dumps(traced[2])), tmp_path / "a.json")
    b = _write(json.loads(json.dumps(traced[2])), tmp_path / "b.json")
    assert diff(a, a)[0] == 2
    code, lines = diff(a, b, expect_arch=("x86_64", "aarch64") if traced[2]["arch"] != "aarch64" else ("aarch64", "x86_64"))
    assert code == 2 and lines[0].startswith("unverified: expected arch"), lines


def test_a_duplicate_qid_in_the_query_file_is_unverified(traced, tmp_path: Path) -> None:
    ws, queries, _doc = traced
    doc_q = json.loads(Path(queries).read_text(encoding="utf-8"))
    doc_q["queries"] = doc_q["queries"][:1] * 2
    path = tmp_path / "dup.json"
    path.write_text(json.dumps(doc_q), encoding="utf-8")
    doc = stage_trace_run.run_trace(ws, str(path))
    assert [q["status"] for q in doc["queries"]] == ["ok", "unverified"]
    assert doc["queries"][1]["reason"] == "duplicate qid"


def test_unbound_calls_pass_their_argument_through_and_build_nothing() -> None:
    items = [{"_id": "D-1", "score": 0.5}]
    assert stage_trace._ACTIVE.get() is None
    assert stage_trace.seen("fuse", items) is items

    def f() -> int:
        return 1

    assert stage_trace.carry(f) is f
    assert stage_trace.fan_out(items) == 1


def test_the_recorder_reads_no_clock_and_writes_no_log() -> None:
    tree = ast.parse(Path(stage_trace.__file__).read_text(encoding="utf-8"))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not imported & {"time", "datetime", "logging", "observability", "structlog"}, imported


@pytest.mark.parametrize("lexical", ["fts5", "scan"])
def test_the_golden_trace_matches_the_fixture_built_now(lexical: str, tmp_path: Path) -> None:
    from _stage_trace_fixture import GOLDEN_DIR

    golden_path = GOLDEN_DIR / f"golden-{lexical}.json"
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    assert golden["file_sha256"] == file_sha256(golden) and golden["lexical"] == lexical
    assert not any(e["truncated"] for q in golden["queries"] for e in q["stages"])
    ws, queries = make(tmp_path / "fx", lexical)
    fresh = trace(ws, queries, tmp_path / "fresh.json")
    assert fresh["inputs"] == golden["inputs"]
    for gq, fq in zip(golden["queries"], fresh["queries"]):
        assert [(e["stage"], e["order_sha256"]) for e in gq["stages"]] == [(e["stage"], e["order_sha256"]) for e in fq["stages"]], gq["qid"]
    if fresh["arch"] == golden["arch"] and fresh["versions"] == golden["versions"]:
        code, lines = diff(golden_path, tmp_path / "fresh.json")
        assert code == 0, lines


def test_the_written_file_is_json_with_one_query_per_line(traced, tmp_path: Path) -> None:
    doc = traced[2]
    text = stage_trace_run.dumps_trace(doc)
    assert json.loads(text) == doc
    assert len(text.splitlines()) <= len(doc) + len(doc["queries"]) + len(doc["probes"]) + 6
