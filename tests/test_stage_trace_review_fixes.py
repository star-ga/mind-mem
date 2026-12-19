# Copyright 2026 STARGA, Inc.
"""Trace cases that the first tests did not reach.

The diff counts compared items and a pair with none is unverified; a run
whose query never reached the vector leg is not ok; a field outside the
manifest that changes after the run fails the document hash; the degraded,
backend and scoring-instant guards; the CLI exit codes; the post-rerank note
and the bits with their value; each pair guard; the 256/257 truncation edge;
and the per-stage and per-probe bit counts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from _stage_trace_fixture import _edit_config, diff, make, trace

from mind_mem import stage_trace, stage_trace_run
from mind_mem.stage_trace import STAGES, STORED_CAP, encode_stage

pytestmark = pytest.mark.timeout(240)


def _write(doc: dict, path: Path) -> Path:
    doc["file_sha256"] = stage_trace.file_sha256(doc)
    doc["document_sha256"] = stage_trace.document_sha256(doc)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def traced(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str, dict]:
    root = tmp_path_factory.mktemp("fx")
    ws, queries = make(root / "fx")
    return ws, queries, trace(ws, queries, root / "a.json")


def _copy(doc: dict) -> dict:
    return json.loads(json.dumps(doc))


def _pair(doc_a: dict, doc_b: dict, tmp_path: Path) -> tuple[int, list[str]]:
    return diff(_write(doc_a, tmp_path / "a.json"), _write(doc_b, tmp_path / "b.json"))


def _envelope(monkeypatch: pytest.MonkeyPatch, change: Any) -> None:
    from mind_mem.mcp.tools import recall as recall_tool

    real = recall_tool.recall

    def wrapped(*args: Any, **kwargs: Any) -> str:
        env = json.loads(real(*args, **kwargs))
        change(env)
        return json.dumps(env)

    monkeypatch.setattr(recall_tool, "recall", wrapped)


def test_a_pair_with_zero_compared_items_is_unverified(traced, tmp_path: Path) -> None:
    doc = _copy(traced[2])
    for q in doc["queries"]:
        q["stages"] = [encode_stage(e["stage"], [], None if e["stage"] == "normalise" else [])[0] for e in q["stages"]]
    code, lines = _pair(doc, _copy(doc), tmp_path)
    assert (code, lines) == (2, ["unverified: zero items compared"])


def test_an_equal_pair_names_its_item_count(traced, tmp_path: Path) -> None:
    code, lines = _pair(_copy(traced[2]), _copy(traced[2]), tmp_path)
    items = sum(e["count"] for q in traced[2]["queries"] for e in q["stages"])
    assert code == 0 and lines[0] == f"equal: 10 queries, 80 stages compared, {items} items"


def test_a_query_that_never_reaches_the_vector_leg_is_not_ok(tmp_path: Path) -> None:
    ws, queries = make(tmp_path / "fx")
    _edit_config(ws, lambda r: r.__setitem__("vector_enabled", False))
    doc = stage_trace_run.run_trace(ws, queries)
    assert {(q["status"], q["reason"]) for q in doc["queries"]} == {
        ("unverified", "the vector leg did not run: retrieve.vector, admit.vector")
    }


@pytest.mark.parametrize("field", ["arch", "reason", "probe"])
def test_a_field_outside_the_manifest_changed_after_the_run_exits_2(traced, tmp_path: Path, field: str) -> None:
    a = _write(_copy(traced[2]), tmp_path / "a.json")
    forged = json.loads(a.read_text(encoding="utf-8"))
    if field == "arch":
        forged["arch"] = "aarch64"
    elif field == "reason":
        forged["queries"][0]["reason"] = "forged"
    else:
        bits = forged["probes"][0]["bits"]
        bits[0] = "0" * 16 if bits[0] != "0" * 16 else "3ff0000000000000"
    b = tmp_path / "b.json"
    b.write_text(json.dumps(forged, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    code, lines = diff(a, b, expect_arch=("x86_64", "aarch64") if field == "arch" else None)
    assert code == 2 and "document_sha256" in lines[0], lines


def test_a_degraded_leg_makes_the_query_unverified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, queries = make(tmp_path / "fx")
    _envelope(monkeypatch, lambda env: env.__setitem__("degraded", True))
    doc = stage_trace_run.run_trace(ws, queries)
    assert {(q["status"], q["reason"]) for q in doc["queries"]} == {("unverified", "leg degraded")}


def test_a_backend_other_than_hybrid_makes_the_query_unverified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, queries = make(tmp_path / "fx")
    _envelope(monkeypatch, lambda env: env.__setitem__("backend", "bm25"))
    doc = stage_trace_run.run_trace(ws, queries)
    assert {(q["status"], q["reason"]) for q in doc["queries"]} == {("unverified", "served backend 'bm25', not hybrid")}


def _query_file(tmp_path: Path, source: str, **change: Any) -> str:
    doc = json.loads(Path(source).read_text(encoding="utf-8"))
    for key, value in change.items():
        if value is None:
            doc.pop(key, None)
        else:
            doc[key] = value
    path = tmp_path / "q.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


def test_an_unpinned_scoring_instant_is_unverified_in_the_run_and_in_the_diff(traced, tmp_path: Path) -> None:
    ws, queries, doc = traced
    run = stage_trace_run.run_trace(ws, _query_file(tmp_path, queries, scoring_instant=None))
    assert {(q["status"], q["reason"]) for q in run["queries"]} == {("unverified", "scoring_instant not pinned")}
    unpinned = _copy(doc)
    unpinned["inputs"]["scoring_instant"] = ""
    assert _pair(unpinned, _copy(unpinned), tmp_path) == (2, ["unverified: scoring_instant not pinned"])


@pytest.mark.parametrize(
    "change, words",
    [({"scoring_instant": 20261201}, "scoring_instant"), ({"limit": 0}, "limit"), ({"queries": [{"qid": 7, "text": "x"}]}, "qid")],
    ids=["instant-not-a-string", "limit-below-1", "qid-not-a-string"],
)
def test_a_bad_query_file_is_refused(traced, tmp_path: Path, change: dict, words: str) -> None:
    with pytest.raises(stage_trace_run.QueryFileError, match=words):
        stage_trace_run.load_queries(_query_file(tmp_path, traced[1], **change))


def _cli(*args: str) -> int:
    from mind_mem import mm_cli

    return mm_cli.main(list(args))


def test_the_cli_exit_codes(traced, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    ws, queries, doc = traced
    a = _write(_copy(doc), tmp_path / "a.json")
    changed = _copy(doc)
    entry = changed["queries"][0]["stages"][-1]
    entry.update(encode_stage("final", ["D-other", *entry["ids"][1:]], [1.0] * entry["count"])[0])
    b = _write(changed, tmp_path / "b.json")
    same = tmp_path / "a2.json"
    same.write_text(a.read_text(encoding="utf-8"), encoding="utf-8")
    assert _cli("trace-diff", str(a), str(same)) == 0
    assert _cli("trace-diff", str(a), str(b)) == 1
    assert _cli("trace-diff", str(a), str(a)) == 2
    assert _cli("trace-diff", str(a), str(b), "--expect-arch", "x86_64") == 2
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    bad = tmp_path / "bad.json"
    bad.write_text("[]", encoding="utf-8")
    assert _cli("trace-run", "--queries", str(bad), "--out", str(tmp_path / "out.json")) == 2
    capsys.readouterr()


def _final_scores(doc: dict, score: float) -> dict:
    out = _copy(doc)
    entry = out["queries"][0]["stages"][-1]
    entry.update(encode_stage("final", entry["ids"], [score] + [1.0] * (entry["count"] - 1))[0])
    return out


def test_a_final_change_after_an_equal_rerank_names_the_post_rerank_steps_with_bits_and_value(traced, tmp_path: Path) -> None:
    code, lines = _pair(_final_scores(traced[2], 0.5), _final_scores(traced[2], 0.25), tmp_path)
    assert code == 1
    first = lines[0]
    assert "stage final (rerank equal: post-rerank steps) score" in first, first
    assert "3fe0000000000000 (0.5)" in first and "3fd0000000000000 (0.25)" in first, first


def test_each_pair_guard(traced, tmp_path: Path) -> None:
    doc = traced[2]
    other_schema = _copy(doc)
    other_schema["schema"] = "mind-mem.stage-trace/0"
    assert _pair(other_schema, _copy(doc), tmp_path)[0] == 2
    libc = _copy(doc)
    libc["versions"]["libc"] = "other-1.0"
    assert _pair(_copy(doc), libc, tmp_path) == (2, [f"unverified: libc versions differ: {doc['versions']['libc']} | other-1.0"])
    twice = _copy(doc)
    twice["queries"][1]["qid"] = twice["queries"][0]["qid"]
    assert _pair(twice, _copy(twice), tmp_path) == (2, ["unverified: a query id occurs twice in A"])
    renamed = _copy(doc)
    renamed["queries"][0]["qid"] = "q99"
    assert _pair(_copy(doc), renamed, tmp_path) == (2, ["unverified: the query ids differ"])
    empty = _copy(doc)
    for q in empty["queries"]:
        q["stages"] = []
    assert _pair(empty, _copy(empty), tmp_path) == (2, ["unverified: zero items compared"])


def test_the_truncation_edge_is_256_stored_and_257_truncated() -> None:
    at, _ = encode_stage("fuse", [f"D-{i}" for i in range(STORED_CAP)], [1.0] * STORED_CAP)
    past, _ = encode_stage("fuse", [f"D-{i}" for i in range(STORED_CAP + 1)], [1.0] * (STORED_CAP + 1))
    assert (at["truncated"], at["count"], len(at["ids"])) == (False, STORED_CAP, STORED_CAP)
    assert (past["truncated"], past["count"], len(past["ids"])) == (True, STORED_CAP + 1, STORED_CAP)


def test_the_bit_counts_per_stage_and_per_probe(traced, tmp_path: Path) -> None:
    doc = traced[2]
    a, b = _copy(doc), _copy(doc)
    entry = b["queries"][0]["stages"][STAGES.index("fuse")]
    assert entry["stage"] == "fuse" and entry["count"] >= 3 and not entry["truncated"]
    new = [0.125] * 3 + [_value(x) for x in entry["scores"][3:]]
    changed = sum(1 for x in entry["scores"][:3] if x != stage_trace.score_bits(0.125))
    entry.update(encode_stage("fuse", entry["ids"], new)[0])
    probe = b["probes"][0]
    probe["bits"] = ["0" * 16 if x != "0" * 16 else "3ff0000000000000" for x in probe["bits"][:2]] + probe["bits"][2:]
    code, lines = _pair(a, b, tmp_path)
    assert code == 1 and changed == 3
    assert "stage fuse: 3 items differ in bits" in lines, lines
    assert f"probe {probe['probe']}: 2 of {len(probe['bits'])} differ in bits (report only)" in lines, lines


def _value(bits: str) -> float:
    import struct

    return struct.unpack(">d", bytes.fromhex(bits))[0]
