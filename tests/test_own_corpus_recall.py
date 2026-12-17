# Copyright 2026 STARGA, Inc.
"""Before/after recall on a committed synthetic corpus with gold queries.

The fixture is synthetic; the real measurement runs the same harness on a
read-only exported copy of the governed corpus. Scripted compressors stand in
for a model: one that only tidies whitespace (keeps every fact) and one that
keeps the first sentence (loses facts).
"""

from __future__ import annotations

import json
import os
import re
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks import own_corpus_recall as ocr  # noqa: E402

FIX = os.path.join(_ROOT, "tests", "fixtures", "own_corpus")
CORPUS = os.path.join(FIX, "workspace")
QUERIES = os.path.join(FIX, "queries.jsonl")
CLUSTERS = os.path.join(FIX, "clusters.json")


def _clusters():
    return json.load(open(CLUSTERS, encoding="utf-8"))["clusters"]


def tidy(text, _blocks):
    return " ".join(text.split())


def first_sentence(text, _blocks):
    return re.split(r"(?<=\.)\s", " ".join(text.split()), maxsplit=1)[0]


def test_the_echo_control_changes_nothing_and_the_corpus_is_untouched():
    before_hash = ocr.tree_sha256(CORPUS)
    from mind_mem.compressors import EchoCompressor

    out = ocr.run(CORPUS, ocr.load_queries(QUERIES), _clusters(), EchoCompressor(), margin=0)
    assert ocr.tree_sha256(CORPUS) == before_hash == out["corpus_tree_sha256"]
    assert [c["outcome"] for c in out["clusters"]] == ["unchanged"] * 3
    assert out["before"] == out["after"] and out["before"]["hit@5"] == 1.0
    rule = out["paired_hit@5"]["rule"]
    assert (rule["b"], rule["c"], rule["candidate_beats_baseline"]) == (0, 0, False)


def test_a_merge_that_keeps_every_fact_keeps_recall_through_the_merged_block():
    out = ocr.run(CORPUS, ocr.load_queries(QUERIES), _clusters(), tidy, margin=0)
    merged = [c for c in out["clusters"] if c["outcome"] == "merged"]
    assert len(merged) == 3
    ids = {c["merged_id"] for c in merged}
    assert any(set(r["after"]) & ids for r in out["rows"])
    assert not any(set(r["after"]) & {"D-001", "D-002", "D-003"} for r in out["rows"])
    assert out["after"]["hit@5"] == out["before"]["hit@5"] == 1.0
    assert out["paired_hit@5"]["non_regression"]["passes"] is True


def test_a_lossy_merge_shows_up_as_lost_recall_and_fails_non_regression():
    out = ocr.run(CORPUS, ocr.load_queries(QUERIES), _clusters(), first_sentence, margin=0)
    nr = out["paired_hit@5"]["non_regression"]
    assert out["after"]["hit@5"] < out["before"]["hit@5"]
    assert nr["c"] > 0 and nr["passes"] is False
    assert out["paired_hit@5"]["rule"]["candidate_beats_baseline"] is False


def test_a_cluster_refused_by_the_retention_floor_is_left_as_it_was():
    out = ocr.run(CORPUS, ocr.load_queries(QUERIES), [["D-010", "D-011"]], lambda _t, _b: "x", margin=0)
    assert out["clusters"][0]["outcome"] == "refused" and out["before"] == out["after"]


def test_inputs_that_cannot_be_measured_are_refused(tmp_path):
    bad = tmp_path / "q.jsonl"
    bad.write_text(json.dumps({"qid": "q", "query": "x", "gold_ids": []}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="gold_ids"):
        ocr.load_queries(str(bad))
    with pytest.raises(ValueError, match="not in the corpus"):
        ocr.run(CORPUS, ocr.load_queries(QUERIES), [["D-001", "D-999"]], tidy, margin=0)


def test_the_cli_writes_the_report_with_its_settings(tmp_path):
    out = tmp_path / "r.json"
    assert (
        ocr.main(["--corpus", CORPUS, "--queries", QUERIES, "--clusters", CLUSTERS, "--margin", "1", "--out", str(out)], compressor=tidy)
        == 0
    )
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["settings"]["margin"] == 1 and rep["queries"] == 12 and len(rep["rows"]) == 12
