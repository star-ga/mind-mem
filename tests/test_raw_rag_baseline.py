# Copyright 2026 STARGA, Inc.
"""The Raw-RAG harness end to end on small synthetic LoCoMo- and LongMemEval-shaped data.

A scripted scorer (word overlap) stands in for the pinned models, so these
tests check the pipeline (pinning, refusals, rows, three-way report, gate),
never a number anyone may cite.
"""

from __future__ import annotations

import json
import os
import re
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "benchmarks")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks import raw_rag_baseline as rr  # noqa: E402


def _words(t: str) -> set[str]:
    return set(re.findall(r"[a-z]+", t.lower()))


VOCAB = sorted(
    {"garden", "trip", "lisbon", "piano", "sister", "deadline", "coffee", "beagle", "museum", "rent", "bike", "exam", "soup", "oslo"}
)


def _embed(texts):
    return [[(1.0 if w in _words(t) else 0.0) for w in VOCAB] for t in texts]


def _cross(question, texts):
    q = _words(question)
    return [len(q & _words(t)) / 10 for t in texts]


SCORER = (_embed, _cross)


def _config(tmp_path, **over):
    with open(rr.DEFAULT_CONFIG, encoding="utf-8") as handle:
        cfg = json.load(handle)
    cfg.update({"window_tokens": 12, "overlap_tokens": 3, "first_stage_k": 4, "final_k": 2, "context_token_budget": 24, **over})
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return str(path)


def _locomo(tmp_path):
    def conv(sid, facts):
        turns = [{"speaker": "Ana", "dia_id": f"D1:{i + 1}", "text": f"filler chat about the weather today number {i}"} for i in range(8)]
        for pos, (dia, text) in facts.items():
            turns[pos] = {"speaker": "Ana", "dia_id": dia, "text": text}
        return {"sample_id": sid, "conversation": {"session_1": turns, "session_1_date_time": "1 May 2023"}}

    a = conv("conv-30", {2: ("D1:3", "my sister moved to Oslo"), 6: ("D1:7", "the beagle loves the garden")})
    b = conv("conv-26", {4: ("D1:5", "I play piano before the exam")})
    a["qa"] = [
        {"question": "Where did my sister move? Oslo?", "answer": "Oslo", "evidence": ["D1:3"], "category": 1},
        {"question": "What does the beagle love in the garden?", "answer": "garden", "evidence": ["D1:7"], "category": 2},
    ]
    b["qa"] = [{"question": "What do I play before the exam? piano", "answer": "piano", "evidence": ["D1:5"], "category": 1}]
    path = tmp_path / "locomo.json"
    path.write_text(json.dumps([a, b]), encoding="utf-8")
    return str(path)


def _scores(tmp_path, cfg, data, bench="LoCoMo"):
    out = str(tmp_path / f"{bench}-scores.json")
    assert rr.main(["scores", "--benchmark", bench, "--data", data, "--config", cfg, "--out", out], scorer=SCORER) == 0
    return out, open(out + ".sha256", encoding="utf-8").read().strip()


def test_locomo_scores_then_select_gives_pinned_rows_with_coverage_and_split(tmp_path):
    cfg, data = _config(tmp_path), _locomo(tmp_path)
    scores, digest = _scores(tmp_path, cfg, data)
    rows_path = str(tmp_path / "rows.ndjson")
    assert (
        rr.main(
            ["select", "--benchmark", "LoCoMo", "--data", data, "--config", cfg, "--scores", scores, "--sha256", digest, "--out", rows_path]
        )
        == 0
    )
    rows = [json.loads(line) for line in open(rows_path, encoding="utf-8")]
    assert [r["split"] for r in rows] == ["held-out", "held-out", "dev"]
    assert all(r["system"] == "Raw-RAG" and r["scores_sha256"] == digest and len(r["config_sha256"]) == 64 for r in rows)
    assert all(r["context_tokens"] <= 24 for r in rows)
    rep = rr.report(rows)
    assert rep["full"]["n"] == 3 and rep["held-out"]["n"] == 2 and rep["full"]["coverage"] == 1.0


def test_select_refuses_an_unpinned_or_mismatched_score_artifact(tmp_path):
    cfg, data = _config(tmp_path), _locomo(tmp_path)
    scores, digest = _scores(tmp_path, cfg, data)
    out = str(tmp_path / "rows.ndjson")
    assert (
        rr.main(
            ["select", "--benchmark", "LoCoMo", "--data", data, "--config", cfg, "--scores", scores, "--sha256", "0" * 64, "--out", out]
        )
        == 2
    )
    other = _config(tmp_path, overlap_tokens=0)
    assert (
        rr.main(
            ["select", "--benchmark", "LoCoMo", "--data", data, "--config", other, "--scores", scores, "--sha256", digest, "--out", out]
        )
        == 2
    )
    assert not os.path.exists(out)


def test_scores_refuse_to_load_models_without_pinned_revisions(tmp_path):
    with pytest.raises(ValueError, match="40-hex commit"):
        rr.pinned_scorer(json.load(open(rr.DEFAULT_CONFIG, encoding="utf-8")))


def test_longmemeval_rows_report_recall_over_sessions_and_skip_abstention(tmp_path):
    def sess(texts, answer_at=None):
        return [{"role": "user", "content": t, "has_answer": i == answer_at} for i, t in enumerate(texts)]

    data = [
        {
            "question_id": "q-one",
            "question": "Which city did my sister move to? Oslo",
            "answer": "Oslo",
            "question_type": "single-session-user",
            "haystack_session_ids": ["s1", "s2"],
            "haystack_dates": ["2023/05/01", "2023/05/02"],
            "haystack_sessions": [sess(["weather chat today", "more weather chat"]), sess(["my sister moved to Oslo"], answer_at=0)],
            "answer_session_ids": ["s2"],
        },
        {
            "question_id": "q-two_abs",
            "question": "x",
            "answer": "",
            "question_type": "x",
            "haystack_session_ids": [],
            "haystack_dates": [],
            "haystack_sessions": [],
            "answer_session_ids": [],
        },
    ]
    path = tmp_path / "lme.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    cfg = _config(tmp_path)
    scores, digest = _scores(tmp_path, cfg, str(path), "LongMemEval-S")
    out = str(tmp_path / "rows.ndjson")
    assert (
        rr.main(
            [
                "select",
                "--benchmark",
                "LongMemEval-S",
                "--data",
                str(path),
                "--config",
                cfg,
                "--scores",
                scores,
                "--sha256",
                digest,
                "--out",
                out,
            ]
        )
        == 0
    )
    rows = [json.loads(line) for line in open(out, encoding="utf-8")]
    assert [r["qid"] for r in rows] == ["q-one"]
    full = rr.report(rows)["full"]
    # The top window spans the end of s1 and all of s2, so sessions rank in window order: s1, then s2.
    assert full["recall_any@5"] == 1.0 and full["mrr"] == 0.5 and full["coverage"] == 1.0
    assert rows[0]["session_order"][:2] == ["s1", "s2"]


def test_the_gate_subcommand_reads_only_the_held_out_rows(tmp_path, capsys):
    def write(name, verdicts):
        path = tmp_path / name
        path.write_text("".join(json.dumps({"qid": q, "split": s, "correct": c}) + "\n" for q, s, c in verdicts), encoding="utf-8")
        return str(path)

    held = [(f"h{i}", "held-out", True) for i in range(6)]
    cand = write("c.ndjson", held + [("d0", "dev", False)])
    base = write("b.ndjson", [(q, s, False) for q, s, _ in held] + [("d0", "dev", True)])
    assert rr.main(["gate", "--candidate", cand, "--baseline", base]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["n"], out["b"], out["c"], out["candidate_beats_baseline"]) == (6, 6, 0, True)
    assert rr.main(["gate", "--candidate", base, "--baseline", cand, "--margin", "0"]) == 0
    assert json.loads(capsys.readouterr().out)["passes"] is False


def test_oracle_contexts_gold_only_and_full_history_where_it_fits():
    unit = {
        "turns": [
            {"id": "D1:1", "time": "t", "speaker": "A", "text": "one two"},
            {"id": "D1:2", "time": "t", "speaker": "A", "text": "three"},
        ],
        "gold_turn_ids": ["D1:2"],
    }
    assert rr.context_text(unit, {}, [], "gold", 100) == "[t] A: three"
    assert rr.context_text(unit, {}, [], "full", 100).count("\n") == 1
    assert rr.context_text(unit, {}, [], "full", 3) is None
