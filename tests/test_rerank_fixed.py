# Copyright 2026 STARGA, Inc.
"""The fixed-candidate rerank test: one frozen first stage, refused on any hash change."""

from __future__ import annotations

import os
import sys
from typing import Any

import pytest

_BENCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks")
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

import rerank_fixed as rf  # noqa: E402

TOPICS = ["cat Miso garden", "tent camping lake", "paint shed blue", "pasta lunch Rome", "violin lessons Monday"]


def _conv(seed: int) -> dict[str, Any]:
    turns = []
    for t in range(30):
        topic = TOPICS[(t + seed) % len(TOPICS)]
        turns.append({"speaker": "speaker_a" if t % 2 else "speaker_b", "dia_id": f"D1:{t + 1}", "text": f"turn {t} about {topic}"})
    qa = [
        {"question": f"What about the {topic.split()[0]}?", "answer": topic, "evidence": [f"D1:{i + 1}"], "category": 1 + (i % 4)}
        for i, topic in enumerate(TOPICS)
    ]
    return {
        "sample_id": f"conv-{seed}",
        "conversation": {"speaker_a": "Emma", "speaker_b": "Noah", "session_1_date_time": "1 May 2023", "session_1": turns},
        "qa": qa,
    }


DATASET = [_conv(s) for s in range(3)]


def _build(tmp_path: Any, name: str = "c.json", salt: str = "") -> tuple[str, str]:
    out = str(tmp_path / name)
    argv = ["build", "--embedder-model", "fixture", "--embedder-revision", salt or "v1", "--out", out]
    assert rf.main(argv, dataset=DATASET, embed=rf.hash_embedder(salt=salt)) == 0
    return out, open(out + ".sha256", encoding="utf-8").read().strip()


def _run(tmp_path: Any, cands: str, sha: str, *rerankers: str, out: str = "card.json") -> tuple[int, str]:
    path = str(tmp_path / out)
    argv = ["run", "--candidates", cands, "--sha256", sha, "--output", path]
    for r in rerankers or ("identity",):
        argv += ["--reranker", r]
    code = rf.main(argv, dataset=DATASET)
    return code, open(path, encoding="utf-8").read() if code == 0 else ""


def test_build_covers_every_conversation_and_is_deterministic(tmp_path: Any) -> None:
    a, sha_a = _build(tmp_path, "a.json")
    b, sha_b = _build(tmp_path, "b.json")
    assert sha_a == sha_b and open(a, "rb").read() == open(b, "rb").read()
    built = rf.build_candidates(DATASET, rf.hash_embedder(), "fixture@v1")
    assert sorted({q["conv"] for q in built["questions"]}) == [0, 1, 2]
    assert all(len(q["candidates"]) == 30 for q in built["questions"])  # fewer turns than 256
    assert rf.build_candidates(DATASET, rf.hash_embedder(), "x", n=7)["questions"][0]["candidates"].__len__() == 7


def test_identity_reranker_scores_exactly_the_first_stage(tmp_path: Any) -> None:
    cands, sha = _build(tmp_path)
    code, _ = _run(tmp_path, cands, sha)
    assert code == 0
    card = rf.score_rerankers(DATASET, rf.load_candidates(cands, sha, DATASET), {"identity": rf.identity_reranker})
    for row in card["per_question"]:
        assert row["identity"] == row["first_stage"]
    for cat, m in card["metrics"].items():
        assert m["identity"] == m["first_stage"], cat


def test_a_reranker_that_reorders_is_seen(tmp_path: Any) -> None:
    cands, sha = _build(tmp_path)
    card = rf.score_rerankers(DATASET, rf.load_candidates(cands, sha, DATASET), {"reverse": lambda q, pool: pool[::-1]})
    assert card["metrics"]["overall"]["reverse"] != card["metrics"]["overall"]["first_stage"]


def test_scorecard_is_byte_identical_on_two_runs(tmp_path: Any) -> None:
    cands, sha = _build(tmp_path)
    assert _run(tmp_path, cands, sha, out="one.json") == _run(tmp_path, cands, sha, out="two.json")


def test_refuses_a_list_rebuilt_with_another_embedder(tmp_path: Any) -> None:
    _cands, sha = _build(tmp_path, "frozen.json")
    rebuilt, sha_rebuilt = _build(tmp_path, "rebuilt.json", salt="other-embedder")
    assert sha_rebuilt != sha
    assert _run(tmp_path, rebuilt, sha)[0] == 2
    with pytest.raises(rf.CandidateHashMismatch):
        rf.load_candidates(rebuilt, sha, DATASET)


def test_refuses_a_changed_dataset(tmp_path: Any) -> None:
    cands, sha = _build(tmp_path)
    with pytest.raises(rf.CandidateHashMismatch):
        rf.load_candidates(cands, sha, DATASET[:2])
