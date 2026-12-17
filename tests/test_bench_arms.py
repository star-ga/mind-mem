# Copyright 2026 STARGA, Inc.
"""The two opt-in arms as the benchmark harnesses see them.

Off is the load-bearing case: no child flag, no scorecard key, no packer
config, and the ranked list as it came. On, each arm must reach the context.
"""

from __future__ import annotations

import argparse
import os
import sys

import pytest

_BENCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks")
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

import bench_arms  # noqa: E402

from mind_mem import evidence_time_order  # noqa: E402


def _args(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    bench_arms.add_arm_args(parser)
    return parser.parse_args(list(argv))


def _hit(dia: str, text: str, speaker: str = "Emma") -> dict:
    return {"_id": f"DIA-{dia.replace(':', '-')}", "excerpt": f"[{speaker}] {text}", "speaker": speaker, "DiaID": dia}


SAMPLE = {
    "conversation": {
        "speaker_a": "Emma",
        "speaker_b": "Noah",
        "session_1_date_time": "1 May 2023",
        "session_1": [
            {"speaker": "speaker_a", "dia_id": "D1:1", "text": "I adopted a cat."},
            {"speaker": "speaker_b", "dia_id": "D1:2", "text": "What is its name?"},
        ],
        "session_2_date_time": "9 May 2023",
        "session_2": [
            {"speaker": "speaker_a", "dia_id": "D2:1", "text": "The cat is called Miso."},
            {"speaker": "speaker_b", "dia_id": "D2:2", "text": "Miso likes the garden."},
            {"speaker": "speaker_a", "dia_id": "D2:3", "text": "We moved to Lisbon."},
        ],
    }
}


def test_constants_match_the_product_arm() -> None:
    assert bench_arms.ARM_KEY == evidence_time_order.ARM_KEY
    assert bench_arms.ARM_ON == evidence_time_order.ARM_ON


def test_both_arms_off_change_nothing() -> None:
    args = _args()
    ranked = [_hit("D2:1", "a"), _hit("D1:1", "b")]
    assert bench_arms.arms_on(args) == {}
    assert bench_arms.arm_cmd(args) == []
    assert bench_arms.arm_record(args) == {}
    assert bench_arms.pack_config(args) is None
    assert bench_arms.retrieval_limit(args, 18) == 18
    assert bench_arms.apply_window(ranked, [], args, 18) == ranked
    assert bench_arms.window_doc_ids(["s0", "s1"], ["s1", "s0"], 0, 1) == ["s1"]


def test_arm_flags_round_trip_to_a_child_process() -> None:
    args = _args("--evidence-time-order", "all", "--recent-window", "3")
    assert bench_arms.arm_record(args) == {"arms": {"evidence_time_order": "all", "recent_window": 3}}
    assert bench_arms.pack_config(args) == {"evidence_time_order": "all"}
    child = _args(*bench_arms.arm_cmd(args))
    assert bench_arms.arms_on(child) == bench_arms.arms_on(args)
    assert bench_arms.retrieval_limit(args, 18) == 21


def test_bad_arm_values_are_refused() -> None:
    with pytest.raises(SystemExit):
        _args("--evidence-time-order", "temporal")
    with pytest.raises(SystemExit):
        _args("--recent-window", "-1")
    with pytest.raises(ValueError):
        bench_arms.arms_on(argparse.Namespace(evidence_time_order=None, recent_window=-1))


def test_locomo_corpus_is_every_turn_in_time_order() -> None:
    corpus = bench_arms.locomo_corpus(SAMPLE)
    assert [b["DiaID"] for b in corpus] == ["D1:1", "D1:2", "D2:1", "D2:2", "D2:3"]
    assert corpus[3] == {
        "_id": "DIA-D2-2",
        "excerpt": "[Noah] Miso likes the garden.",
        "speaker": "Noah",
        "Date": "9 May 2023",
        "DiaID": "D2:2",
    }


def test_window_arm_keeps_the_budget() -> None:
    corpus = bench_arms.locomo_corpus(SAMPLE)
    ranked = [_hit("D2:1", "x"), _hit("D1:2", "y"), _hit("D1:1", "z"), _hit("D2:3", "w")]
    got = bench_arms.apply_window(ranked, corpus, _args("--recent-window", "2"), 3)
    assert [b["DiaID"] for b in got] == ["D2:2", "D2:3", "D1:2"]
    assert all(b.get("recent_window") for b in got[:2])


def test_window_arm_over_one_block_sessions() -> None:
    docs = ["s0", "s1", "s2", "s3"]
    ranked = ["s1", "s3", "s0", "s2"]
    assert bench_arms.window_doc_ids(docs, ranked, 1, 3) == ["s3", "s1", "s0"]
    # Every session is one block, so a window of two never fits: unchanged.
    assert bench_arms.window_doc_ids(docs, ranked, 2, 3) == ["s1", "s3", "s0"]
