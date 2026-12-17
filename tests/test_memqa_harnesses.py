# Copyright 2026 STARGA, Inc.
"""MemBench and PersonaMem harnesses on three-case synthetic fixtures in the published layouts.

The scripted answerer stands in for a model, so these tests check the machinery
(isolation, packaging, recomputation, refusals), never a score anyone may cite.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks import repro_membench, repro_personamem  # noqa: E402
from benchmarks.memqa_harness import DatasetError, stable_order  # noqa: E402
from benchmarks.repro_metrics_qa import memqa_metrics, parse_choice  # noqa: E402
from benchmarks.repro_verify import verify_package  # noqa: E402

COMMON = ["--answerer", "scripted", "--k", "5", "--case-timeout", "120"]


def _turn(user: str, reply: str, time: str = "2024-01-01") -> dict:
    return {"user_message": user, "assistant_message": reply, "time": time}


def _membench() -> dict:
    return {
        "movies": [
            {
                "tid": 1,
                "message_list": [
                    [
                        _turn("My favourite film is Vertigo by Hitchcock.", "Noted, Vertigo."),
                        _turn("I watched it in Lisbon.", "Nice city."),
                    ],
                    [_turn("I also enjoy jazz records.", "Good taste.")],
                ],
                "QA": {
                    "question": "Which film does the user like most?",
                    "choices": {"A": "Casablanca", "B": "Vertigo Hitchcock", "C": "Alien", "D": "Heat"},
                    "ground_truth": "B",
                    "target_step_id": [[0, 0]],
                },
            },
            {
                "tid": 2,
                "message_list": [_turn("My sister lives in Oslo now.", "Cold there."), _turn("She moved for work.", "Exciting.")],
                "QA": {
                    "question": "Where does the user's sister live?",
                    "choices": ["Madrid", "Rome", "Oslo", "Cairo"],
                    "ground_truth": "C",
                    "target_step_id": [[0, 0]],
                },
            },
        ],
        "pets": [
            {
                "tid": 3,
                "message_list": [_turn("Our dog is a beagle named Biscuit.", "Cute name.")],
                "QA": {
                    "question": "What breed is the user's dog?",
                    # The gold answer here shares no word with the memory, so the
                    # scripted answerer gets it wrong: a run that scores every case
                    # correct no matter what would show up as 3/3.
                    "choices": {"A": "beagle Biscuit", "B": "poodle", "C": "husky", "D": "pug"},
                    "ground_truth": "B",
                    "target_step_id": [[0, 0]],
                },
            }
        ],
    }


def _write_membench(tmp_path, data=None) -> tuple[str, str]:
    path = tmp_path / "simple.json"
    body = json.dumps(data or _membench()).encode("utf-8")
    path.write_bytes(body)
    return str(path), hashlib.sha256(body).hexdigest()


def _run_membench(tmp_path, name: str) -> str:
    data, digest = _write_membench(tmp_path)
    out = str(tmp_path / name)
    rc = repro_membench.main(["--data-path", data, "--sha256", digest, "--out", out, *COMMON])
    assert rc == 0
    return out


def test_membench_runs_three_cases_byte_identically_and_verifies(tmp_path):
    first, second = _run_membench(tmp_path, "run1"), _run_membench(tmp_path, "run2")
    card = open(os.path.join(first, "scorecard.md"), "rb").read()
    assert card == open(os.path.join(second, "scorecard.md"), "rb").read()
    for name in ("metrics.json", "raw.ndjson", "dataset.json"):
        assert open(os.path.join(first, name), "rb").read() == open(os.path.join(second, name), "rb").read()
    report = verify_package(first)
    assert report.passed, report.render()
    metrics = json.load(open(os.path.join(first, "metrics.json"), encoding="utf-8"))
    assert metrics["overall"] == {"n": 3, "correct": 2, "accuracy": 0.666667}
    assert metrics["by_category"]["simple/pets"]["correct"] == 0
    assert metrics["retrieval"]["hit@5"] == 1.0
    assert set(metrics["by_category"]) == {"simple/movies", "simple/pets"}
    manifest = json.load(open(os.path.join(first, "manifest.json"), encoding="utf-8"))
    config = manifest["pinned"]["config"]["effective"]
    assert config["answerer"] == "scripted" and config["temperature"] == 0 and config["judge"].startswith("none")
    assert manifest["headline_claim"] is False
    assert "scorecard.md" in manifest["artifacts"]
    assert b"**Judge:** none" in card and b"**Answerer:** scripted" in card


def test_each_membench_case_ran_in_its_own_child(tmp_path):
    out = _run_membench(tmp_path, "run")
    rows = [json.loads(line) for line in open(os.path.join(out, "raw.ndjson"), encoding="utf-8")]
    assert [r["unit_status"] for r in rows] == ["ok", "ok", "ok"]
    assert all(r["retrieved"] and r["context_sha256"] for r in rows)


@pytest.mark.parametrize("target", ["raw.ndjson", "scorecard.md"])
def test_a_tampered_artifact_fails_verification(tmp_path, target):
    out = _run_membench(tmp_path, "run")
    path = os.path.join(out, target)
    body = open(path, "rb").read()
    open(path, "wb").write(body.replace(b'"correct":true', b'"correct":false', 1) if target == "raw.ndjson" else body + b"\n")
    assert not verify_package(out).passed


def test_a_verdict_the_answer_does_not_support_is_reported():
    row = {
        "benchmark": "MemBench",
        "unit_id": "x",
        "options": ["a", "b"],
        "answer_index": 0,
        "answer_raw": "B",
        "chosen_index": 0,
        "correct": True,
    }
    metrics = memqa_metrics([row])
    assert metrics["integrity"]["rows_whose_stored_verdict_disagrees_with_their_evidence"] == ["x"]
    assert metrics["overall"]["correct"] == 0


def test_a_killed_case_is_scored_wrong_and_counted():
    row = {
        "benchmark": "MemBench",
        "unit_id": "k",
        "options": ["a", "b"],
        "answer_index": 0,
        "answer_raw": "",
        "chosen_index": None,
        "correct": False,
        "unit_status": "timeout",
    }
    metrics = memqa_metrics([row])
    assert metrics["integrity"]["killed_or_crashed"] == 1 and metrics["overall"]["n"] == 1


def test_parse_choice_takes_the_first_letter_in_range():
    assert parse_choice("The answer is C.", 4) == 2
    assert parse_choice("E", 4) is None and parse_choice("", 4) is None


def test_membench_refuses_a_file_other_than_the_pinned_one(tmp_path):
    data, _ = _write_membench(tmp_path)
    with pytest.raises(DatasetError, match="not the pinned"):
        repro_membench.main(["--data-path", data, "--sha256", "0" * 64, "--out", str(tmp_path / "o"), *COMMON])


def test_membench_refuses_a_missing_local_copy_instead_of_downloading(tmp_path):
    with pytest.raises(DatasetError, match="nothing is downloaded"):
        repro_membench.main(["--data-path", str(tmp_path / "absent.json"), "--out", str(tmp_path / "o"), *COMMON])


def test_membench_refuses_an_item_with_a_missing_field(tmp_path):
    data = _membench()
    del data["pets"][0]["QA"]["ground_truth"]
    with pytest.raises(repro_membench.MemBenchFormatError, match=r"simple/pets\[0\].*ground_truth"):
        repro_membench.normalise(data, "simple")


def _write_personamem(tmp_path) -> tuple[str, str]:
    histories = {
        "h1.json": [
            {"role": "user", "content": "I only drink green tea in the morning."},
            {"role": "assistant", "content": "Green tea, got it."},
        ],
        "h2.json": {"chat_history": [{"role": "user", "content": "I prefer aisle seats on long flights."}]},
        "h3.json": [{"role": "user", "content": "I am learning the cello on weekends."}],
    }
    for name, body in histories.items():
        (tmp_path / "chat").mkdir(exist_ok=True)
        (tmp_path / "chat" / name).write_text(json.dumps(body), encoding="utf-8")
    rows = [
        ("p1", "What should I drink this morning?", "green tea morning", ["black coffee", "orange juice"], "drink", "chat/h1.json"),
        (
            "p2",
            '{"role": "user", "content": "Which seat should I book?"}',
            "aisle seats long flights",
            ["window", "middle"],
            "travel",
            "chat/h2.json",
        ),
        ("p3", "What hobby am I practising?", "cello weekends", ["piano", "chess"], "hobby", "chat/h3.json"),
    ]
    import csv
    import io

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["persona_id", "chat_history_32k_link", "user_query", "correct_answer", "incorrect_answers", "pref_type"])
    for pid, q, right, wrong, pref, link in rows:
        w.writerow([pid, link, q, right, json.dumps(wrong), pref])
    path = tmp_path / "benchmark.csv"
    path.write_text(buf.getvalue(), encoding="utf-8")
    return str(path), hashlib.sha256(path.read_bytes()).hexdigest()


def test_personamem_runs_three_cases_byte_identically_and_verifies(tmp_path):
    csv_path, digest = _write_personamem(tmp_path)
    outs = []
    for name in ("run1", "run2"):
        out = str(tmp_path / name)
        assert repro_personamem.main(["--data-path", csv_path, "--sha256", digest, "--out", out, *COMMON]) == 0
        outs.append(out)
    card = open(os.path.join(outs[0], "scorecard.md"), "rb").read()
    assert card == open(os.path.join(outs[1], "scorecard.md"), "rb").read()
    assert verify_package(outs[0]).passed
    metrics = json.load(open(os.path.join(outs[0], "metrics.json"), encoding="utf-8"))
    assert metrics["overall"]["correct"] == 3 and metrics["retrieval"]["n_with_gold_turns"] == 0
    dataset = json.load(open(os.path.join(outs[0], "dataset.json"), encoding="utf-8"))
    assert set(dataset["file_sha256"]) == {"benchmark/text/benchmark.csv", "chat/h1.json", "chat/h2.json", "chat/h3.json"}


def test_personamem_option_order_is_fixed_by_the_case_not_by_a_generator():
    assert stable_order("p1\x00q", ["x", "y", "z"]) == stable_order("p1\x00q", ["x", "y", "z"])
    assert sorted(stable_order("p1\x00q", ["x", "y", "z"])) == [0, 1, 2]


def test_personamem_refuses_a_csv_without_a_required_column():
    with pytest.raises(repro_personamem.PersonaMemFormatError, match="pref_type"):
        repro_personamem.normalise(
            "persona_id,chat_history_32k_link,user_query,correct_answer,incorrect_answers\n", "chat_history_32k_link", lambda _l: []
        )
