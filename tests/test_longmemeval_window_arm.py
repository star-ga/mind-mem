# Copyright 2026 STARGA, Inc.
"""The recent-window arm in the LongMemEval-S driver (opt-in, default off).

Each haystack session is one document, so the active session is the last
document and the window applies at size 1. Off, the driver's call, rows and
scorecard carry no trace of the arm.
"""

from __future__ import annotations

import json
from typing import Any

from benchmarks.longmemeval_full_run import main, run, score_one_question


def _question(qid: str = "q1") -> dict[str, Any]:
    texts = ["we chose the blue tent", "the dentist moved to tuesday", "blue paint for the shed", "lunch was pasta"]
    return {
        "question_id": qid,
        "question": "what blue things did we pick",
        "question_type": "single-session-user",
        "answer_session_ids": ["s0"],
        "haystack_session_ids": [f"s{i}" for i in range(len(texts))],
        "haystack_sessions": [[{"role": "user", "content": t}] for t in texts],
    }


def test_window_off_is_the_default_call() -> None:
    q = _question()
    base = score_one_question(q, "bm25_baseline", "all", 3, None)["retrieved"]
    assert score_one_question(q, "bm25_baseline", "all", 3, None, "", 0)["retrieved"] == base
    assert "s3" not in base  # the last session does not match the query


def test_window_on_puts_the_last_session_first_at_the_same_budget() -> None:
    q = _question()
    base = score_one_question(q, "bm25_baseline", "all", 3, None)["retrieved"]
    got = score_one_question(q, "bm25_baseline", "all", 3, None, "", 1)["retrieved"]
    assert got[0] == "s3"
    assert got[1:] == base[:2]
    assert len(got) == 3


def test_rows_record_the_arm_only_when_on(tmp_path: Any) -> None:
    off, on = str(tmp_path / "off.ndjson"), str(tmp_path / "on.ndjson")
    run("bm25_baseline", [_question()], off, k=3, qtimeout_s=120.0, progress_every=0)
    run("bm25_baseline", [_question()], on, k=3, qtimeout_s=120.0, progress_every=0, window=1)
    row_off = json.loads(open(off, encoding="utf-8").read())
    row_on = json.loads(open(on, encoding="utf-8").read())
    assert "arm" not in row_off
    assert row_on["arm"] == {"recent_window": 1}
    assert row_on["retrieved"][0] == "s3"


def test_scorecard_discloses_the_arm_only_when_on(tmp_path: Any) -> None:
    data = tmp_path / "data.json"
    data.write_text(json.dumps([_question()]), encoding="utf-8")
    cards = {}
    for name, extra in (("off", []), ("on", ["--recent-window", "1"])):
        card = tmp_path / f"{name}.md"
        argv = ["--adapter", "bm25_baseline", "--data-path", str(data), "--k", "3"]
        argv += ["--ndjson", str(tmp_path / f"{name}.ndjson"), "--scorecard", str(card), *extra]
        assert main(argv) == 0
        cards[name] = card.read_text(encoding="utf-8")
    assert "Recent-window arm" not in cards["off"]
    assert "Recent-window arm" in cards["on"]
