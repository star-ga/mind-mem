# Copyright 2026 STARGA, Inc.
"""P7390: opt-in exact-search replay of sampled live recalls."""

from __future__ import annotations

import json
import os
from fractions import Fraction

from mind_mem import recall_replay as rr
from mind_mem.admissibility import admit_corpus

GOOD = [{"_id": f"B-{n}", "Statement": f"s{n}", "Status": "active"} for n in range(12)]
HELD = {"_id": "B-HELD", "Statement": "held", "Status": "pending"}  # withheld by admission
CORPUS = [*GOOD, HELD]


def _blocks(_ws: str) -> list[dict]:
    return [dict(b) for b in CORPUS]


def _rank_by(order: list[str]):
    def rank(_ws: str, _row: dict, blocks) -> list[str]:
        present = {b["_id"] for b in blocks}
        return [i for i in order if i in present]

    return rank


FORWARD = [HELD["_id"], *(b["_id"] for b in GOOD)]


def _record(tmp_path, served: list[str], query: str = "q") -> str:
    ws = str(tmp_path)
    rr.record_sample(ws, query, 10, served, load_blocks=_blocks)
    return ws


def _replay(ws: str, order: list[str], **kwargs):
    return rr.replay_samples(ws, load_blocks=_blocks, exact_rank=_rank_by(order), **kwargs)


def test_overlap_is_one_when_both_sides_use_exact_search(tmp_path) -> None:
    served = [b["_id"] for b in GOOD][:10]
    ws = _record(tmp_path, served)
    report = _replay(ws, [b["_id"] for b in GOOD])
    assert report["status"] == "ok"
    assert report["overlap_at_k"] == 1.0


def test_reversed_ranking_scores_at_or_below_chance(tmp_path) -> None:
    ids = [b["_id"] for b in GOOD]
    ws = _record(tmp_path, ids[:10])
    report = _replay(ws, list(reversed(ids)))
    assert report["overlap_at_k"] <= report["chance_overlap_at_k"]
    assert report["overlap_at_k"] < 1.0


def test_chance_row_is_exact() -> None:
    assert rr.expected_chance_overlap(100, 10) == Fraction(1, 10)
    assert rr.expected_chance_overlap(4, 10) == Fraction(1)
    assert rr.expected_chance_overlap(0, 10) == Fraction(0)


def test_skipping_admit_corpus_on_one_side_fails_the_quarantine_fixture(tmp_path) -> None:
    served = [b["_id"] for b in GOOD][:10]
    ws = _record(tmp_path, served)
    honest = _replay(ws, FORWARD)
    assert honest["overlap_at_k"] == 1.0  # HELD is withheld, so it cannot displace a served block
    # positive control: an exact side that skips admission ranks the held block first
    leaky = rr.replay_samples(ws, load_blocks=_blocks, admit=lambda b: list(b), exact_rank=_rank_by(FORWARD))
    assert leaky["status"] == "unverified"  # corpus digest no longer matches what was served


def test_changed_corpus_is_unverified_and_reports_no_number(tmp_path) -> None:
    ws = _record(tmp_path, [b["_id"] for b in GOOD][:10])

    def changed(_ws: str) -> list[dict]:
        return [*_blocks(_ws), {"_id": "B-NEW", "Statement": "new", "Status": "active"}]

    report = rr.replay_samples(ws, load_blocks=changed, exact_rank=_rank_by(FORWARD))
    assert report["status"] == "unverified"
    assert "overlap_at_k" not in report and "chance_overlap_at_k" not in report


def test_no_samples_is_unverified(tmp_path) -> None:
    report = _replay(str(tmp_path), FORWARD)
    assert report["status"] == "unverified"
    assert "overlap_at_k" not in report


def _workspace(tmp_path, flag: bool, count: int = 14):
    ws = tmp_path
    (ws / "decisions").mkdir()
    lines = "".join(
        f"[D-20260101-{n:03d}]\nDate: 2026-01-01\nStatus: active\nStatement: quartz widget item {n}\n\n" for n in range(1, count + 1)
    )
    (ws / "decisions" / "DECISIONS.md").write_text(lines, encoding="utf-8")
    cfg = {"recall": {"replay_sample": {"enabled": True}}} if flag else {}
    (ws / "mind-mem.json").write_text(json.dumps(cfg), encoding="utf-8")
    return str(ws)


def _sample_lines(ws: str) -> list[dict]:
    with open(rr.sample_path(ws), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def test_engine_recall_flag_off_records_nothing_and_result_is_identical(tmp_path) -> None:
    from mind_mem.recall import recall

    ws = _workspace(tmp_path, flag=False)
    off = recall(ws, "quartz widget", scoring_instant=None)
    assert not os.path.exists(rr.sample_path(ws))
    (tmp_path / "mind-mem.json").write_text(json.dumps({"recall": {"replay_sample": {"enabled": True}}}), encoding="utf-8")
    on = recall(ws, "quartz widget", scoring_instant=None)
    assert json.dumps(on, sort_keys=True, default=str) == json.dumps(off, sort_keys=True, default=str)
    assert [r["entry"] for r in _sample_lines(ws)] == ["engine"]


def test_mcp_recall_records_a_served_sample_when_on_and_none_when_off(tmp_path, monkeypatch) -> None:
    from mind_mem.mcp.tools.recall import _recall_impl

    ws = _workspace(tmp_path, flag=False)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    off = json.loads(_recall_impl(query="quartz widget", limit=10))
    assert off["count"] > 0
    assert not os.path.exists(rr.sample_path(ws))
    (tmp_path / "mind-mem.json").write_text(json.dumps({"recall": {"replay_sample": {"enabled": True}}}), encoding="utf-8")
    _recall_impl(query="quartz widget", limit=10)
    rows = _sample_lines(ws)
    assert [r["entry"] for r in rows] == ["mcp"] and rows[0]["served"]


def test_mcp_recall_with_a_filter_is_counted_not_replayed(tmp_path, monkeypatch) -> None:
    from mind_mem.mcp.tools.recall import _recall_impl

    ws = _workspace(tmp_path, flag=True)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    _recall_impl(query="quartz widget", limit=10, active_only=True)
    assert _sample_lines(ws) == [{"dropped": rr.NOT_PLAIN, "entry": "mcp"}]


def test_real_replay_of_an_engine_recall_is_exact(tmp_path) -> None:
    from mind_mem.recall import recall

    ws = _workspace(tmp_path, flag=True)
    recall(ws, "quartz widget", scoring_instant=None)
    report = rr.replay_samples(ws)
    assert report["status"] == "ok" and report["verified"] == 1
    assert report["overlap_at_k"] == 1.0  # same pipeline both sides: no pipeline mismatch


def test_real_replay_of_an_mcp_recall_is_exact(tmp_path, monkeypatch) -> None:
    from mind_mem.mcp.tools.recall import _recall_impl

    ws = _workspace(tmp_path, flag=True)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    _recall_impl(query="quartz widget", limit=10)
    report = rr.replay_samples(ws)
    assert report["status"] == "ok" and report["overlap_at_k"] == 1.0


def test_real_replay_detects_a_different_served_list(tmp_path) -> None:
    from mind_mem.recall import recall

    ws = _workspace(tmp_path, flag=True)
    recall(ws, "quartz widget", scoring_instant=None)
    row = _sample_lines(ws)[0]
    row["served"] = ["D-20260101-013", "D-20260101-014"]  # positive control: a list the pipeline would not serve
    with open(rr.sample_path(ws), "w", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    assert rr.replay_samples(ws)["overlap_at_k"] < 1.0


def test_non_exact_vector_provider_is_unverified(tmp_path) -> None:
    ws = _record(tmp_path, [b["_id"] for b in GOOD][:10])
    report = rr.replay_samples(ws, load_blocks=_blocks, exact_rank=_rank_by(FORWARD), provider=lambda _ws: "qdrant")
    assert report["status"] == "unverified" and report["reason"] == "vector_provider_not_exact"


def test_cli_registered_and_runs(tmp_path, monkeypatch, capsys) -> None:
    from mind_mem import mm_cli

    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(tmp_path))
    assert mm_cli.main(["recall-replay"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "unverified"


def test_admit_corpus_is_the_default_filter() -> None:
    assert rr.replay_samples.__kwdefaults__["admit"] is admit_corpus
