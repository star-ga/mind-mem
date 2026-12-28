# Copyright 2026 STARGA, Inc.
"""A limit of a run counts what is new: a finished item takes no place, so later runs reach the later items."""

from __future__ import annotations

import io
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from mind_mem import bootstrap_corpus, intel_scan
from mind_mem.block_parser import parse_file
from mind_mem.init_workspace import init

EDITS = ("intelligence", "proposed", "EDITS_PROPOSED.md")


@pytest.fixture
def ws(tmp_path: Path) -> str:
    root = str(tmp_path / "ws")
    init(root)
    return root


def _pair(n: int) -> dict[str, Any]:
    sides = {f"sig{s}": {"decision": f"D-20260101-{n:02d}{s}", "sig": {"id": f"CS-{n}-{s}", "priority": 6 - s}} for s in (1, 2)}
    return {**sides, "severity": "critical", "reason": f"contradiction {n}"}


def _scan(ws: str, pairs: list[dict[str, Any]], dead: list[str]) -> list[str]:
    path = os.path.join(ws, *EDITS)
    before = {b["ProposalId"] for b in parse_file(path)}
    drift = [{"signal": "dead_decisions", "evidence": dead}] if dead else []
    made = intel_scan.generate_proposals(pairs, drift, ws, {"counters": {}}, intel_scan.IntelReport())
    new = [b for b in parse_file(path) if b["ProposalId"] not in before]
    assert made == len(new), "the count of the run is not what it staged"
    return [b["TargetBlock"] for b in new]


def test_every_contradiction_is_proposed_after_some_runs(ws: str) -> None:
    pairs = [_pair(n) for n in range(8)]
    runs = [_scan(ws, pairs, []) for _ in range(4)]
    assert [len(run) for run in runs] == [3, 3, 2, 0]
    assert sorted(sum(runs, [])) == sorted(p["sig2"]["decision"] for p in pairs)


@pytest.mark.parametrize("status", ["staged", "applied", "rejected", "deferred", "rolled_back"])
def test_a_finished_proposal_takes_no_place_and_does_not_come_again(ws: str, status: str) -> None:
    pairs = [_pair(n) for n in range(4)]
    first = _scan(ws, pairs, [])
    path = Path(ws, *EDITS)
    path.write_text(path.read_text(encoding="utf-8").replace("\nStatus: staged\n", f"\nStatus: {status}\n"), encoding="utf-8")
    assert (len(first), _scan(ws, pairs, [])) == (3, [pairs[3]["sig2"]["decision"]])


def test_two_new_dead_decisions_come_in_each_run(ws: str) -> None:
    dead = [f"D-20260102-00{n}" for n in range(5)]
    assert [_scan(ws, [], dead) for _ in range(4)] == [dead[:2], dead[2:4], dead[4:], []]


def test_the_ids_of_one_run_follow_the_last_one(ws: str) -> None:
    _scan(ws, [_pair(n) for n in range(5)], [])
    _scan(ws, [_pair(n) for n in range(5)], ["D-20260102-001"])
    today = f"{datetime.now():%Y%m%d}"
    assert [b["ProposalId"] for b in parse_file(os.path.join(ws, *EDITS))] == [f"P-{today}-{n:03d}" for n in range(1, 7)]


def _transcript(folder: Path, name: str, messages: int, words: str = "We decided to keep the {} plan in part {}.") -> str:
    path = folder / f"{name}.jsonl"
    rows = [{"message": {"role": "user" if i % 2 == 0 else "assistant", "content": words.format(name, i)}} for i in range(messages)]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return str(path)


@pytest.fixture
def five(ws: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Five transcripts: the first brings nothing at all, the second a signal and no summary, the others both."""
    folder = tmp_path / "sessions"
    folder.mkdir()
    paths = [_transcript(folder, "empty", 1, "Good morning {} {}."), _transcript(folder, "short", 1)]
    paths += [_transcript(folder, f"long{n}", 6) for n in range(3)]
    monkeypatch.setattr(bootstrap_corpus, "find_recent_transcripts", lambda days=3: list(paths))
    return paths


def _run(ws: str, limit: int, day: str = "2026-01-01", dry_run: bool = False) -> tuple[int, int, int, int]:
    out = io.StringIO()
    return bootstrap_corpus._phase_transcripts(ws, dry_run=dry_run, max_transcripts=limit, today=day, entity_text=[], out=out)


def _summaries(ws: str) -> str:
    return "".join(p.read_text(encoding="utf-8") for p in sorted(Path(ws, "summaries", "daily").glob("*.md")))


def test_the_transcript_limit_reaches_every_transcript(ws: str, five: list[str]) -> None:
    runs = [_run(ws, 2) for _ in range(3)]
    assert [run[3] for run in runs] == [1, 2, 0], runs
    assert [run[2] > 0 for run in runs] == [True, True, False], runs
    assert all(os.path.basename(path) in _summaries(ws) for path in five[2:])


def test_a_transcript_that_the_session_end_summarised_still_gives_its_signals(ws: str, five: list[str]) -> None:
    from mind_mem.session_summarizer import write_summary
    from mind_mem.transcript_capture import read_transcript

    for path in five[2:]:
        messages, digest = read_transcript(path)
        assert write_summary(ws, path, messages, transcript_hash=digest)
    before, texts, out = _summaries(ws), [], io.StringIO()
    done = {"dry_run": False, "max_transcripts": 9, "today": "2026-01-01"}
    _read, _seen, written, summaries = bootstrap_corpus._phase_transcripts(ws, entity_text=texts, out=out, **done)
    assert written >= 4 and summaries == 0 and len(texts) == 5
    assert _summaries(ws) == before
    assert "3 transcript(s) had a stored summary: it was not written again" in out.getvalue()
    assert _run(ws, 1)[2:] == (0, 0), "what landed already took a place again"


def test_a_scan_leaves_half_of_the_backlog_to_a_person(ws: str) -> None:
    from mind_mem.apply_engine import stage_supersede_decision

    rows = "Status: active\nScope: global\nStatement: The queue holds ten jobs.\nRationale: r\nSupersedes: none\nTags: q\nSources: s\n"
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(f"\n[D-20260103-001]\nDate: 2026-01-03\n{rows}")
    dead = [f"D-20260102-{n:03d}" for n in range(1, 61)]
    runs = [_scan(ws, [], dead) for _ in range(20)]
    assert sum(map(len, runs)) == 15 and runs[-1] == []
    staged = stage_supersede_decision(ws, target="D-20260103-001", statement="It holds nine.", rationale="counted again")
    assert staged["Status"] == "staged"
    assert _scan(ws, [], dead) == [], "what waits counts, also what the scan did not stage"


def test_a_scan_with_one_place_stages_nothing(ws: str) -> None:
    from mind_mem.mm_cli import config_set

    config_set(os.path.join(ws, "mind-mem.json"), "proposal_budget", {"per_run": 3, "per_day": 6, "backlog_limit": 1})
    assert _scan(ws, [], ["D-20260102-001"]) == []


def test_a_summary_of_an_earlier_day_is_a_finished_transcript(ws: str, five: list[str]) -> None:
    assert _run(ws, 9)[3] == 3
    folder = Path(ws, "summaries", "daily")
    for path in list(folder.glob("*.md")):
        path.rename(folder / "2025-12-31.md")
    assert _run(ws, 1)[3] == 0, "a transcript with a summary was summarised again under the limit"


def test_a_dry_run_shows_the_transcripts_of_the_next_run(ws: str, five: list[str]) -> None:
    assert _run(ws, 2, dry_run=True)[3] == 1
    assert _run(ws, 2)[3] == 1
    assert _run(ws, 1, dry_run=True)[3] == 1
    assert _summaries(ws).count("TranscriptHash:") == 1, "the dry run wrote"


def test_no_limit_reads_every_transcript_as_before(ws: str, five: list[str]) -> None:
    assert [_run(ws, 0)[0], _run(ws, 0)[0]] == [5, 5]
