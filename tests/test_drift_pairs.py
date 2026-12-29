"""The drift scan of a large corpus ends in time, gives the same signals as a full comparison, and names its limits."""

from __future__ import annotations

import random
import time
from itertools import combinations
from pathlib import Path

import pytest
from test_mic_map_bench import _active_tracer

from mind_mem import drift_detector
from mind_mem.drift_detector import DriftDetector, _jaccard, _trigrams
from mind_mem.init_workspace import init

FIRST, MIDDLE, LAST = ("ga", "re", "mo", "ti", "ku", "ble"), ("te", "dis", "nor", "vi", "sha"), ("way", "ler", "mint", "ox")
WORDS = [a + b + c for a in FIRST for b in MIDDLE for c in LAST]


def _texts(count: int, alike: bool = False) -> list[str]:
    chance = random.Random(508)
    if alike:
        return [f"The gateway keeps the queue of team {n} in the first store and reports each error" for n in range(count)]
    return [" ".join(chance.choices(WORDS, k=14)) for _ in range(count)]


def _workspace(root: Path, texts: list[str]) -> str:
    init(str(root))
    body = [f"[D-20260101-{n:04d}]\nDate: 2026-01-01\nStatus: active\nStatement: {text}\n\n---\n\n" for n, text in enumerate(texts)]
    (root / "decisions" / "DECISIONS.md").write_text("".join(body), encoding="utf-8")
    return str(root)


def test_the_similarity_is_that_of_the_sets() -> None:
    from mind_mem.drift_pairs import Pairs

    texts = [*_texts(40), "", "ab", "ab"]
    sets = [_trigrams(text) for text in texts]
    expected = {(i, j): _jaccard(sets[i], sets[j]) for i, j in combinations(range(len(sets)), 2)}
    found = {(i, j): similarity for i, near in Pairs(texts, sets).alike(0.0) for j, similarity in near}
    assert found == pytest.approx(expected)
    alike = {(i, j) for i, near in Pairs(texts, sets).alike(0.35) for j, _similarity in near}
    assert alike == {pair for pair, value in expected.items() if value >= 0.35}


@pytest.mark.parametrize("alike", [False, True])
@pytest.mark.parametrize(("count", "seconds"), [(1_000, 2.0), (5_000, 20.0)])
def test_a_large_corpus_ends_in_time(tmp_path: Path, count: int, seconds: float, alike: bool, record_property) -> None:
    detector = DriftDetector(_workspace(tmp_path, _texts(count, alike)))
    blocks = detector._load_blocks()
    assert len(blocks) == count
    detector._load_blocks = lambda: blocks  # the time of the scan, not of the parser
    start = time.process_time()
    signals = detector.scan()
    took = time.process_time() - start
    record_property("seconds", took)
    print(f"{count} decisions, alike={alike}: {took:.2f} s, {len(signals)} signals")
    assert len(signals) <= drift_detector.MAX_SIGNALS
    assert [line.split(" pairs")[0] for line in detector.limits if "compared" in line] == (
        [] if count == 1_000 else ["1000000 of 12497500"]
    )
    tracer = _active_tracer()
    if tracer is not None:  # the time is then that of the tracer: the rows without one judge the bound
        pytest.skip(f"the scan took {took:.2f} s under a line tracer ({tracer}), so the bound of {seconds} s is not judged here")
    assert took < seconds


def test_a_scan_over_the_limit_names_it_and_still_finds_the_near_twins(tmp_path: Path, monkeypatch) -> None:
    from mind_mem import drift_pairs

    monkeypatch.setattr(drift_pairs, "MAX_PAIRS", 2_000)
    texts = _texts(200)
    twins = [(f"D-20260101-{n:04d}", f"D-20260101-{n + 100:04d}") for n in range(0, 100, 10)]
    for n in range(0, 100, 10):
        texts[n] += f" quasar{n}"
        texts[n + 100] = texts[n] + " again"
    detector = DriftDetector(_workspace(tmp_path, texts))
    found = {(signal.block_a_id, signal.block_b_id) for signal in detector.scan()}
    assert set(twins) <= found
    assert len(detector.limits) == 1 and "2000 of 19900 pairs" in detector.limits[0]


def test_the_strongest_signals_stay_and_the_report_of_a_scan_names_the_limit(tmp_path: Path, monkeypatch) -> None:
    from mind_mem.intel_scan import IntelReport, _run_semantic_drift_detector

    monkeypatch.setattr(drift_detector, "MAX_SIGNALS", 5)
    texts = _texts(12, alike=True)
    ws = _workspace(tmp_path, texts)
    report = IntelReport()
    _run_semantic_drift_detector(ws, {}, report)
    assert "5 of 66 signals were kept" in report.text()


def test_a_small_corpus_meets_no_limit(tmp_path: Path) -> None:
    detector = DriftDetector(_workspace(tmp_path, _texts(30, alike=True)))
    assert len(detector.scan()) == 435 and detector.limits == []


def test_a_modality_that_is_no_text_does_not_stop_the_scan(tmp_path: Path) -> None:
    detector = DriftDetector(str(tmp_path))
    assert not detector._detect_modality_conflict({"ConstraintSignatures": [{"modality": ["must"]}]}, {})
