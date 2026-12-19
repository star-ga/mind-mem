# Copyright 2026 STARGA, Inc.
"""Cases of the floor calibration and the rerank depth that the first tests did not reach.

The default scoring date is today in UTC, as the recall seam resolves it; the
calibration copy writes nothing through a link back into the workspace; each
verdict boundary is held; a duplicate key is refused for being a duplicate; a
folder that is no workspace is refused; the CLI flags reach the calibration;
and the decomposition path hands the caller's rerank depth to every sub-query.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import date
from pathlib import Path

import pytest
from test_expanded_rerank_depth import CE_ON, VARIANTS, _Recorder, build  # noqa: F401  (fixture)
from test_namespace_floor_calibration import _TOPICS, _clear_labels, _labels, _workspace

from mind_mem import namespace_floor_calibration as cal
from mind_mem.scoring_instant import resolve_scoring_instant


def _tree(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def test_the_default_scoring_date_is_today_in_utc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _LocalDate(date):
        @classmethod
        def today(cls) -> "_LocalDate":  # a host clock a day off from UTC
            return cls(1999, 1, 1)

    monkeypatch.setattr(cal, "date", _LocalDate)
    report = cal.calibrate(_workspace(tmp_path), _clear_labels(tmp_path), min_samples=3, required_ratio=1.5)
    assert report["scoring_instant"] == resolve_scoring_instant(None).isoformat()


def test_the_calibration_copy_writes_nothing_through_a_link(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    for part in (".mind-mem", "memory"):
        target = outside / part
        if (ws / part).exists():
            shutil.move(str(ws / part), str(target))
        else:
            target.mkdir()
        os.symlink(target, ws / part)
    before = _tree(outside)
    cal.calibrate(ws, _clear_labels(tmp_path), min_samples=3, required_ratio=1.5)
    assert _tree(outside) == before


def test_a_ratio_equal_to_the_required_ratio_is_a_floor() -> None:
    assert cal._verdict([10.0] * 5, [1.0] * 5, required_ratio=10, min_samples=5)["verdict"] == "floor"


def test_noise_that_is_never_positive_has_its_own_verdict() -> None:
    assert cal._verdict([1.0] * 5, [0.0] * 5, required_ratio=2, min_samples=5)["verdict"] == "no_positive_noise"


def test_too_few_noise_scores_propose_nothing_and_enough_do() -> None:
    assert cal._verdict([50.0] * 5, [1.0], required_ratio=10, min_samples=5)["verdict"] == "too_few"
    assert cal._verdict([50.0] * 5, [1.0] * 6, required_ratio=10, min_samples=5)["verdict"] == "floor"
    assert cal._verdict([50.0] * 5, [1.0] * 5, required_ratio=10, min_samples=5)["verdict"] == "floor"


def test_a_duplicate_key_is_refused_for_the_duplicate(tmp_path: Path) -> None:
    one = '{"query": "a", "relevant": ["A"]}'
    path = tmp_path / "dup.json"
    path.write_text(f'{{"queries": [{one}], "queries": [{one}]}}', encoding="utf-8")
    with pytest.raises(cal.LabelError, match="duplicate key"):
        cal.calibrate(_workspace(tmp_path), path)


def test_a_folder_that_is_no_workspace_is_refused(tmp_path: Path) -> None:
    bare = tmp_path / "bare"
    bare.mkdir()
    with pytest.raises(cal.LabelError, match="not a workspace"):
        cal.calibrate(bare, _clear_labels(tmp_path))


def _cli(ws: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: str) -> dict:
    from mind_mem import mm_cli

    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    assert mm_cli.main(["namespace-floors", "calibrate", *args]) == 0
    return json.loads(capsys.readouterr().out)


def test_the_cli_min_samples_flag_reaches_the_calibration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    ws = _workspace(tmp_path)
    four = _labels(tmp_path, [{"query": f"{t} keeper weekly", "relevant": [f"SIG-{i}"]} for i, t in enumerate(_TOPICS[:4])])
    default = _cli(ws, monkeypatch, capsys, "--labels", str(four), "--required-ratio", "1.5")
    assert default["namespaces"]["workspace"]["verdict"] == "too_few"
    flagged = _cli(ws, monkeypatch, capsys, "--labels", str(four), "--required-ratio", "1.5", "--min-samples", "3")
    assert flagged["min_samples"] == 3 and flagged["namespaces"]["workspace"]["verdict"] == "floor"


def test_the_cli_scoring_instant_flag_reaches_the_calibration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    ws = _workspace(tmp_path)
    report = _cli(ws, monkeypatch, capsys, "--labels", str(_clear_labels(tmp_path)), "--scoring-instant", "2026-01-02")
    assert report["scoring_instant"] == "2026-01-02"


def test_decomposition_hands_the_callers_depth_to_every_sub_query(build, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    config = {
        **CE_ON,
        "query_expansion": {"enabled": False, "auto_enable": False},
        "retrieval": {**CE_ON["retrieval"], "query_decomposition": {"enabled": True}},
    }
    rec = _Recorder()
    hb, _ = build(config, rec)
    monkeypatch.setattr("mind_mem.query_planner.decompose_query", lambda query, **kw: list(VARIANTS))
    hb.search("q", "/ws", limit=10, rerank_depth=25)
    assert rec.seen == [25] * len(VARIANTS), rec.seen
