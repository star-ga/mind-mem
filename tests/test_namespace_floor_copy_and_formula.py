"""M3: the floor calibration's workspace copy and its reported numbers.

A link in the workspace that points nowhere, or back into the workspace,
cannot be copied as data. The calibration then refuses with one JSON error
and exit code 2, naming the link by its path inside the workspace, never the
host path. The proposed floor is the geometric mean of the lowest correct
score and the highest noise score, and the evidence names the scoring date.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

import pytest
from test_namespace_floor_calibration import _clear_labels, _workspace

from mind_mem import namespace_floor_calibration as cal


def _run(ws: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, dict]:
    from mind_mem import mm_cli

    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    rc = mm_cli.main(["namespace-floors", "calibrate", *args])
    return rc, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("kind", ["dangling", "cycle"])
def test_a_link_that_cannot_be_copied_is_one_json_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, kind: str) -> None:
    ws = _workspace(tmp_path)
    if kind == "dangling":
        os.symlink(tmp_path / "missing.md", ws / "memory" / "stale-link.md")
        name, why = "memory/stale-link.md", "points nowhere"
    else:
        os.symlink(ws, ws / "memory" / "loop")
        name, why = "memory/loop", "points back to a folder that holds it"
    labels = _clear_labels(tmp_path)
    rc, out = _run(ws, monkeypatch, capsys, "--labels", str(labels), "--required-ratio", "1.5", "--min-samples", "3")
    assert rc == 2
    assert set(out) == {"error"}
    assert out["error"].endswith(f"(it {why}): {name}")  # refused before any copy starts
    assert str(tmp_path) not in out["error"]
    with pytest.raises(cal.LabelError, match="cannot be copied"):
        cal.calibrate(ws, labels, min_samples=3, required_ratio=1.5)


def test_a_bad_link_behind_a_linked_folder_names_the_folder_link(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    ws = _workspace(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(tmp_path / "missing.md", outside / "stale.md")
    os.symlink(outside, ws / "memory" / "ext")
    rc, out = _run(ws, monkeypatch, capsys, "--labels", str(_clear_labels(tmp_path)), "--required-ratio", "1.5", "--min-samples", "3")
    assert rc == 2 and set(out) == {"error"}
    assert out["error"].endswith(": memory/ext") and str(tmp_path) not in out["error"]


def test_a_bad_link_in_the_ledger_the_copy_leaves_out_is_no_refusal(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    ledger = ws / cal._LEDGER_DIR
    ledger.mkdir(parents=True, exist_ok=True)
    os.symlink(tmp_path / "missing.md", ledger / "stale.md")
    report = cal.calibrate(ws, _clear_labels(tmp_path), min_samples=3, required_ratio=1.5)
    assert report["namespaces"]["workspace"]["verdict"] == "floor"


def test_a_workspace_without_links_still_calibrates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    rc, out = _run(
        _workspace(tmp_path), monkeypatch, capsys, "--labels", str(_clear_labels(tmp_path)), "--required-ratio", "1.5", "--min-samples", "3"
    )
    assert rc == 0 and out["namespaces"]["workspace"]["verdict"] == "floor"


def test_the_floor_is_the_geometric_mean_of_the_gap(tmp_path: Path) -> None:
    report = cal.calibrate(_workspace(tmp_path), _clear_labels(tmp_path), min_samples=3, required_ratio=1.5)
    entry = report["namespaces"]["workspace"]
    low, high = entry["correct_min"], entry["noise_max"]
    assert low > high > 0
    floor = entry["proposed"]["floor"]
    assert floor == cal._sig(math.sqrt(low * high))
    assert not math.isclose(floor, (low + high) / 2, rel_tol=1e-3)


def test_the_evidence_names_the_scoring_date(tmp_path: Path) -> None:
    from datetime import date

    report = cal.calibrate(
        _workspace(tmp_path), _clear_labels(tmp_path), min_samples=3, required_ratio=1.5, scoring_instant=date(2026, 1, 2)
    )
    evidence = report["namespaces"]["workspace"]["proposed"]["evidence"]
    assert evidence["scoring_instant"] == "2026-01-02"


def test_a_dangling_link_named_like_the_ledger_is_skipped_as_the_copy_skips_it(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    ledger = ws / cal._LEDGER_DIR
    if ledger.exists():
        shutil.rmtree(ledger)
    os.symlink(tmp_path / "missing-ledger", ledger)
    report = cal.calibrate(ws, _clear_labels(tmp_path), min_samples=3, required_ratio=1.5)
    assert report["namespaces"]["workspace"]["verdict"] == "floor"


@pytest.mark.parametrize("failed", ["", "memory/secret.md"])
def test_a_copy_that_the_system_refuses_is_one_json_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, failed: str) -> None:
    ws = _workspace(tmp_path)

    def _refused(src: object, *_a: object, **_k: object) -> None:
        raise PermissionError(13, "Permission denied", str(ws / failed) if failed else str(src))

    monkeypatch.setattr(cal.shutil, "copytree", _refused)
    rc, out = _run(ws, monkeypatch, capsys, "--labels", str(_clear_labels(tmp_path)), "--required-ratio", "1.5", "--min-samples", "3")
    assert rc == 2 and set(out) == {"error"}
    assert out["error"] == f"a workspace path cannot be copied: {failed or '.'}"


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser lists any folder")
def test_a_workspace_root_that_cannot_be_listed_is_one_json_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    ws = _workspace(tmp_path)
    labels = _clear_labels(tmp_path)
    ws.chmod(0o311)
    try:
        rc, out = _run(ws, monkeypatch, capsys, "--labels", str(labels), "--required-ratio", "1.5", "--min-samples", "3")
    finally:
        ws.chmod(0o755)
    assert rc == 2 and set(out) == {"error"} and "cannot be copied" in out["error"]
