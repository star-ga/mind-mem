"""M3: a numeric namespace floor is proposed only from a measured score gap.

The calibration runs on a disposable copy of the workspace, so the workspace,
its served ledger and its access metadata are untouched, and recall renders
the same bytes before and after. Nothing is written to the configuration: the
report proposes a declaration and the operator decides.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from mind_mem import namespace_floor_calibration as cal
from mind_mem._recall_core import recall
from mind_mem.init_workspace import init
from mind_mem.namespace_retrieval import declaration_for

_TOPICS = ("lighthouse", "orchard", "glacier", "harbor", "meadow", "quarry")


def _workspace(tmp_path: Path, *, noise: int = 30) -> Path:
    ws = tmp_path / "ws"
    init(str(ws))
    blocks = []
    for i, topic in enumerate(_TOPICS):
        blocks.append(f"[SIG-{i}]\nType: Decision\nStatement: {topic} {topic} {topic} keeper schedule {topic}\nStatus: active\n")
    for i in range(noise):
        blocks.append(f"[NOISE-{i}]\nType: Decision\nStatement: routine filler note {i} about weekly paperwork\nStatus: active\n")
    (ws / "decisions" / "DECISIONS.md").write_text("\n---\n\n".join(blocks), encoding="utf-8")
    return ws


def _labels(tmp_path: Path, queries: list[dict]) -> Path:
    path = tmp_path / "labels.json"
    path.write_text(json.dumps({"queries": queries}), encoding="utf-8")
    return path


def _clear_labels(tmp_path: Path) -> Path:
    return _labels(tmp_path, [{"query": f"{t} keeper weekly", "relevant": [f"SIG-{i}"]} for i, t in enumerate(_TOPICS)])


def _tree(ws: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in ws.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(ws)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _render(ws: Path, tmp_path: Path, name: str) -> str:
    """Render on a fresh copy, so recall's own access writes cannot move the next render."""
    copy = tmp_path / name
    shutil.copytree(ws, copy)
    hits = recall(str(copy), "lighthouse keeper weekly", limit=10, rerank=False, scoring_instant=cal.date(2026, 12, 17))
    return hashlib.sha256(json.dumps([(h["_id"], h["score"]) for h in hits], sort_keys=True).encode()).hexdigest()


def test_a_measured_gap_proposes_a_floor_inside_the_gap(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    report = cal.calibrate(ws, _clear_labels(tmp_path), min_samples=3, required_ratio=1.5)
    entry = report["namespaces"]["workspace"]
    assert entry["verdict"] == "floor", entry
    floor = entry["proposed"]["floor"]
    assert entry["noise_max"] < floor < entry["correct_min"]
    evidence = entry["proposed"]["evidence"]
    assert evidence["method"] == cal.SCHEMA and evidence["labels_sha256"] == report["labels_sha256"]
    assert evidence["gap_ratio"] >= 1.5


def test_the_proposal_is_a_declaration_the_floor_gate_accepts(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    report = cal.calibrate(ws, _clear_labels(tmp_path), min_samples=3, required_ratio=1.5)
    config = report["declaration"]
    resolved = declaration_for(config, "workspace")
    assert resolved["floor"] == report["namespaces"]["workspace"]["proposed"]["floor"]
    assert resolved["evidence"]


def test_a_gap_below_the_required_ratio_proposes_nothing(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    report = cal.calibrate(ws, _clear_labels(tmp_path), min_samples=3, required_ratio=1e9)
    entry = report["namespaces"]["workspace"]
    assert entry["verdict"] == "gap_too_small" and entry["proposed"] is None
    assert report["declaration"]["recall"]["namespace_properties"] == {}


def test_overlapping_scores_propose_nothing(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    labels = _labels(tmp_path, [{"query": "routine filler weekly paperwork", "relevant": ["NOISE-3"]}] * 4)
    report = cal.calibrate(ws, labels, min_samples=1, required_ratio=1.0)
    entry = report["namespaces"]["workspace"]
    assert entry["verdict"] == "overlap" and entry["proposed"] is None


def test_too_few_correct_hits_propose_nothing(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    report = cal.calibrate(ws, _clear_labels(tmp_path), min_samples=50, required_ratio=1.5)
    assert report["namespaces"]["workspace"]["verdict"] == "too_few"


def test_no_noise_means_no_floor(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, noise=0)
    labels = _labels(tmp_path, [{"query": t, "relevant": [f"SIG-{i}"]} for i, t in enumerate(_TOPICS)])
    report = cal.calibrate(ws, labels, min_samples=1, required_ratio=1.5)
    entry = report["namespaces"]["workspace"]
    assert entry["noise"] == 0 and entry["verdict"] == "no_noise" and entry["proposed"] is None


def test_calibration_leaves_the_workspace_and_its_render_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import intent_router

    ws = _workspace(tmp_path)
    # Bind the process-wide intent router to this workspace, as an earlier recall here would.
    monkeypatch.setattr(intent_router, "_router", intent_router.IntentRouter(workspace=str(ws)))
    cfg = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    cfg["served_ledger"] = {"enabled": True}
    (ws / "mind-mem.json").write_text(json.dumps(cfg), encoding="utf-8")
    render_before = _render(ws, tmp_path, "before")
    tree_before = _tree(ws)
    cal.calibrate(ws, _clear_labels(tmp_path), min_samples=3, required_ratio=1.5)
    assert _tree(ws) == tree_before
    assert _render(ws, tmp_path, "after") == render_before


def test_existing_floors_do_not_hide_the_noise_being_measured(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    open_report = cal.calibrate(ws, _clear_labels(tmp_path), min_samples=3, required_ratio=1.5)
    cfg = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    cfg["recall"]["namespace_properties"] = {"workspace": {"floor": 999999.0, "evidence": "planted"}}
    (ws / "mind-mem.json").write_text(json.dumps(cfg), encoding="utf-8")
    floored_report = cal.calibrate(ws, _clear_labels(tmp_path), min_samples=3, required_ratio=1.5)
    for key in ("correct", "noise", "correct_min", "noise_max"):
        assert floored_report["namespaces"]["workspace"][key] == open_report["namespaces"]["workspace"][key]


def test_the_report_is_deterministic_and_holds_no_query_text(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    labels = _clear_labels(tmp_path)
    first = cal.calibrate(ws, labels, min_samples=3, required_ratio=1.5)
    assert cal.calibrate(ws, labels, min_samples=3, required_ratio=1.5) == first
    assert "lighthouse" not in json.dumps(first)


@pytest.mark.parametrize(
    "body",
    [
        "not json",
        json.dumps({"queries": []}),
        json.dumps({"queries": [{"query": "", "relevant": ["A"]}]}),
        json.dumps({"queries": [{"query": "a", "relevant": []}]}),
        json.dumps({"queries": [{"query": "a", "relevant": ["A"], "extra": 1}]}),
        '{"queries": [], "queries": []}',
    ],
    ids=["not-json", "empty", "empty-query", "no-relevant", "extra-key", "duplicate-key"],
)
def test_malformed_labels_are_refused(tmp_path: Path, body: str) -> None:
    ws = _workspace(tmp_path)
    path = tmp_path / "bad.json"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(cal.LabelError):
        cal.calibrate(ws, path)


def test_cli_prints_the_report_and_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from mind_mem import mm_cli

    ws = _workspace(tmp_path)
    labels = _clear_labels(tmp_path)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    before = _tree(ws)
    code = mm_cli.main(["namespace-floors", "calibrate", "--labels", str(labels), "--min-samples", "3", "--required-ratio", "1.5"])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["namespaces"]["workspace"]["verdict"] == "floor"
    assert _tree(ws) == before


def test_cli_refuses_bad_labels_with_exit_two(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from mind_mem import mm_cli

    ws = _workspace(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text("[]", encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    assert mm_cli.main(["namespace-floors", "calibrate", "--labels", str(bad)]) == 2


def test_calibration_records_nothing_to_the_served_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A measurement, not a serve: no candidate set it ranks is attested or recorded."""
    import mind_mem.recall as entry

    recorded: list[str] = []
    monkeypatch.setattr(entry, "attest_and_record", lambda *a, **k: recorded.append("row"))
    ws = _workspace(tmp_path)
    report = cal.calibrate(ws, _clear_labels(tmp_path), min_samples=3, required_ratio=1.5)
    assert report["namespaces"]["workspace"]["verdict"] == "floor" and recorded == []
