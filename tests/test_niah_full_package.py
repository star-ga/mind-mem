"""The 250/250 NIAH figure is backed by the committed full-matrix package."""

from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "benchmarks" / "repro" / "niah"
sys.path.insert(0, str(ROOT))

from benchmarks.repro_verify import verify_package  # noqa: E402

DENIALS = (
    "no committed artifact",
    "has ever been committed",
    "no full-matrix repro package is committed",
    "test-suite result, not an artifact-backed",
    "test-suite result rather than",
)


def _json(name: str) -> dict:
    return json.loads((PKG / name).read_text(encoding="utf-8"))


def _rows() -> list[dict]:
    return [json.loads(line) for line in (PKG / "raw.ndjson").read_text(encoding="utf-8").splitlines() if line.strip()]


def test_package_covers_every_cell_exactly_once() -> None:
    dataset = _json("dataset.json")
    expected = set(itertools.product(dataset["haystack_sizes"], dataset["depth_percentages"], range(dataset["needle_count"])))
    assert len(expected) == 250
    cells = [(r["haystack_size"], r["depth_pct"], r["needle_idx"]) for r in _rows()]
    assert len(cells) == len(set(cells)) == 250
    assert set(cells) == expected


def test_package_is_a_clean_full_run() -> None:
    manifest = _json("manifest.json")
    assert manifest["headline_claim"] is True
    assert manifest["headline"]["as_text"] == "250/250"
    assert manifest["run"]["units_total"] == 250
    assert manifest["run"]["units_killed_or_crashed"] == 0
    assert manifest["pinned"]["exclusions"]["excluded"] == 0
    assert manifest["pinned"]["repo_tracked_files_dirty_at_run"] is False
    assert re.fullmatch(r"[0-9a-f]{40}", manifest["pinned"]["repo_commit"])


def test_package_verifies_from_its_raw_rows() -> None:
    report = verify_package(str(PKG))
    assert report.passed, report.render()
    assert _json("metrics.json")["headline"] == _json("manifest.json")["headline"]


def test_published_fingerprint_is_the_package_fingerprint() -> None:
    fingerprint = _json("metrics.json")["determinism"]["decision_fingerprint"]
    row1 = next(line for line in (ROOT / "EVIDENCE.md").read_text(encoding="utf-8").splitlines() if line.startswith("| 1 |"))
    assert fingerprint in row1


def test_docs_do_not_deny_the_committed_package() -> None:
    assert (PKG / "manifest.json").is_file()
    for rel in ("benchmarks/STATUS.md", "benchmarks/NIAH.md"):
        text = " ".join((ROOT / rel).read_text(encoding="utf-8").split()).lower()
        for phrase in DENIALS:
            assert phrase not in text, f"{rel} still says: {phrase!r}"
        assert "benchmarks/repro/niah/" in text
