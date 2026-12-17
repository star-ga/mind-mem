"""Memory contract v1, U.2: this repository reproduces the goldens byte for byte.

``scripts/memory_contract_gate.py`` loads the shared parity corpus into a fresh
workspace and checks three legs: ``mm recall`` block content, the graph query
API's adjacency with provenance, and the local vector backend's Top-K. The
mutation controls below are the acceptance gate's: a tie-break inversion, a
changed edge provenance, a crash and a zero-match run must each keep the gate
from passing.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import memory_contract_gate as gate  # noqa: E402

import mind_mem.recall_vector as recall_vector  # noqa: E402


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def test_every_leg_reproduces_the_goldens() -> None:
    report = gate.run()
    assert {name: leg["status"] for name, leg in report["legs"].items()} == {"recall": "pass", "graph": "pass", "vector": "pass"}
    assert report["status"] == "pass"
    assert report["legs"]["recall"]["matched"] == 12
    assert report["legs"]["graph"]["edges"] == 8


def test_vector_ties_resolve_by_ascending_id_not_index_order() -> None:
    report = gate.run()
    assert report["legs"]["vector"]["differing"] == []


def test_inverting_the_tie_break_turns_the_gate_red(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recall_vector, "topk_key", lambda score, sid: (-score, "".join(chr(0x10FFFF - ord(c)) for c in sid)))
    report = gate.run()
    assert report["legs"]["vector"]["status"] == "fail"
    assert report["status"] == "fail"


def test_ordering_on_the_rounded_score_turns_the_gate_red(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recall_vector, "topk_key", lambda score, sid: (-round(score, 4), sid))
    report = gate.run()
    assert any(d.startswith("near-ties") for d in report["legs"]["vector"]["differing"])


def test_changing_one_edge_provenance_turns_the_gate_red(tmp_path: Path) -> None:
    corpus = json.loads(gate.CORPUS.read_text(encoding="utf-8"))
    edited = copy.deepcopy(corpus)
    edited["edges"][0]["provenance"] = "D-20261024-005"
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(edited), encoding="utf-8")
    report = gate.run(path, gate.GOLDENS)
    assert report["legs"]["graph"]["status"] == "fail"
    assert report["status"] == "fail"


def test_a_crashed_leg_is_unverified_never_a_pass(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def boom(*_args: object, **_kwargs: object) -> list[dict]:
        raise RuntimeError("planted crash")

    monkeypatch.setattr(recall_vector.VectorBackend, "search", boom)
    report = gate.run()
    assert report["legs"]["vector"]["status"] == "unverified"
    assert report["status"] == "unverified"
    assert gate.main([]) == 2
    capsys.readouterr()


def test_a_run_that_matched_zero_queries_is_unverified(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recall_vector.VectorBackend, "search", lambda *_a, **_k: [])
    report = gate.run()
    assert report["legs"]["vector"]["status"] == "unverified"
    assert report["status"] != "pass"


def test_a_corpus_edited_after_freezing_fails(tmp_path: Path) -> None:
    path = tmp_path / "corpus.json"
    path.write_bytes(gate.CORPUS.read_bytes() + b"\n")
    report = gate.run(path, gate.GOLDENS)
    assert report["legs"]["corpus"]["status"] == "fail"
    assert report["status"] == "fail"


def test_source_that_was_not_imported_is_unverified(tmp_path: Path) -> None:
    # A separate process: the check reorders the import path of the process it runs in.
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "memory_contract_gate.py"), "--source", str(tmp_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 2
    assert "unverified" in proc.stdout
