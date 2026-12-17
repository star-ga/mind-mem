"""The load gate split keeps every name importable from ``mind_mem.model_gate``.

``model_gate`` was one file of load gate plus promotion ledger. It now holds the
load gate and re-exports the store (``model_gate_store``), the promotion rule
(``model_promotion``) and the ledger (``model_promotion_ledger``).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from mind_mem import model_gate, model_gate_store, model_promotion, model_promotion_ledger

SRC = Path(__file__).resolve().parents[1] / "src" / "mind_mem"

# Every name ``model_gate`` defined before the split, with the module that owns it now.
OWNERS = {
    model_gate: (
        "GateDecision",
        "REASON_AUDITED_NOW",
        "REASON_AUDIT_FAILED",
        "REASON_AUDIT_FAILED_OVERRIDE",
        "REASON_DRIFT_OVERRIDE",
        "REASON_DRIFT_RE_AUDITED",
        "REASON_NEVER_AUDITED_OVERRIDE",
        "REASON_PATH_NOT_FOUND",
        "REASON_SHAPE_FINGERPRINT_MISMATCH",
        "REASON_TRUSTED_FRESH",
        "_compute_manifest_sha256",
        "_summarise_audit",
        "gate_check",
        "gate_list",
        "gate_remove",
    ),
    model_gate_store: (
        "DEFAULT_REGISTRY_FILENAME",
        "_atomic_write_json",
        "_load_registry",
        "_now_iso",
        "_registry_path",
        "_save_registry",
    ),
    model_promotion: (
        "EVENT_PROMOTED",
        "EVENT_PROMOTE_REFUSED",
        "EVENT_REVERTED",
        "EVENT_REVERT_REFUSED",
        "MIN_IMPROVEMENT_DEFAULT",
        "PromotionDecision",
        "REASON_INSUFFICIENT_IMPROVEMENT",
        "REASON_LOAD_GATE_REFUSED",
        "REASON_NO_CANDIDATE",
        "REASON_NO_ROLLBACK",
        "REASON_PROMOTED",
        "REASON_REVERTED",
        "evaluate_promotion",
        "promote_weights",
        "revert_weights",
    ),
    model_promotion_ledger: (
        "DEFAULT_PROMOTION_FILENAME",
        "PROMOTION_EVENT_CAP",
        "WeightRef",
        "_append_event",
        "_empty_ledger",
        "_promotion_ledger_path",
        "_save_promotion_ledger",
        "_slot",
        "active_weights",
        "candidate_weights",
        "load_promotion_ledger",
        "promotion_events",
        "promotion_stats",
        "register_candidate",
        "rollback_weights",
        "set_active_weights",
    ),
}
ALL_NAMES = sorted(name for names in OWNERS.values() for name in names)


def test_the_name_list_has_every_name_of_the_old_module() -> None:
    assert len(ALL_NAMES) == len(set(ALL_NAMES)) == 52


@pytest.mark.parametrize("owner,name", [(owner, name) for owner, names in OWNERS.items() for name in names])
def test_model_gate_serves_the_same_object_as_its_owner(owner, name: str) -> None:
    assert getattr(model_gate, name) is getattr(owner, name)


def test_all_names_the_re_export_list() -> None:
    assert sorted(model_gate.__all__) == ALL_NAMES


@pytest.mark.parametrize("module", ["model_gate", "model_gate_store", "model_promotion", "model_promotion_ledger"])
def test_each_part_is_at_most_400_lines(module: str) -> None:
    assert len((SRC / f"{module}.py").read_text(encoding="utf-8").splitlines()) <= 400


@pytest.mark.parametrize("first", ["model_promotion", "model_promotion_ledger", "model_gate_store", "online_trainer"])
def test_any_part_imports_first_without_a_cycle(first: str) -> None:
    code = f"import mind_mem.{first}; from mind_mem.model_gate import promote_weights, gate_check; print('ok')"
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "ok"


def test_promotion_runs_the_load_gate_of_model_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_GATE_REGISTRY", str(tmp_path / "model_gate.json"))
    ledger = tmp_path / "promotions.json"
    cand = tmp_path / "never_audited_is_a_file"
    cand.write_text("x", encoding="utf-8")
    ref = model_gate.WeightRef(model_id="m", version="2", path=str(cand), base_mrr=0.5)
    model_gate.register_candidate(ref, ledger_path=ledger)
    decision = model_gate.promote_weights("m", candidate_mrr=0.9, ledger_path=ledger)
    assert decision.ok is False
    assert decision.reason == model_gate.REASON_LOAD_GATE_REFUSED
    assert model_gate.REASON_PATH_NOT_FOUND in decision.detail
