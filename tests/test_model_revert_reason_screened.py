# Copyright 2026 STARGA, Inc.
"""The reason of a model revert passes the ``v4.redaction`` policy before any state change.

``online_trainer.WeightRegistry.revert`` goes to ``model_gate.revert_weights``,
which stores the reason as ``detail`` in the promotion ledger. That ledger is
``model_promotions.json`` beside the gate registry (``~/.mind-mem`` unless
``MIND_MEM_GATE_REGISTRY`` or ``MIND_MEM_PROMOTION_LEDGER`` moves it, or the
caller names one), not a workspace file, so the policy is the one of the
folder that holds the ledger: its ``mind-mem.json`` (by default the user-level
``~/.mind-mem/mind-mem.json``), else the ambient config. The ledger entry of
the screen goes to that folder's ``.mind-mem-audit/chain.jsonl``.

* ``off`` (the default): stored as written, and the chain does not run;
* ``flag``: stored as written, one ledger entry with the counts;
* ``redact``: ``[REDACTED:<detector>]`` in the ledger, no file holds a value;
* ``reject``, a malformed policy and a failing detector plugin: refused, the
  promotion ledger as it was, and the decision names detectors and a count only.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from _broken_config import BROKEN, break_config, mend_config
from _census_reason_fixtures import AWS, CANARIES, CLEAN, GITHUB, REASON, entries, holders, set_policy, snapshot
from _reason_screen_fixtures import plant_plugin

from mind_mem import model_gate
from mind_mem.compliance import redaction
from mind_mem.compliance.reason_screen import DETECTOR_FAILED
from mind_mem.online_trainer import WeightRef, WeightRegistry

TARGET = "model_revert.reason"


def _ledger_with_rollback(path: Path) -> None:
    old = WeightRef(model_id="emb", version="v1", path="/ckpt/v1", base_mrr=0.5)
    new = WeightRef(model_id="emb", version="v2", path="/ckpt/v2", base_mrr=0.6)
    slot = {"active": new.as_dict(), "candidate": None, "rollback": old.as_dict()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"models": {"emb": slot}, "events": []}), encoding="utf-8")


@pytest.fixture()
def ledger(tmp_path) -> Path:
    path = tmp_path / "models" / model_gate.DEFAULT_PROMOTION_FILENAME
    _ledger_with_rollback(path)
    return path


def _events(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["events"]


def _revert(path: Path, reason: str) -> bool:
    """The real entry point: ``WeightRegistry.revert``."""
    return WeightRegistry(ledger_path=str(path)).revert("emb", reason, now="2026-12-20T00:00:00Z")


def test_off_stores_the_reason_as_written_and_runs_no_chain(ledger, monkeypatch) -> None:
    def _never(*_args, **_kwargs):
        raise AssertionError("the off path built the redaction chain")

    monkeypatch.setattr(redaction, "redaction_chain_for_workspace", _never)
    assert _revert(ledger, REASON) is True
    (event,) = _events(ledger)
    assert event["detail"] == REASON
    assert not (ledger.parent / ".mind-mem-audit").exists(), "the off path wrote a ledger"


def test_flag_stores_the_reason_as_written_with_one_ledger_entry(ledger) -> None:
    set_policy(str(ledger.parent), "flag")
    assert _revert(ledger, REASON) is True
    assert _events(ledger)[0]["detail"] == REASON
    (entry,) = entries(str(ledger.parent), TARGET)
    assert set(entry["fields_changed"]) >= {"github_token", "aws_access_key_id", "secret_key_prefix", "private_key_block"}


def test_redact_stores_no_value_in_any_file(ledger) -> None:
    set_policy(str(ledger.parent), "redact")
    assert _revert(ledger, REASON) is True
    detail = _events(ledger)[0]["detail"]
    for name in ("github_token", "aws_access_key_id", "secret_key_prefix", "private_key_block"):
        assert f"[REDACTED:{name}]" in detail
    assert holders(str(ledger.parent)) == {}
    assert len(entries(str(ledger.parent), TARGET)) == 1


def test_redact_also_screens_the_refused_revert_event(tmp_path) -> None:
    """With no rollback slot the refusal event stores the reason too: the screen comes first."""
    path = tmp_path / "models" / model_gate.DEFAULT_PROMOTION_FILENAME
    set_policy(str(path.parent), "redact")
    assert _revert(path, REASON) is False
    (event,) = _events(path)
    assert event["reason"] == model_gate.REASON_NO_ROLLBACK
    assert "[REDACTED:github_token]" in event["detail"]
    assert holders(str(path.parent)) == {}


def test_the_folder_detector_subset_decides(ledger) -> None:
    set_policy(str(ledger.parent), "redact", detectors=["github_token"])
    assert _revert(ledger, REASON) is True
    detail = _events(ledger)[0]["detail"]
    assert GITHUB not in detail and AWS in detail


def test_reject_refuses_and_leaves_the_promotion_ledger_as_it_was(ledger) -> None:
    set_policy(str(ledger.parent), "reject")
    before = ledger.read_bytes()
    decision = model_gate.revert_weights("emb", reason=REASON, ledger_path=ledger)
    assert decision.ok is False and decision.reason == "redaction_refused"
    for canary in CANARIES:
        assert canary not in json.dumps(decision.as_dict())
    assert _revert(ledger, REASON) is False
    assert ledger.read_bytes() == before, "a refused revert changed the promotion ledger"
    assert holders(str(ledger.parent)) == {}
    assert len(entries(str(ledger.parent), TARGET)) == 2
    assert _revert(ledger, CLEAN) is True
    assert _events(ledger)[0]["detail"] == CLEAN


@pytest.mark.parametrize("how", BROKEN)
def test_a_config_that_cannot_be_used_refuses_and_changes_nothing(ledger, how) -> None:
    set_policy(str(ledger.parent), "reject")
    before = ledger.read_bytes()
    path = break_config(ledger.parent, how)
    try:
        decision = model_gate.revert_weights("emb", reason=REASON, ledger_path=ledger)
    finally:
        mend_config(path)
    assert decision.ok is False and decision.reason == "compliance_config_invalid", decision
    assert ledger.read_bytes() == before
    assert entries(str(ledger.parent), TARGET) == []


def test_a_malformed_policy_refuses_and_changes_nothing(ledger) -> None:
    set_policy(str(ledger.parent), "sideways")
    before = ledger.read_bytes()
    decision = model_gate.revert_weights("emb", reason=REASON, ledger_path=ledger)
    assert decision.ok is False and decision.reason == "compliance_config_invalid"
    assert ledger.read_bytes() == before
    assert entries(str(ledger.parent), TARGET) == []


def test_a_failing_detector_plugin_refuses_and_changes_nothing(ledger, tmp_path, monkeypatch) -> None:
    """A configured detector that raises refuses with the stable key: the promotion ledger and the audit ledger as they were."""
    folder = str(ledger.parent)
    set_policy(folder, "redact", plugins=[plant_plugin(tmp_path, monkeypatch)])
    before = snapshot(folder)
    reason = f"reverting: detector-crash {GITHUB}"
    decision = model_gate.revert_weights("emb", reason=reason, ledger_path=ledger)
    assert decision.ok is False and decision.reason == DETECTOR_FAILED
    reply = json.dumps(decision.as_dict())
    assert "provider detail" not in reply and "detector-crash" not in reply and GITHUB not in reply
    assert _revert(ledger, reason) is False
    assert snapshot(folder) == before, "a refused revert changed the promotion ledger or the audit ledger"
    assert entries(folder, TARGET) == []
    assert _revert(ledger, CLEAN) is True  # control: the same plugin admits a clean reason
    assert _events(ledger)[0]["detail"] == CLEAN


def test_the_default_ledger_takes_the_policy_of_its_own_folder(monkeypatch) -> None:
    """No ledger named: the ledger beside the gate registry, and the policy file in that folder."""
    path = Path(os.environ["MIND_MEM_PROMOTION_LEDGER"])
    _ledger_with_rollback(path)
    set_policy(str(path.parent), "reject")
    before = path.read_bytes()
    assert WeightRegistry().revert("emb", REASON) is False
    assert path.read_bytes() == before
    assert len(entries(str(path.parent), TARGET)) == 1
