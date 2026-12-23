# Copyright 2026 STARGA, Inc.
"""The reason of ``mm chain recover --reason`` passes the workspace's ``v4.redaction`` policy before any state change.

The recovery records the operator's reason in the anchor's metadata, the one
record of the new segment. The policy switch is the contract:

* ``off`` (the default): stored as written, and the chain does not run;
* ``flag``: stored as written, one ledger entry with the counts;
* ``redact``: ``[REDACTED:<detector>]`` in the anchor, no file holds a value;
* ``reject``, a malformed policy and a failing detector plugin: refused before
  the archive is made, every file as it was, and the output names detectors
  and a count only.

The screen runs after the in-lock read-only checks, so a recovery refused for
another cause leaves the ledger as it was.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from _broken_config import BROKEN, break_config, mend_config
from _census_reason_fixtures import AWS, CANARIES, CLEAN, GITHUB, REASON, entries, holders, set_policy, snapshot
from _reason_screen_fixtures import plant_plugin
from test_mm_cli_chain_recover import _restart_at_genesis, _seed

from mind_mem import file_share
from mind_mem.compliance import redaction
from mind_mem.compliance.reason_screen import DETECTOR_FAILED, REFUSAL_KEYS, store_policy_folder
from mind_mem.evidence_objects import EvidenceChain
from mind_mem.evidence_recovery import recover_chain
from mind_mem.mm_cli import main

TARGET = "chain_recover.reason"


@pytest.fixture()
def ws(tmp_path) -> str:
    """A workspace whose ``memory/evidence_chain.jsonl`` holds a forked chain."""
    store = str(tmp_path / "ws" / "memory" / "evidence_chain.jsonl")
    _seed(store, 3)
    _restart_at_genesis(store)
    return str(tmp_path / "ws")


def _store(ws_path: str) -> str:
    return os.path.join(ws_path, "memory", "evidence_chain.jsonl")


def _recover(ws_path: str, reason: str, capsys) -> tuple[int, str]:
    """The real entry point: ``mm chain recover <ws> --confirm --reason <reason>``; ``(rc, stdout + stderr)``."""
    rc = main(["chain", "recover", ws_path, "--confirm", "--reason", reason])
    captured = capsys.readouterr()
    return rc, captured.out + captured.err


def _anchor_reason(ws_path: str) -> str:
    with open(_store(ws_path), encoding="utf-8") as handle:
        (line,) = [row for row in handle if row.strip()]
    return json.loads(line)["metadata"]["reason"]


def _no_value_in(output: str) -> None:
    for canary in CANARIES:
        assert canary not in output


def test_off_stores_the_reason_as_written_and_runs_no_chain(ws, capsys, monkeypatch) -> None:
    def _never(*_args, **_kwargs):
        raise AssertionError("the off path built the redaction chain")

    monkeypatch.setattr(redaction, "redaction_chain_for_workspace", _never)
    rc, _out = _recover(ws, REASON, capsys)
    assert rc == 0
    assert _anchor_reason(ws) == REASON
    assert entries(ws, TARGET) == []
    assert not os.path.exists(os.path.join(ws, ".mind-mem-audit")), "the off path wrote a ledger"


def test_flag_stores_the_reason_as_written_with_one_ledger_entry(ws, capsys) -> None:
    set_policy(ws, "flag")
    rc, _out = _recover(ws, REASON, capsys)
    assert rc == 0
    assert _anchor_reason(ws) == REASON
    (entry,) = entries(ws, TARGET)
    assert set(entry["fields_changed"]) >= {"github_token", "aws_access_key_id", "secret_key_prefix", "private_key_block"}


def test_redact_stores_no_value_in_any_file(ws, capsys) -> None:
    set_policy(ws, "redact")
    rc, out = _recover(ws, REASON, capsys)
    assert rc == 0, out
    stored = _anchor_reason(ws)
    for name in ("github_token", "aws_access_key_id", "secret_key_prefix", "private_key_block"):
        assert f"[REDACTED:{name}]" in stored
    assert holders(ws) == {}, "a workspace file holds a value the policy redacts"
    assert len(entries(ws, TARGET)) == 1
    _no_value_in(out)


def test_the_workspace_detector_subset_decides(ws, capsys) -> None:
    set_policy(ws, "redact", detectors=["github_token"])
    rc, _out = _recover(ws, REASON, capsys)
    assert rc == 0
    stored = _anchor_reason(ws)
    assert GITHUB not in stored and "[REDACTED:github_token]" in stored
    assert AWS in stored, "a detector outside the workspace subset ran"


def test_reject_refuses_before_the_archive_and_changes_nothing(ws, capsys) -> None:
    set_policy(ws, "reject")
    before = snapshot(ws)
    rc, out = _recover(ws, REASON, capsys)
    assert rc == 3, out
    assert "redaction_refused" in out
    _no_value_in(out)
    after = snapshot(ws)
    assert {k: v for k, v in after.items() if not k.startswith(".mind-mem-audit")} == before, "a refused recovery changed a file"
    assert holders(ws) == {}
    assert len(entries(ws, TARGET)) == 1
    rc, out = _recover(ws, CLEAN, capsys)
    assert rc == 0, out
    assert _anchor_reason(ws) == CLEAN


@pytest.mark.parametrize("how", BROKEN)
def test_a_config_that_cannot_be_used_refuses_and_changes_nothing(ws, capsys, how) -> None:
    set_policy(ws, "reject")
    before = snapshot(ws)
    path = break_config(store_policy_folder(_store(ws)), how)
    try:
        rc, out = _recover(ws, REASON, capsys)
    finally:
        mend_config(path)
    assert rc == 3 and "compliance_config_invalid" in out, out
    _no_value_in(out)
    assert snapshot(ws) == before  # the policy file is left out of the census
    assert entries(ws, TARGET) == []


def test_a_malformed_policy_refuses_and_changes_nothing(ws, capsys) -> None:
    set_policy(ws, "sideways")
    before = snapshot(ws)
    rc, out = _recover(ws, REASON, capsys)
    assert rc == 3, out
    assert "compliance_config_invalid" in out
    _no_value_in(out)
    assert snapshot(ws) == before
    assert entries(ws, TARGET) == []


def test_a_failing_detector_plugin_refuses_and_changes_nothing(ws, tmp_path, capsys, monkeypatch) -> None:
    """A configured detector that raises refuses with the stable key: every file and the ledger as they were."""
    set_policy(ws, "redact", plugins=[plant_plugin(tmp_path, monkeypatch)])
    before = snapshot(ws)
    rc, out = _recover(ws, f"sealing: detector-crash {GITHUB}", capsys)
    assert rc == 3, out
    assert DETECTOR_FAILED in out
    assert "provider detail" not in out and "detector-crash" not in out
    _no_value_in(out)
    assert snapshot(ws) == before, "a refused recovery changed a file or the ledger"
    assert entries(ws, TARGET) == []
    rc, out = _recover(ws, CLEAN, capsys)  # control: the same plugin admits a clean reason
    assert rc == 0, out
    assert _anchor_reason(ws) == CLEAN


def test_a_recovery_refused_by_its_read_only_checks_leaves_the_ledger_as_it_was(ws, capsys) -> None:
    set_policy(ws, "redact")
    rc = main(["chain", "recover", ws, "--confirm", "--reason", REASON, "--expect-sha256", "0" * 64])
    capsys.readouterr()
    assert rc == 3
    assert entries(ws, TARGET) == [], "the screen ran before the read-only refusal"


def test_a_rehearsal_on_a_copy_takes_the_policy_of_the_named_workspace(ws, tmp_path, capsys) -> None:
    """``--store`` outside the workspace: the positional workspace still names the policy."""
    copy = tmp_path / "rehearsal" / "chain.jsonl"
    copy.parent.mkdir()
    copy.write_bytes(Path(_store(ws)).read_bytes())
    set_policy(ws, "reject")
    rc = main(["chain", "recover", ws, "--store", str(copy), "--confirm", "--reason", REASON])
    out = capsys.readouterr()
    assert rc == 3 and "redaction_refused" in out.err
    assert holders(str(copy.parent)) == {} and len(entries(ws, TARGET)) == 1


def test_a_store_named_with_no_workspace_takes_its_own_policy_not_that_of_the_current_folder(ws, tmp_path, capsys, monkeypatch) -> None:
    """``mm chain recover --store <ws>/memory/...`` from another folder: the policy of <ws> decides, the folder gets no entry."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    set_policy(ws, "redact")
    assert main(["chain", "recover", "--store", _store(ws), "--confirm", "--reason", REASON]) == 0
    captured = capsys.readouterr()
    _no_value_in(captured.out + captured.err + _anchor_reason(ws))
    assert len(entries(ws, TARGET)) == 1
    assert list(elsewhere.iterdir()) == []


def test_no_workspace_and_no_store_is_the_current_folder(ws, capsys, monkeypatch) -> None:
    monkeypatch.chdir(ws)
    set_policy(ws, "redact")
    assert main(["chain", "recover", "--confirm", "--reason", REASON]) == 0
    _no_value_in(_anchor_reason(ws))
    assert len(entries(ws, TARGET)) == 1


def test_the_python_door_takes_the_policy_of_the_store_workspace(ws) -> None:
    """``EvidenceChain.recover_by_reanchor`` names no workspace: the folder that holds ``memory/`` is the policy root."""
    from mind_mem.evidence_recovery import ChainRecoveryRefused

    set_policy(ws, "reject")
    before = snapshot(ws)
    with pytest.raises(ChainRecoveryRefused, match="redaction_refused") as refused:
        EvidenceChain(store_path=_store(ws)).recover_by_reanchor(actor="operator", reason=REASON, confirm=True)
    _no_value_in(str(refused.value))
    assert {k: v for k, v in snapshot(ws).items() if not k.startswith(".mind-mem-audit")} == before
    assert len(entries(ws, TARGET)) == 1


@pytest.mark.parametrize("policy_in", ["exports", "area"])
def test_a_store_outside_a_memory_folder_takes_the_policy_beside_or_above_it(policy_in, tmp_path) -> None:
    """The folder above such a store is no workspace unless it holds a policy file: else no policy or audit entry of it."""
    area = tmp_path / "area"
    store = str(area / "exports" / "evidence_chain.jsonl")
    _seed(store, 3)
    _restart_at_genesis(store)
    root = str(area if policy_in == "area" else area / "exports")
    set_policy(root, "redact")
    recover_chain(store, actor="operator", reason=REASON, confirm=True)
    _no_value_in(Path(store).read_text(encoding="utf-8"))
    assert len(entries(root, TARGET)) == 1
    other = area if policy_in == "exports" else area / "exports"
    assert not (other / ".mind-mem-audit").exists(), "an audit entry in a folder that holds no policy"


def test_a_store_under_memory_audits_in_its_workspace_with_no_policy_file_there(ws, tmp_path, monkeypatch) -> None:
    """``memory/`` names the workspace even with no ``mind-mem.json`` above it: the ambient policy decides, the entry goes to it."""
    ambient = tmp_path / "ambient" / "mind-mem.json"
    set_policy(str(ambient.parent), "redact")
    monkeypatch.setenv("MIND_MEM_CONFIG", str(ambient))
    assert not os.path.exists(os.path.join(ws, "mind-mem.json")), "the case needs a workspace with no config"
    recover_chain(_store(ws), actor="operator", reason=REASON, confirm=True)
    _no_value_in(_anchor_reason(ws))
    assert len(entries(ws, TARGET)) == 1
    assert not os.path.exists(os.path.join(ws, "memory", ".mind-mem-audit")), "the audit entry went into memory/"


def test_a_store_named_through_a_link_takes_the_policy_of_its_resolved_folder(tmp_path) -> None:
    """The records are in the resolved folder, so its policy and its ledger count, not those beside the link."""
    real, link = tmp_path / "real" / "exports", tmp_path / "linked"
    _seed(str(real / "evidence_chain.jsonl"), 3)
    _restart_at_genesis(str(real / "evidence_chain.jsonl"))
    set_policy(str(real), "redact")
    set_policy(str(link), "off")
    try:
        (link / "exports").symlink_to(real, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this account may not make a symlink")
    store = str(link / "exports" / "evidence_chain.jsonl")
    assert store_policy_folder(store) == os.path.realpath(real)
    recover_chain(store, actor="operator", reason=REASON, confirm=True)
    _no_value_in((real / "evidence_chain.jsonl").read_text(encoding="utf-8"))
    assert len(entries(str(real), TARGET)) == 1
    assert not (link / ".mind-mem-audit").exists()


def test_a_relative_store_path_takes_the_policy_of_its_workspace(ws, monkeypatch) -> None:
    set_policy(ws, "redact")
    monkeypatch.chdir(os.path.join(ws, "memory"))
    recover_chain("evidence_chain.jsonl", actor="operator", reason=REASON, confirm=True)
    _no_value_in(_anchor_reason(ws))
    assert len(entries(ws, TARGET)) == 1


def test_the_new_segment_waits_for_a_reader_of_the_store(ws, monkeypatch) -> None:
    """Windows refuses the replace while a reader has the store open; the recovery waits and lands."""
    real, refused = os.replace, []

    def replace(src, dst):
        if os.path.realpath(dst) == os.path.realpath(_store(ws)) and len(refused) < 3:
            refused.append(dst)
            raise PermissionError(13, "Access is denied")
        return real(src, dst)

    monkeypatch.setattr(file_share, "MAY_BE_REFUSED", True)
    monkeypatch.setattr(os, "replace", replace)
    recover_chain(_store(ws), actor="operator", reason=CLEAN, confirm=True)
    assert len(refused) == 3 and _anchor_reason(ws) == CLEAN


def test_the_python_door_names_the_policy_refusal_in_its_raises_section() -> None:
    raises = (EvidenceChain.recover_by_reanchor.__doc__ or "").split("Raises:")[-1]
    assert "v4.redaction" in raises
    for key in REFUSAL_KEYS:
        assert key in raises, f"the Raises section of recover_by_reanchor does not name {key}"
