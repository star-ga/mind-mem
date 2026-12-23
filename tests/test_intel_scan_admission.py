# Copyright 2026 STARGA, Inc.
"""The intel scan selects its sources through the shared admission filter.

Four source tasks with a canary, one for each withheld class: tombstoned, an
unadmitted status, an unrecognised status and a revoked credential. Each one
aligns with an active decision, so an admitted copy of it is named by the impact
graph.

* Positive control 1: USER recall serves none of the four, and serves them all
  once their status is admitted.
* Positive control 2: the same four tasks with an admitted status are named by
  the scan's impact output.
* After a scan: no finding, snapshot, briefing or impact row names the four ids
  or holds a canary.
* Id control: the finding counter still reads a tombstoned finding, so a new
  finding never takes its id.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pytest

from mind_mem.admissibility import UNADMITTED
from mind_mem.init_workspace import init

DECISION = "D-20261201-001"
CLASSES = {
    "tombstoned": ("zqN4TOMBcanary", "tombstoned", ""),
    "unadmitted": ("zqN4UNADMcanary", sorted(UNADMITTED)[0], ""),
    "unrecognised": ("zqN4UNKNcanary", "zz-not-a-status", ""),
    "revoked credential": ("zqN4REVOKEDcanary", "revoked", "\nContentCategory: credential\nContentValidFrom: 2026-12-01"),
}
TASKS = {f"T-20261201-{n:03d}": spec for n, spec in enumerate(CLASSES.values(), start=1)}
CANARIES = tuple(spec[0] for spec in CLASSES.values())
LIFECYCLE = {"validity_gate": {"enabled": True, "content_categories": {"enabled": True, "ttl_days": {"infra": 2, "status": 1}}}}


def _workspace(root: Path, *, admitted: bool) -> str:
    ws = str(root / ("admitted" if admitted else "withheld"))
    init(ws)
    config_path = os.path.join(ws, "mind-mem.json")
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)
    config["recall"].update(LIFECYCLE)
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle)
    decision = f"[{DECISION}]\nType: Decision\nDate: 2026-12-01\nStatement: adopt the frost telemetry rollout\nStatus: active\n\n"
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(decision)
    tasks = "".join(
        f"[{tid}]\nType: Task\nDate: 2026-12-01\nTitle: {canary} frost telemetry rollout task\n"
        f"Status: {'todo' if admitted else status}\nAlignsWith: {DECISION}{extra}\n\n"
        for tid, (canary, status, extra) in TASKS.items()
    )
    with open(os.path.join(ws, "tasks", "TASKS.md"), "a", encoding="utf-8") as handle:
        handle.write(tasks)
    return ws


def _digests(ws: str) -> dict[str, str]:
    out = {}
    for dirpath, _dirs, files in os.walk(ws):
        for name in files:
            path = os.path.join(dirpath, name)
            with open(path, "rb") as handle:
                out[os.path.relpath(path, ws)] = hashlib.sha256(handle.read()).hexdigest()
    return out


def _scan(ws: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run a full scan; return the text of every file it wrote or changed."""
    from mind_mem import intel_scan

    before = _digests(ws)
    monkeypatch.setattr(sys, "argv", ["intel_scan", ws])
    with pytest.raises(SystemExit) as done:  # the scan exits with its report status
        intel_scan.main()
    assert done.value.code in (0, None, 1), done.value.code
    changed = [rel for rel, digest in _digests(ws).items() if before.get(rel) != digest]
    assert changed, "the scan wrote nothing"
    texts = []
    for rel in changed:
        with open(os.path.join(ws, rel), "rb") as handle:
            texts.append(handle.read().decode("utf-8", errors="replace"))
    return "\n".join(texts)


def _named(text: str) -> set[str]:
    return {token for token in (*TASKS, *CANARIES) if token in text}


def _recalled(ws: str) -> set[str]:
    from mind_mem._recall_core import recall

    return _named(repr(recall(ws, "frost telemetry rollout task", limit=50)))


def test_positive_controls_the_four_are_withheld_and_an_admitted_copy_is_scanned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    withheld, admitted = _workspace(tmp_path, admitted=False), _workspace(tmp_path, admitted=True)
    assert _recalled(withheld) == set(), "a withheld class is served by USER recall"
    assert set(TASKS) <= _recalled(admitted), "positive control: an admitted copy is served"
    assert set(TASKS) <= _named(_scan(admitted, monkeypatch)), "positive control: the scan names an admitted source"


def test_a_scan_derives_nothing_from_a_withheld_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.intel_scan import load_all

    ws = _workspace(tmp_path, admitted=False)
    assert [task["_id"] for task in load_all(ws)["tasks"]] == []
    assert _named(_scan(ws, monkeypatch)) == set(), "a scan output names a withheld source"


def test_a_tombstoned_finding_keeps_its_id(tmp_path: Path) -> None:
    from mind_mem.block_parser import parse_file
    from mind_mem.intel_scan import IntelReport, _recorded_findings, write_contradictions

    ws = str(tmp_path / "ws")
    init(ws)
    today = datetime.now().strftime("%Y%m%d")
    old = f"[C-{today}-001]\nDate: 2026-12-01\nStatement: an erased finding\nStatus: tombstoned\n\n"
    path = os.path.join(ws, "intelligence", "CONTRADICTIONS.md")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(old)
    assert _recorded_findings(ws, "C", path)[2] == 1, "the finding counter no longer reads the tombstoned finding"
    sig = {"id": "CS-N4-1", "domain": "infra", "modality": "must"}
    finding = {"sig1": {"decision": DECISION, "sig": sig}, "sig2": {"decision": "D-20261201-002", "sig": {**sig, "id": "CS-N4-2"}}}
    write_contradictions([{**finding, "severity": "low", "reason": "id control"}], ws, IntelReport())
    assert {block["_id"] for block in parse_file(path)} >= {f"C-{today}-001", f"C-{today}-002"}


def test_the_finding_counter_reads_a_tombstoned_row_from_the_store_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On a row store the canonical file is empty, so the store read is the only counter."""
    from mind_mem import storage
    from mind_mem.intel_scan import _recorded_findings

    ws = str(tmp_path / "ws")
    init(ws)
    today = datetime.now().strftime("%Y%m%d")
    path = os.path.join(ws, "intelligence", "CONTRADICTIONS.md")
    with open(path, "w", encoding="utf-8"):
        pass
    row = {"_id": f"C-{today}-001", "Date": "2026-12-01", "Statement": "an erased finding", "Status": "tombstoned"}

    class _RowStore:
        def get_all(self, active_only: bool = True) -> list[dict[str, str]]:
            return [] if active_only else [row]

    monkeypatch.setattr(storage, "get_block_store", lambda _ws: _RowStore())
    assert _recorded_findings(ws, "C", path)[2] == 1, "a tombstoned finding row lost its id to the counter"
