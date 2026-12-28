# Copyright 2026 STARGA, Inc.
"""Several processes that record checks or weights at one time lose no entry."""

from __future__ import annotations

import json
import multiprocessing
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from _ledger_workers import WRITES, decision_worker, gate_worker, register_worker

from mind_mem import ledger_file, model_gate
from mind_mem.mind_filelock import FileLock
from mind_mem.model_gate import WeightRef

WORKERS = 6


def _together(worker: Callable[[Any], None], record: Path, folder: Path) -> dict[str, Any]:
    jobs = [(str(record), n, str(folder), WORKERS) for n in range(WORKERS)]
    with multiprocessing.get_context("spawn").Pool(WORKERS) as pool:
        pool.map(worker, jobs, chunksize=1)
    return dict(json.loads(record.read_text(encoding="utf-8")))


def _model(root: Path) -> str:
    root.mkdir()
    (root / "config.json").write_text('{"model_type":"qwen3","base_model":"Qwen/Qwen3-8B"}', encoding="utf-8")
    head = b'{"weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}'
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + b"\0" * 8)
    return str(root)


def test_every_candidate_of_every_process_is_kept(tmp_path: Path) -> None:
    held = _together(register_worker, tmp_path / "new" / "promotions.json", tmp_path)
    assert len(held["models"]) == WORKERS * WRITES


def test_every_decision_of_every_process_is_in_the_log(tmp_path: Path) -> None:
    held = _together(decision_worker, tmp_path / "promotions.json", tmp_path)
    assert len(held["events"]) == WORKERS * WRITES


def test_every_check_of_every_process_is_kept(tmp_path: Path) -> None:
    for n in range(WORKERS):
        for i in range(WRITES):
            _model(tmp_path / f"model-{n}-{i}")
    assert len(_together(gate_worker, tmp_path / "gate.json", tmp_path)) == WORKERS * WRITES


def test_the_load_gate_runs_outside_of_the_lock_and_sees_the_candidate_of_the_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process names a new candidate while the first one is audited: the new one is audited too before it is promoted."""
    ledger = tmp_path / "promotions.json"
    monkeypatch.setenv("MIND_MEM_GATE_REGISTRY", str(tmp_path / "gate.json"))
    first, second = _model(tmp_path / "first"), _model(tmp_path / "second")
    model_gate.register_candidate(WeightRef("m", "v1", first, 0.5), ledger_path=ledger)
    real, audited = model_gate.gate_check, []

    def audit(path: str, **options: Any) -> Any:
        if not audited:
            model_gate.register_candidate(WeightRef("m", "v2", second, 0.5), ledger_path=ledger)  # would wait forever inside the lock
        audited.append(path)
        return real(path, **options)

    monkeypatch.setattr(model_gate, "gate_check", audit)
    monkeypatch.setattr(ledger_file, "LOCK_WAIT_SECONDS", 2.0)
    decision = model_gate.promote_weights("m", candidate_mrr=0.6, ledger_path=ledger)
    active = model_gate.active_weights("m", ledger_path=ledger)
    assert decision.ok and active is not None and active.path == second and audited == [first, second]


def test_a_lock_that_stays_taken_is_an_error_and_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = tmp_path / "promotions.json"
    model_gate.register_candidate(WeightRef("m", "v1", "/nowhere", 0.5), ledger_path=ledger)
    before = ledger.read_bytes()
    monkeypatch.setattr(ledger_file, "LOCK_WAIT_SECONDS", 0.2)
    with FileLock(str(ledger)), pytest.raises(OSError, match="promotions.json is in use"):
        _in_a_thread(lambda: model_gate.register_candidate(WeightRef("n", "v1", "/nowhere", 0.5), ledger_path=ledger))
    assert ledger.read_bytes() == before


def _in_a_thread(call: Callable[[], None]) -> None:
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(1) as pool:
        pool.submit(call).result()
