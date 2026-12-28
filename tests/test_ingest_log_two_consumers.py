# Copyright 2026 STARGA, Inc.
"""Two programs that apply one ingest log: each accepted event is applied, whatever they do at the same time."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from mind_mem import ingestion_pipeline as pipeline
from mind_mem.ingestion_pipeline import WriteAheadLog, replay_wal
from mind_mem.init_workspace import init


@pytest.fixture
def ws(tmp_path: Path) -> str:
    workspace = str(tmp_path / "ws")
    init(workspace)
    path = Path(workspace, "mind-mem.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    config.setdefault("v4", {})["ingest_serve"] = {"enabled": True}
    path.write_text(json.dumps(config), encoding="utf-8")
    return workspace


def _beside(work: Callable[[], object]) -> threading.Thread:
    """Start *work* as another program does, and go on when it has ended or waits."""
    other = threading.Thread(target=work)
    other.start()
    other.join(1.0)
    return other


def test_a_second_consumer_makes_the_first_one_skip_nothing(ws: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = str(tmp_path / "log.jsonl")
    log = WriteAheadLog(path)
    for n in range(10):
        log.append({"text": f"event {n}"})
    applied: list[str] = []
    beside: list[threading.Thread] = []

    def write(_workspace: str, event: dict[str, str], *, actor: str) -> str:
        if not beside:
            beside.append(threading.Thread())
            beside[0] = _beside(lambda: replay_wal(ws, WriteAheadLog(path)))
        applied.append(event["text"])
        return event["text"]

    monkeypatch.setattr(pipeline, "_write_admitted", write)
    replay_wal(ws, log, max_items=4)
    beside[0].join(30)
    assert not beside[0].is_alive() and set(applied) == {f"event {n}" for n in range(10)}
    assert log.applied_count() == 10, "the offset is never behind the end of the log"
    for n in range(10, 13):
        log.append({"text": f"event {n}"})
    replay_wal(ws, log)
    assert set(applied) == {f"event {n}" for n in range(13)}, "what was accepted after it is applied too"


def test_an_event_that_comes_while_another_program_shortens_the_log_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = str(tmp_path / "log.jsonl")
    log = WriteAheadLog(path)
    log.compact_bytes = 1
    for n in range(4):
        log.append({"text": f"event {n}"})
    log.advance(2)
    real, beside = pipeline.replace_file, []

    def replace(staged: str, target: str) -> None:
        beside.append(_beside(lambda: WriteAheadLog(path).append({"text": "just now"})))
        real(staged, target)

    monkeypatch.setattr(pipeline, "replace_file", replace)
    log.compact()
    beside[0].join(30)
    assert [event["text"] for event in log.pending()] == ["event 2", "event 3", "just now"]


def test_a_pass_beside_another_program_takes_nothing_and_waits_only_as_long_as_it_is_told(ws: str, tmp_path: Path) -> None:
    import time

    path = str(tmp_path / "log.jsonl")
    log, queue = WriteAheadLog(path), pipeline.IngestionQueue(capacity=4)
    log.append({"text": "event"})
    assert queue.offer({"text": "event"})
    other = WriteAheadLog(path)
    with other.one_consumer():
        begin = time.monotonic()
        assert pipeline.drain_once(ws, ingestion=queue, wal=log, wait=0.2).processed == 0
        assert time.monotonic() - begin < 5
        assert len(queue.drain()) == 1, "its place is kept until the event is applied"
        assert queue.offer({"text": "event"})
    replay_wal(ws, other)
    assert pipeline.drain_once(ws, ingestion=queue, wal=log).processed == 0
    assert queue.drain() == [], "the other program applied it, so its place is free"
