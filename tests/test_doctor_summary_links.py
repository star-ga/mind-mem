# Copyright 2026 STARGA, Inc.
"""``mm doctor`` lists the session summaries that no signal names, and changes nothing."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import pytest
from _ended import run_until

from mind_mem import mm_cli, session_summarizer
from mind_mem.governance_gate import evict_gate, get_gate
from mind_mem.init_workspace import init
from mind_mem.storage import get_block_store

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
STEP = (
    "from mind_mem import session_summarizer as s\nws, path = sys.argv[1:]\nmessages, digest = s.read_transcript(path)\n"
    "s.write_summary(ws, path, messages, transcript_hash=digest)\n"
)


@pytest.fixture(params=["markdown", "postgres"])
def ws(request, tmp_path, monkeypatch) -> str:
    path = str(tmp_path / "ws")
    os.makedirs(path)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    if request.param == "markdown":
        init(path)
        yield path
        evict_gate(path)
        return
    if not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    psycopg = pytest.importorskip("psycopg")
    schema = f"ds_{uuid.uuid4().hex[:10]}"
    init(path, backend="postgres", dsn=_DSN, schema=schema)
    get_block_store(path)._ensure_schema()
    yield path
    evict_gate(path)
    with psycopg.connect(_DSN, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _transcript(tmp_path: Path, word: str) -> str:
    path = tmp_path / f"{word}.jsonl"
    roles = ["user", "assistant"] * 3
    rows = [{"type": role, "message": {"role": role, "content": f"We decided on {word} {n}."}} for n, role in enumerate(roles)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def _summary(ws: str, transcript: str) -> str | None:
    messages, digest = session_summarizer.read_transcript(transcript)
    return session_summarizer.write_summary(ws, transcript, messages, transcript_hash=digest)


def _doctor(capsys: pytest.CaptureFixture[str]) -> dict:
    mm_cli.main(["doctor"])
    return json.loads(capsys.readouterr().out)


def _corpus(ws: str) -> dict[str, bytes]:
    return {str(p): p.read_bytes() for folder in ("summaries", "intelligence", "memory") for p in Path(ws, folder).rglob("*.md")}


def test_a_summary_with_no_signal_is_listed_until_it_has_one(ws: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    linked = _summary(ws, _transcript(tmp_path, "oak"))
    assert linked and "summaries_without_signal" not in _doctor(capsys)
    alone = _transcript(tmp_path, "elm")
    run_until("mind_mem.session_summarizer:append_signals", STEP, ws, alone)
    before = _corpus(ws)
    (found,) = _doctor(capsys)["summaries_without_signal"]
    assert found["id"] != linked and f"[{found['id']}]" in Path(ws, found["file"]).read_text(encoding="utf-8")
    assert _corpus(ws) == before, "a report writes nothing"
    assert _summary(ws, alone) is None
    assert "summaries_without_signal" not in _doctor(capsys)


def test_a_signal_that_was_reviewed_and_removed_still_counts(ws: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sid = _summary(ws, _transcript(tmp_path, "oak"))
    store = get_block_store(ws)
    (signal,) = [b["_id"] for b in store.get_all(active_only=False) if f"Session summary {sid} from" in str(b)]
    with get_gate(ws).admit_delete(signal, rationale="reviewed", actor="test"):
        assert store.delete_block(signal)
    assert "summaries_without_signal" not in _doctor(capsys)
