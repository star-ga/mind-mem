# Copyright 2026 STARGA, Inc.
"""A second landing under a content-addressed id keeps the stored record; a message never replaces one.

An ingest event and an imported record take an id derived from their content.
Up to the 5.0.4 review a producer retry, a WAL replay or a re-import wrote the
id again with an upsert: the stored record was replaced and a field an
operator had added since was dropped, with a success reply. An agent message
id (``MSG-<second>-<8 hex>``) was written the same way. The Postgres legs read
``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import pytest

from mind_mem import agent_messaging
from mind_mem import ingestion_pipeline as ip
from mind_mem.block_create import BlockExistsError
from mind_mem.governance_gate import config_path_for, get_gate
from mind_mem.importers import run_import
from mind_mem.init_workspace import init
from mind_mem.spec_binding import SpecBindingManager
from mind_mem.storage import get_block_store

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
CHROMA_DUMP = str(Path(__file__).parent / "fixtures" / "importers" / "chroma_export.json")


@pytest.fixture(params=["markdown", "postgres"])
def workspace(request, tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path, schema = str(tmp_path / "ws"), None
    os.makedirs(path)
    if request.param == "postgres":
        if not _DSN:
            pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
        pytest.importorskip("psycopg")
        schema = f"ca_{uuid.uuid4().hex[:10]}"
        init(path, backend="postgres", dsn=_DSN, schema=schema)
    else:
        init(path)
    config = config_path_for(path)
    with open(config, encoding="utf-8") as handle:
        data = json.load(handle)
    data.setdefault("v4", {})["ingest_serve"] = {"enabled": True}
    with open(config, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    SpecBindingManager(config).rebind(config)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    monkeypatch.setenv("MIND_MEM_CONFIG", config)
    yield path
    if schema:
        import psycopg

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _add_review_note(path: str, block_id: str) -> None:
    """An operator adds a field to the stored record (the edit a replay used to drop)."""
    store = get_block_store(path)
    block = store.get_by_id(block_id)
    assert block is not None, block_id
    with get_gate(path).admit_proposal(proposal_id="REVIEW", content="[]", actor="operator"):
        store.write_block({**block, "ReviewNote": "checked by the operator"})


def test_an_ingest_replay_keeps_the_stored_record_and_says_duplicate(workspace) -> None:
    event = {"text": "The gamma service moved to region four.", "source": "producer-a"}
    first = ip.write_events(workspace, [event])
    assert len(first.written) == 1 and first.duplicates == ()
    block_id = first.written[0]
    _add_review_note(workspace, block_id)
    again = ip.write_events(workspace, [event])  # a producer retry or a WAL replay
    assert again.written == (block_id,) and again.duplicates == (block_id,)
    assert again.as_dict()["duplicates"] == [block_id]
    assert get_block_store(workspace).get_by_id(block_id)["ReviewNote"] == "checked by the operator"


def test_a_re_import_keeps_every_stored_record(workspace) -> None:
    first = run_import(workspace, "chroma", CHROMA_DUMP)
    assert first.imported == 4
    block_id = first.block_ids[0]
    _add_review_note(workspace, block_id)
    run_import(workspace, "chroma", CHROMA_DUMP)
    stored = get_block_store(workspace).get_by_id(block_id)
    assert stored is not None and stored["ReviewNote"] == "checked by the operator"


def test_a_message_id_that_another_record_holds_is_refused_not_replaced(workspace, monkeypatch) -> None:
    monkeypatch.setattr(agent_messaging, "_now_iso", lambda: "20261204T120000Z")
    monkeypatch.setattr(agent_messaging.secrets, "token_hex", lambda n: "0" * (2 * n))
    block_id = agent_messaging.send_message(workspace, "first message", reindex=False)
    with pytest.raises(BlockExistsError):
        agent_messaging.send_message(workspace, "second message under the same id", reindex=False)
    assert get_block_store(workspace).get_by_id(block_id)["Statement"] == "first message"
