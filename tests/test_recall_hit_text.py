"""A recall hit shows the text of its block, for every block type and on every store.

A captured signal holds its text in ``Excerpt``. The excerpt builder did not know that
field and showed the block id as if it were text, and a database hit named no source.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Iterator

import pytest

from mind_mem import _recall_core
from mind_mem._recall_core import _pg_block_to_hit
from mind_mem._recall_detection import get_block_type, get_excerpt
from mind_mem.block_store_postgres import PostgresBlockStore, _block_to_row, _row_to_block
from mind_mem.capture_block import _signal_block
from mind_mem.corpus_registry import BLOCK_PREFIX_MAP
from mind_mem.init_workspace import init as init_workspace
from mind_mem.recall import recall
from mind_mem.sqlite_index import build_index
from mind_mem.storage import get_block_store

QUERY = "zebrafish"
SECRET = "canarywithheldtext"


def _signal(block_id: str, text: str, **fields: Any) -> dict[str, Any]:
    """A signal as the capture door builds it, after its review."""
    sig = {"type": "decision", "text": text, "line": 7, "structure": {"subject": "the port", "tags": [QUERY]}}
    return {**_signal_block(sig, block_id, "2026-05-28"), "Status": "applied", **fields}


#: One row for each block type: the fields that its writer or its documented layout gives it.
LAYOUTS: dict[str, tuple[dict[str, Any], str]] = {
    "decision": ({"_id": "D-20260528-001", "Statement": "text of a decision", "Sources": ["notes.md:4"]}, "text of a decision"),
    "task": ({"_id": "T-20260528-001", "Title": "text of a task", "Context": "other"}, "text of a task"),
    "project": ({"_id": "PRJ-orchid", "Name": "text of a project"}, "text of a project"),
    "person": ({"_id": "PER-alice", "Name": "text of a person"}, "text of a person"),
    "tool": ({"_id": "TOOL-lathe", "Name": "text of a tool"}, "text of a tool"),
    "incident": ({"_id": "INC-20260528-orchid", "Title": "text of an incident", "Summary": "other"}, "text of an incident"),
    "contradiction": ({"_id": "C-20260528-001", "Statement": "text of a contradiction"}, "text of a contradiction"),
    "drift": ({"_id": "DREF-20260528-001", "Signal": "dead", "Summary": "text of a drift"}, "text of a drift"),
    "signal": (_signal("SIG-20260528-702", "text of a signal"), "text of a signal"),
    "guardrail": ({"_id": "GR-20260528-001", "Type": "Guardrail", "Statement": "text of a guardrail"}, "text of a guardrail"),
    "task_frame": ({"_id": "TF-20260528-001", "Type": "TaskFrame", "Goal": "text of a frame"}, "text of a frame"),
    "dead_end": ({"_id": "DE-20260528-001", "Approach": "text of a dead end", "WhyFailed": "other"}, "text of a dead end"),
    "proposal": (
        {"_id": "P-20260528-001", "Type": "edit", "TargetBlock": "D-1", "Evidence": ["text of a proposal"]},
        "text of a proposal",
    ),
    "impact": (
        {"_id": "I-20260528-001", "Decision": "D-1", "Affects": ["Projects: PRJ-orchid", "Tasks: T-1"], "Reason": "auto-generated"},
        "Projects: PRJ-orchid; Tasks: T-1",
    ),
    "image": ({"_id": "INBOX-IMG-20260528-001", "Statement": "text of an image"}, "text of an image"),
    "audio": ({"_id": "INBOX-AUD-20260528-001", "Statement": "text of an audio"}, "text of an audio"),
}
NO_TEXT = {"_id": "D-20260528-009", "Type": "Decision"}


def _stored(block: dict[str, Any], **fields: Any) -> dict[str, Any]:
    return {"Date": "2026-05-28", "Status": "active", "Tags": QUERY, **block, **fields}


@pytest.fixture
def files(tmp_path: Path) -> str:
    root = str(tmp_path / "ws")
    os.makedirs(root)
    init_workspace(root)
    return root


@pytest.fixture
def database(tmp_path: Path) -> Iterator[tuple[str, PostgresBlockStore]]:
    """A workspace on a scratch schema of a live Postgres."""
    psycopg = pytest.importorskip("psycopg")
    dsn = os.environ.get("MIND_MEM_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set: no live Postgres available")
    schema = f"mm_text_{uuid.uuid4().hex[:12]}"
    root = tmp_path / "pgws"
    root.mkdir()
    config = {"recall": {"backend": "scan"}, "block_store": {"backend": "postgres", "dsn": dsn, "schema": schema}}
    (root / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    store = PostgresBlockStore(dsn=dsn, schema=schema, workspace=str(root))
    store._ensure_schema()
    try:
        yield str(root), store
    finally:
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        store.close()


def _hits(root: str, query: str = QUERY, **kwargs: Any) -> dict[str, dict[str, Any]]:
    return {hit["_id"]: hit for hit in recall(root, query, limit=50, rerank=False, **kwargs)}


def _use_index(root: str) -> None:
    path = Path(root, "mind-mem.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**config, "recall": {**config.get("recall", {}), "backend": "sqlite"}}), encoding="utf-8")
    build_index(root)


def test_the_table_has_a_row_for_every_block_type() -> None:
    assert {kind: get_block_type(block["_id"]) for kind, (block, _) in LAYOUTS.items()} == {kind: kind for kind in LAYOUTS}
    typed = {get_block_type(f"{prefix}-1") for prefix in BLOCK_PREFIX_MAP} - {"unknown"}
    assert typed and typed <= set(LAYOUTS)


@pytest.mark.parametrize("kind", LAYOUTS)
def test_a_database_row_gives_a_hit_with_its_text(kind: str) -> None:
    block, text = LAYOUTS[kind]
    block_id, file_path, _content, metadata = _block_to_row(_stored(block))
    hit = _pg_block_to_hit(_row_to_block({"id": block_id, "file_path": file_path, "metadata": json.loads(metadata)}), 1.0)
    assert hit["excerpt"] == text


@pytest.mark.usefixtures("admitted")
def test_live_database_hits_carry_text_and_source(database: tuple[str, PostgresBlockStore]) -> None:
    root, store = database
    for block, _ in LAYOUTS.values():
        store.write_block(_stored(block))
    store.write_block(_stored(NO_TEXT))
    # The database searches the statement alone when a block has one, else every field, the tags too.
    hits = {**_hits(root), **_hits(root, "text")}
    assert {kind: hits[block["_id"]]["excerpt"] for kind, (block, _) in LAYOUTS.items()} == {k: t for k, (_, t) in LAYOUTS.items()}
    assert hits["SIG-20260528-702"]["Source"] == "memory/2026-05-28.md:7"
    assert hits["D-20260528-001"]["Sources"] == ["notes.md:4"]
    assert (hits[NO_TEXT["_id"]]["excerpt"], hits[NO_TEXT["_id"]]["no_text"]) == ("", True)
    assert not any("no_text" in hits[block["_id"]] for block, _ in LAYOUTS.values())


@pytest.mark.usefixtures("admitted")
def test_live_database_withholds_the_text_of_a_pending_signal(database: tuple[str, PostgresBlockStore]) -> None:
    root, store = database
    store.write_block(_stored(_signal("SIG-20260528-703", SECRET, Status="pending")))
    store.write_block(_stored(_signal("SIG-20260528-704", "a reviewed text")))
    assert set(_hits(root)) == {"SIG-20260528-704"}
    assert SECRET not in json.dumps(recall(root, SECRET, limit=50))


@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "sqlite"])
@pytest.mark.usefixtures("admitted")
def test_file_store_hits_carry_text_and_source(files: str, indexed: bool) -> None:
    store = get_block_store(files)
    served = {kind: row for kind, row in LAYOUTS.items() if row[0]["_id"].split("-")[0] in BLOCK_PREFIX_MAP}
    for block, _ in served.values():
        store.write_block(_stored(block))
    store.write_block(_stored(NO_TEXT))
    if indexed:
        _use_index(files)
    hits = _hits(files)
    assert {kind: hits[block["_id"]]["excerpt"] for kind, (block, _) in served.items()} == {k: t for k, (_, t) in served.items()}
    assert hits["SIG-20260528-702"]["file"] == "intelligence/SIGNALS.md"
    assert (hits[NO_TEXT["_id"]]["excerpt"], hits[NO_TEXT["_id"]]["no_text"]) == ("", True)
    assert not any("no_text" in hits[block["_id"]] for block, _ in served.values())


@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "sqlite"])
@pytest.mark.parametrize("status", ["pending", "quarantined", "a status that nobody knows"])
@pytest.mark.usefixtures("admitted")
def test_file_store_withholds_the_text_of_an_inadmissible_signal(files: str, indexed: bool, status: str) -> None:
    store = get_block_store(files)
    store.write_block(_stored(_signal("SIG-20260528-703", SECRET, Status=status)))
    store.write_block(_stored(_signal("SIG-20260528-704", "a reviewed text")))
    if indexed:
        _use_index(files)
    assert _hits(files)["SIG-20260528-704"]["excerpt"] == "a reviewed text"
    assert SECRET not in json.dumps(recall(files, QUERY, limit=50))


@pytest.mark.usefixtures("admitted")
def test_a_direct_hybrid_search_carries_the_text_too(files: str) -> None:
    from mind_mem.hybrid_recall import HybridBackend

    store = get_block_store(files)
    store.write_block(_stored(LAYOUTS["signal"][0]))
    store.write_block(_stored(NO_TEXT))
    hits = {hit["_id"]: hit for hit in HybridBackend({"backend": "hybrid", "vector_enabled": False}).search(QUERY, files, limit=10)}
    assert {key: (hit["excerpt"], hit.get("no_text", False)) for key, hit in hits.items()} == {
        "SIG-20260528-702": ("text of a signal", False),
        NO_TEXT["_id"]: ("", True),
    }


@pytest.mark.usefixtures("admitted")
def test_the_command_prints_the_text(files: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    get_block_store(files).write_block(_stored(LAYOUTS["signal"][0]))
    monkeypatch.setattr("sys.argv", ["mind-mem-recall", "--query", QUERY, "--workspace", files, "--json"])
    _recall_core.main()
    assert [hit["excerpt"] for hit in json.loads(capsys.readouterr().out)] == ["text of a signal"]


def test_the_evidence_of_a_prompt_holds_the_text(files: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Chat takes the text of a graph source, and of a hit bound to an agent, from the block itself."""
    from mind_mem import chat_memory

    signal = {**LAYOUTS["signal"][0], "_source_file": "intelligence/SIGNALS.md"}
    block_id = signal["_id"]
    monkeypatch.setattr(chat_memory, "_admitted_blocks_for_agent", lambda *_a: {block_id: signal})
    monkeypatch.setattr(chat_memory, "_admitted_graph_blocks", lambda *_a: {block_id: signal})
    monkeypatch.setattr(chat_memory, "_graph_provenance_ids", lambda _context: {block_id, "SIG-20260528-999"})
    assert [hit["excerpt"] for hit in chat_memory._graph_supporting_hits(files, None, agent_id=None)] == ["text of a signal"]
    seen: list[str] = []

    def generate(request: Any) -> str:
        seen.extend(item.excerpt for item in request.evidence)
        return chat_memory.NO_RECORD

    row = {"_id": block_id, "file": "intelligence/SIGNALS.md", "score": 1.0, "excerpt": block_id}
    chat_memory.chat_with_memory(files, "which port?", generator=generate, recall_fn=lambda *_a: [row], agent_id="alice")
    assert seen == ["text of a signal"]


def test_an_old_vector_row_that_holds_the_id_is_served_with_the_text(files: str) -> None:
    """A stored index row of an older version needs no new index: the exit reads the block."""
    from mind_mem.search_exits import current_rows

    block_id = "SIG-20260528-702"
    Path(files, "intelligence", "SIGNALS.md").write_text(f"[{block_id}]\nStatus: applied\nExcerpt: the real text\n", encoding="utf-8")
    row = {"_id": block_id, "excerpt": block_id, "file": "intelligence/SIGNALS.md", "status": "applied", "score": 1.0}
    assert [hit["excerpt"] for hit in current_rows([row], files)] == ["the real text"]


def test_the_excerpt_is_never_the_id_and_never_a_private_field() -> None:
    assert get_excerpt({"_id": "D-1"}) == ""
    assert get_excerpt({"_id": "D-1", "Statement": "  ", "ActorId": "x", "ContentHash": "y", "_raw": "z"}) == ""
    assert get_excerpt({"_id": "D-1", "Statement": ["one", "two"]}) == "one; two"
