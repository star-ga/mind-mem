# Copyright 2026 STARGA, Inc.
"""Each door of the knowledge graph answers after a seal as before it, and writes no text of a sealed file in the clear.

The seal moves the rows that a sealed file made to a sealed record. The same calls run in two workspaces, one plain and
one sealed, and each answer is compared. Each name that a row holds has one planted word, which no file may hold after
the seal.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from mind_mem.approval_identity import approving_as
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import EncryptionManager, has_magic
from mind_mem.governance_gate import config_path_for, get_gate
from mind_mem.graph_ingest import (
    RelationTriple,
    approve_relation_signals,
    pending_relation_signals,
    schema_report,
    stage_relation_signals,
    stale_schema_blocks,
)
from mind_mem.init_workspace import init
from mind_mem.knowledge_graph import KnowledgeGraph, default_db_path
from mind_mem.mcp.tools import graph as doors
from mind_mem.sealed_graph_rows import RECORD_REL, read_records
from mind_mem.sealed_graph_view import SealedGraph, open_graph, write_graph
from mind_mem.spec_binding import SpecBindingManager
from mind_mem.storage import get_block_store
from mind_mem.storage.refusal import StoreRefused

GOOD, NEXT = "sealed-graph-doors-passphrase-1", "sealed-graph-doors-passphrase-2"
WORD = "qvzleak"
FIRST = "D-20260101-001"
ALPHA, BRAVO, CHARLIE = f"alpha {WORD}", f"bravo {WORD}", f"charlie {WORD}"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setenv("MIND_MEM_ACL_DISABLED", "true")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", "")  # put back after the cell: _call sets it
    monkeypatch.delenv("MIND_MEM_CONFIG", raising=False)  # another test can leave one


def _call(ws: str, door: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """The answer of *door* in the workspace *ws*, with its times and its paths left out."""
    os.environ["MIND_MEM_WORKSPACE"] = ws
    with approving_as("a-reviewer"):  # the proposer is the unnamed caller, and nobody approves their own proposal
        out = door(*args, **kwargs)
    text = out if isinstance(out, str) else json.dumps(out, sort_keys=True, default=str)
    text = re.sub(r"\d{4}-\d\d-\d\dT[\d:.]+(Z|\+00:00)?", "TIME", text.replace(ws, "WS"))
    return json.loads(text) if text[:1] in "{[" else text


def _put(ws: str, block_id: str, text: str) -> None:
    block = {"_id": block_id, "Date": "2026-01-01", "Status": "active", "Statement": text, "Rationale": "seed", "Scope": "global"}
    with get_gate(ws).admit_proposal(proposal_id="SEED", content="[]", actor="pytest"):
        get_block_store(ws).write_block({**block, "Type": "decision", "Supersedes": "none", "Tags": "seed", "Sources": ["seed"]})


def _make(ws: str) -> str:
    os.makedirs(ws)
    init(ws, backend="encrypted")
    config = config_path_for(ws)
    data = json.loads(Path(config).read_text(encoding="utf-8"))
    data["v4"] = {**data.get("v4", {}), "entity_observations": {"enabled": True}}
    Path(config).write_text(json.dumps(data), encoding="utf-8")
    SpecBindingManager(config).rebind(config)
    _put(ws, FIRST, f"The plank1 service of {WORD} uses plan 1.")
    for subject, pred, target in ((ALPHA, "depends_on", BRAVO), (BRAVO, "supports", CHARLIE)):
        assert "error" not in _call(ws, doors.graph_add_edge, subject, pred, target, FIRST)
    for subject in (ALPHA, BRAVO):
        assert _call(ws, doors.propose_edge, subject, "part_of", f"delta {WORD}", FIRST)["status"] == "staged"
    assert _call(ws, doors.entity_add_observation, ALPHA, f"it runs at night {WORD}")["count"] == 1
    return ws


def _holding(ws: str) -> list[str]:
    return [p.relative_to(ws).as_posix() for p in sorted(Path(ws).rglob("*")) if p.is_file() and WORD.encode() in p.read_bytes().lower()]


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The two workspaces that each cell gets a copy of."""
    root = tmp_path_factory.mktemp("made")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
        patch.setenv("MIND_MEM_SCOPE", "admin")
        patch.setenv("MIND_MEM_ACL_DISABLED", "true")
        patch.setenv("MIND_MEM_WORKSPACE", "")
        patch.delenv("MIND_MEM_CONFIG", raising=False)
        for side in ("plain", "sealed"):
            _make(str(root / side / "ws"))
        sealed = str(root / "sealed" / "ws")
        assert encrypt_workspace(sealed)["failed"] == 0
    assert Path(sealed, RECORD_REL).is_file() and _holding(sealed) == [], "the control: the rows moved, and the word is in no file"
    return root


@pytest.fixture
def twins(made: Path, tmp_path: Path) -> tuple[str, str]:
    """Two equal workspaces: the second one is sealed."""
    shutil.copytree(made, tmp_path / "of")
    return str(tmp_path / "of" / "plain" / "ws"), str(tmp_path / "of" / "sealed" / "ws")


def _proposals(ws: str) -> list[str]:
    return [p["proposal_id"] for p in _call(ws, doors.list_edge_proposals, "all")["proposals"]]


def _links(ws: str) -> str:
    from mind_mem.agent_bridge import _build_links_section

    return _build_links_section(ALPHA, default_db_path(ws))


def _answer(ws: str) -> Any:
    from mind_mem.edge_grounded_answer import answer

    with open_graph(default_db_path(ws)) as graph:
        return answer(graph, ALPHA, hops=2, known_block_ids={FIRST}).as_dict()


def _chat(ws: str) -> Any:
    from mind_mem.chat_memory import _graph_context_for_chat

    context, payload = _graph_context_for_chat(ws, ALPHA, agent_id=None)
    return [payload, context is not None and context.serialize()]


READS: dict[str, Callable[[str], Any]] = {
    "graph_query": lambda ws: _call(ws, doors.graph_query, ALPHA, depth=3, direction="both"),
    "graph_query of a name with no row": lambda ws: _call(ws, doors.graph_query, "nobody"),
    "graph_stats": lambda ws: _call(ws, doors.graph_stats),
    "list_edge_proposals": lambda ws: _call(ws, doors.list_edge_proposals, "all"),
    "list_entity_merge_proposals": lambda ws: _call(ws, doors.list_entity_merge_proposals, "all"),
    "entity_observations": lambda ws: _call(ws, doors.entity_observations, ALPHA),
    "vault links": _links,
    "mm graph answer": lambda ws: _call(ws, _answer, ws),
    "chat": lambda ws: _call(ws, _chat, ws),
    "stale_schema_blocks": lambda ws: stale_schema_blocks(ws, current="another"),
    "schema_report": lambda ws: schema_report(ws, current="another"),
}


@pytest.mark.parametrize("name", READS)
def test_each_read_gives_after_the_seal_what_it_gave_before(twins: tuple[str, str], name: str) -> None:
    plain, sealed = (READS[name](ws) for ws in twins)
    assert plain == sealed
    if "no row" not in name and "merge" not in name:
        assert WORD in json.dumps(plain) or FIRST in json.dumps(plain) or "2" in json.dumps(plain), "the control: there is something to say"


def _no_key(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The store of *ws* is the plain one, and there is no passphrase: a sealed file stays, and nothing opens it."""
    config = Path(ws, "mind-mem.json")
    config.write_text(
        json.dumps({**json.loads(config.read_text(encoding="utf-8")), "block_store": {"backend": "markdown"}}), encoding="utf-8"
    )
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")


def _refused(call: Callable[[], Any], cause: str = "passphrase_missing") -> bool:
    try:
        out = call()
    except StoreRefused as exc:
        return exc.cause == cause
    return "error" in out and out["cause"] == cause


@pytest.mark.parametrize("name", READS)
def test_a_read_with_no_key_is_refused_never_a_smaller_answer(twins: tuple[str, str], name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_key(twins[1], monkeypatch)
    assert _refused(lambda: READS[name](twins[1]))


def _merge(ws: str) -> list[Any]:
    staged = _call(ws, doors.propose_entity_merge, ALPHA, BRAVO, f"both are one {WORD}")
    pid = staged["proposal_id"]
    joined = _call(ws, doors.approve_entity_merge, pid)
    during = _call(ws, doors.graph_query, ALPHA, depth=2, resolve_same_as=True)
    return [staged, joined, during, _call(ws, doors.reverse_entity_merge, pid), _call(ws, doors.graph_stats)]


def _ingest(ws: str) -> Any:
    assert stage_relation_signals(ws, [RelationTriple(f"echo {WORD}", "supports", ALPHA, FIRST, 0.9)]) == 1
    return approve_relation_signals(ws, [signal["signal_id"] for signal in pending_relation_signals(ws)], approver="somebody")


WRITES: dict[str, Callable[[str], Any]] = {
    "graph_add_edge": lambda ws: _call(ws, doors.graph_add_edge, CHARLIE, "supports", f"new {WORD}", FIRST),
    "graph_add_edge again": lambda ws: _call(ws, doors.graph_add_edge, ALPHA, "depends_on", BRAVO, FIRST),
    "propose_edge": lambda ws: _call(ws, doors.propose_edge, CHARLIE, "part_of", f"new {WORD}", f"{FIRST}::F1"),
    "propose_edge again": lambda ws: _call(ws, doors.propose_edge, ALPHA, "part_of", f"delta {WORD}", FIRST),
    "approve_edge": lambda ws: _call(ws, doors.approve_edge, _proposals(ws)[0]),
    "reject_edge": lambda ws: _call(ws, doors.reject_edge, _proposals(ws)[0]),
    "entity_add_observation": lambda ws: _call(ws, doors.entity_add_observation, ALPHA, f"a second fact {WORD}"),
    "merge, then its reversal": _merge,
}


@pytest.mark.parametrize("name", WRITES)
def test_each_write_answers_as_the_plain_one_and_leaves_no_text(twins: tuple[str, str], name: str) -> None:
    plain, sealed = (WRITES[name](ws) for ws in twins)
    assert plain == sealed and "error" not in json.dumps(plain)
    assert _holding(twins[1]) == []
    for read in READS:  # and what each read gives after it
        after_plain, after_sealed = (READS[read](ws) for ws in twins)
        assert after_plain == after_sealed, read
    assert encrypt_workspace(twins[1])["failed"] == 0  # a second seal run takes nothing of it back
    assert [READS[read](twins[0]) == READS[read](twins[1]) for read in READS] == [True] * len(READS)


@pytest.mark.parametrize("name", WRITES)
def test_a_write_with_no_key_is_refused_and_writes_nothing(twins: tuple[str, str], name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = twins[1]
    first = _proposals(ws)[0]
    monkeypatch.setitem(globals(), "_proposals", lambda _ws: [first])
    files = [Path(ws, RECORD_REL), Path(default_db_path(ws))]
    held = [path.read_bytes() for path in files]
    _no_key(ws, monkeypatch)
    merge = lambda: _call(ws, doors.propose_entity_merge, ALPHA, BRAVO, f"both are one {WORD}")  # noqa: E731
    assert _refused(merge if "merge" in name else lambda: WRITES[name](ws))
    assert [path.read_bytes() for path in files] == held


def _edges(ws: str) -> list[tuple[str, str]]:
    with closing(sqlite3.connect(default_db_path(ws))) as conn:
        return [tuple(row) for row in conn.execute("SELECT subject, object FROM edges")]


def test_a_row_of_a_plain_file_stays_in_the_graph_file(twins: tuple[str, str]) -> None:
    ws = twins[1]
    lines = Path(ws, RECORD_REL).read_bytes()
    Path(ws, "tasks", "PLAIN.md").write_text("[T-20260101-009]\nTitle: a plain task\nStatus: open\n", encoding="utf-8")
    assert "error" not in _call(ws, doors.graph_add_edge, "red", "supports", "blue", "T-20260101-009")
    assert _edges(ws) == [("red", "blue")] and Path(ws, RECORD_REL).read_bytes() == lines
    # an edge of the plain file that names an entity of the record says a text of a sealed file: it goes to the record
    assert "error" not in _call(ws, doors.graph_add_edge, "red", "supports", ALPHA, "T-20260101-009")
    assert _edges(ws) == [("red", "blue")] and _holding(ws) == []
    assert _call(ws, doors.graph_stats)["edges"] == 4


def test_the_first_write_after_a_seal_with_no_graph_goes_to_the_record(tmp_path: Path) -> None:
    ws = _make(str(tmp_path / "ws"))
    os.remove(default_db_path(ws))
    for side in ("-wal", "-shm"):
        Path(default_db_path(ws) + side).unlink(missing_ok=True)
    assert encrypt_workspace(ws)["failed"] == 0 and not Path(ws, RECORD_REL).exists()
    assert "error" not in _call(ws, doors.graph_add_edge, ALPHA, "supports", BRAVO, FIRST)
    assert _holding(ws) == [] and _call(ws, doors.graph_stats)["edges"] == 1


def test_a_relation_signal_of_a_sealed_file_makes_a_row_of_the_record(twins: tuple[str, str]) -> None:
    plain, sealed = (_ingest(ws) for ws in twins)
    assert len(plain["applied"]) == len(sealed["applied"]) == 1 and plain["errors"] == sealed["errors"] == {}
    assert _holding(twins[1]) == []
    assert READS["graph_stats"](twins[0]) == READS["graph_stats"](twins[1])


def test_two_open_graphs_do_not_lose_the_row_of_each_other(twins: tuple[str, str]) -> None:
    ws = twins[1]
    first, second = _proposals(ws)
    one, two = (write_graph(default_db_path(ws), proposal=first) for _ in range(2))
    with closing(one), closing(two):
        assert one.reject_edge(first).status == "rejected"
        assert two.reject_edge(second).status == "rejected"
        with pytest.raises(ValueError, match="rejected"):
            two.approve_edge(first)
    assert {p["status"] for p in _call(ws, doors.list_edge_proposals, "all")["proposals"]} == {"rejected"}


def test_a_write_that_is_refused_leaves_no_entity(twins: tuple[str, str]) -> None:
    from mind_mem.admission import UngatedWriteError

    ws = twins[1]
    lines = Path(ws, RECORD_REL).read_bytes()
    with closing(write_graph(default_db_path(ws), source=FIRST)) as graph:
        assert isinstance(graph, SealedGraph)
        with pytest.raises(UngatedWriteError):
            graph.add_edge(f"ghost {WORD}", "supports", ALPHA, source_block_id=FIRST)
        graph._enforce_ontology = lambda *_args: (_ for _ in ()).throw(ValueError("no"))  # type: ignore[method-assign]
        with get_gate(ws).admit_proposal(proposal_id="SEED", content="[]", actor="pytest"), pytest.raises(ValueError, match="no"):
            graph.add_edge(f"ghost {WORD}", "supports", ALPHA, source_block_id=FIRST)
        assert graph.entities.lookup(f"ghost {WORD}") is None
    assert Path(ws, RECORD_REL).read_bytes() == lines


def test_a_rotation_keeps_each_row_and_the_next_key_reads_it(twins: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    plain, ws = twins
    assert _call(ws, doors.reject_edge, _proposals(ws)[0])["status"] == "rejected"
    assert _call(plain, doors.reject_edge, _proposals(plain)[0])["status"] == "rejected"
    sealed = [str(p) for p in Path(ws).rglob("*.md") if has_magic(p.read_bytes()[:6])]
    EncryptionManager(ws, GOOD).rotate_key(NEXT, sealed)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", NEXT)
    assert [READS[name](ws) for name in READS] == [READS[name](plain) for name in READS]


def test_an_older_row_of_the_graph_file_does_not_undo_a_decision(twins: tuple[str, str]) -> None:
    """A release that opened the graph file alone could stage the same proposal again: the decision of the record stays."""
    ws = twins[1]
    first, second = _proposals(ws)
    _call(ws, doors.reject_edge, first)
    with closing(KnowledgeGraph(default_db_path(ws))) as graph:  # what 5.0.4 wrote: a new staged row, and a decision of its own
        for subject in (ALPHA, BRAVO):
            graph.propose_edge(subject, "part_of", f"delta {WORD}", source_block_id=FIRST)
        graph.reject_edge(second)
    want = {first: "rejected", second: "rejected"}
    for _ in range(2):
        assert {p["proposal_id"]: p["status"] for p in _call(ws, doors.list_edge_proposals, "all")["proposals"]} == want
        assert encrypt_workspace(ws)["failed"] == 0 and _holding(ws) == []


def test_a_line_that_an_append_left_part_way_is_left_out_and_a_damaged_one_is_refused(twins: tuple[str, str]) -> None:
    ws = twins[1]
    record, want = Path(ws, RECORD_REL), _call(ws, doors.graph_stats)
    whole = record.read_bytes()
    record.write_bytes(whole + b'{"rows": "abc')
    assert _call(ws, doors.graph_stats) == want
    assert "error" not in _call(ws, doors.graph_add_edge, CHARLIE, "supports", f"new {WORD}", FIRST)
    assert _call(ws, doors.graph_stats)["edges"] == want["edges"] + 1
    assert len(read_records(ws, GOOD)) == len(whole.splitlines()) + 1
    line = json.loads(whole.splitlines()[0])
    record.write_text(json.dumps({**line, "sha256": "0" * 64}) + "\n", encoding="utf-8")
    assert _refused(lambda: _call(ws, doors.graph_stats), "decrypt_failed")


def test_a_bundle_holds_no_edge_of_a_sealed_file_and_says_how_many(twins: tuple[str, str]) -> None:
    from mind_mem.mcp.tools.core import build_core

    ws = twins[1]
    Path(ws, "tasks", "PLAIN.md").write_text("[T-20260101-009]\nTitle: a plain task\nStatus: open\n", encoding="utf-8")
    assert "error" not in _call(ws, doors.graph_add_edge, "red", "supports", "blue", "T-20260101-009")
    out = {side: _call(side, build_core, "n", "1") for side in twins}
    assert out[ws]["sealed_edges_left_out"] == 2 and out[ws]["manifest"]["edge_count"] == 1
    assert "sealed_edges_left_out" not in out[twins[0]] and out[twins[0]]["manifest"]["edge_count"] == 2
    assert WORD.encode() not in b"".join(_members(ws))


def _members(ws: str) -> list[bytes]:
    import tarfile

    (path,) = Path(ws).rglob("*.mmcore")
    with tarfile.open(path) as bundle:
        return [bundle.extractfile(name).read() for name in bundle.getnames()]  # type: ignore[union-attr]


def test_a_workspace_with_no_sealed_file_opens_the_graph_file_itself(twins: tuple[str, str]) -> None:
    db_path = default_db_path(twins[0])
    for graph in (open_graph(db_path), open_graph(db_path, read_only=True), write_graph(db_path, source=FIRST, names=(ALPHA,))):
        with closing(graph):
            assert type(graph) is KnowledgeGraph
