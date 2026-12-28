"""An edge of the knowledge graph is shown while the block it came from is served, at each door that shows edges."""

from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from mind_mem.init_workspace import init
from mind_mem.knowledge_graph import KnowledgeGraph, default_db_path
from mind_mem.mcp.infra.workspace import use_workspace

LIVE, HELD, SHARED = "D-20260101-001", "D-20260101-002", "D-20260101-003"


def _block(block_id: str, status: str = "active") -> str:
    return f"[{block_id}]\nDate: 2026-01-01\nStatus: {status}\nStatement: a text about {block_id}\n\n---\n\n"


@pytest.fixture
def ws(tmp_path: Path, admitted, monkeypatch) -> str:
    """gateway -> redis (served), gateway -> codename (withheld), gateway -> mesh (served, below shared/)."""
    root = str(tmp_path / "ws")
    init(root)
    (Path(root) / "decisions" / "DECISIONS.md").write_text(_block(LIVE) + _block(HELD, "quarantined"), encoding="utf-8")
    shared = Path(root) / "shared" / "decisions"
    shared.mkdir(parents=True)
    (shared / "DECISIONS.md").write_text(_block(SHARED), encoding="utf-8")
    with KnowledgeGraph(default_db_path(root)) as graph:
        graph.add_edge("gateway", "depends_on", "redis", source_block_id=LIVE)
        graph.add_edge("gateway", "depends_on", "codename", source_block_id=HELD)
        graph.add_edge("codename", "depends_on", "behind", source_block_id=LIVE)
        graph.add_edge("gateway", "depends_on", "mesh", source_block_id=SHARED)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    return root


def _tool(ws: str, name: str, **arguments) -> dict:
    from mind_mem.mcp.tools import graph

    with use_workspace(ws):
        return json.loads(getattr(graph, name)(**arguments))


def _view(ws: str, entity: str) -> dict:
    from mind_mem.viewer import make_server

    server = make_server(ws, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        connection.request("GET", f"/api/graph?entity={entity}&depth=2")
        return json.loads(connection.getresponse().read())
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def _command(ws: str, capsys, monkeypatch, entity: str) -> str:
    from mind_mem import mm_cli

    monkeypatch.setattr(mm_cli, "_workspace", lambda: ws)
    args = mm_cli.build_parser().parse_args(["graph-answer", entity, "--json"])
    assert args.func(args) == 0
    return capsys.readouterr().out


def _names(neighbors: list[dict]) -> set[str]:
    return {row["entity"] for row in neighbors}


def test_the_tool_shows_and_walks_only_edges_of_served_blocks(ws: str) -> None:
    out = _tool(ws, "graph_query", entity="gateway", depth=3)
    assert _names(out["neighbors"]) == {"redis", "mesh"}  # not codename, and not what lies behind it


def test_the_counts_are_the_counts_of_what_can_be_shown(ws: str) -> None:
    out = _tool(ws, "graph_stats")
    assert (out["edges"], out["predicates"], out["orphan_entities"]) == (3, {"depends_on": 3}, 0)


def test_the_viewer_shows_only_edges_of_served_blocks(ws: str) -> None:
    assert _names(_view(ws, "gateway")["neighbors"]) == {"redis", "mesh"}


def test_the_command_line_shows_only_edges_of_served_blocks(ws: str, capsys, monkeypatch) -> None:
    out = _command(ws, capsys, monkeypatch, "gateway")
    assert "redis" in out and "codename" not in out


def test_the_command_line_knows_the_blocks_of_every_namespace(ws: str, capsys, monkeypatch) -> None:
    context = json.loads(_command(ws, capsys, monkeypatch, "gateway"))["context"]
    assert SHARED in {triple["source_block_id"] for triple in context["triples"]}
    assert "provenance_missing" not in {gap["kind"] for gap in context["gaps"]}


def test_a_chat_answers_from_a_shared_block_and_not_from_a_withheld_one(ws: str) -> None:
    from mind_mem.chat_memory import chat_with_memory

    answer = chat_with_memory(ws, "what does the gateway depend on?", graph_seed="gateway")
    rendered = json.dumps(answer.graph_evidence)
    assert answer.graph_evidence["status"] == "served", answer.warnings
    assert "mesh" in rendered and "codename" not in rendered


def test_a_bundle_ships_only_edges_of_served_blocks(ws: str) -> None:
    import zipfile

    from mind_mem.mcp.tools.core import build_core

    with use_workspace(ws):
        out = json.loads(build_core("team", "1.0.0"))
    raw = Path(out["path"]).read_bytes()
    try:
        with zipfile.ZipFile(out["path"]) as bundle:
            raw = b"".join(bundle.read(name) for name in bundle.namelist())
    except zipfile.BadZipFile:
        import io
        import tarfile

        with tarfile.open(fileobj=io.BytesIO(raw)) as bundle:
            raw = b"".join(bundle.extractfile(member).read() for member in bundle if member.isfile())
    assert LIVE.encode() in raw and SHARED.encode() in raw and HELD.encode() not in raw


def test_the_links_of_a_note_leave_out_a_withheld_source(ws: str) -> None:
    from mind_mem.agent_bridge import _build_links_section

    section = _build_links_section("gateway", default_db_path(ws), ws)
    assert "[[redis]]" in section and "codename" not in section


def test_the_fused_recall_does_not_walk_through_a_withheld_source(ws: str) -> None:
    from mind_mem.kg_fusion import kg_expand

    corpus = [{"_id": LIVE, "Status": "active", "Statement": "x"}, {"_id": HELD, "Status": "quarantined", "Statement": "y"}]
    hit = [{"_id": "D-20260101-009", "score": 1.0}]
    with KnowledgeGraph(default_db_path(ws)) as graph:
        graph.add_edge("alpha", "depends_on", "beta", source_block_id=HELD)
        graph.add_edge("beta", "depends_on", "gamma", source_block_id=LIVE)
        assert kg_expand(hit, corpus, graph, "alpha", workspace=ws) == hit  # gamma lies behind the withheld edge
        assert [row["_id"] for row in kg_expand(hit, corpus, graph, "beta", workspace=ws)[1:]] == [LIVE]


def test_a_deleted_block_takes_its_edges_out_of_every_answer(ws: str, capsys, monkeypatch) -> None:
    from mind_mem.mcp.tools.memory_ops import delete_memory_item

    assert "redis" in _names(_tool(ws, "graph_query", entity="gateway")["neighbors"])
    with use_workspace(ws):
        assert json.loads(delete_memory_item(LIVE, rationale="the owner asked"))["status"] == "deleted"
    assert _names(_tool(ws, "graph_query", entity="gateway")["neighbors"]) == {"mesh"}
    assert _tool(ws, "graph_stats")["edges"] == 1
    assert _names(_view(ws, "gateway")["neighbors"]) == {"mesh"}
    assert "redis" not in _command(ws, capsys, monkeypatch, "gateway")


def test_a_name_that_only_a_withdrawn_block_gave_answers_as_an_unknown_one(ws: str, capsys, monkeypatch) -> None:
    with KnowledgeGraph(default_db_path(ws)) as graph:
        graph.add_edge("nightfall", "depends_on", "codename", source_block_id=HELD)
    assert _view(ws, "nightfall")["reason"] == _view(ws, "never-heard")["reason"]
    kinds = [gap["kind"] for gap in json.loads(_command(ws, capsys, monkeypatch, "nightfall"))["context"]["gaps"]]
    assert kinds == ["unknown_entity"]


def test_an_equivalence_shows_no_name_of_a_withdrawn_block(ws: str) -> None:
    with KnowledgeGraph(default_db_path(ws)) as graph:
        graph.add_edge("nightfall", "depends_on", "x", source_block_id=HELD)
        for loser in ("nightfall", "mesh"):
            proposal = graph.propose_entity_merge("redis", loser, rationale="the same thing under two names")
            graph.approve_entity_merge(proposal.proposal_id)
        assert graph.same_as_component("redis") == ("mesh", "nightfall", "redis")  # a writer sees each one
    out = _tool(ws, "graph_query", entity="redis", direction="both")
    assert "mesh" in _names(out["neighbors"]) and "nightfall" not in _names(out["neighbors"])
    assert "gateway" in _names(_tool(ws, "graph_query", entity="mesh", direction="incoming", resolve_same_as=True)["neighbors"])


def test_the_review_queue_shows_no_text_of_a_withdrawn_block(ws: str) -> None:
    for subject, source in (("nightfall", HELD), ("open", LIVE), ("early", "D-20260109-001")):
        assert _tool(ws, "propose_edge", subject=subject, predicate="part_of", object="x", source_block_id=source)["status"] == "staged"
    with KnowledgeGraph(default_db_path(ws)) as graph:
        graph.add_edge("nightfall", "depends_on", "codename", source_block_id=HELD)
        graph.propose_entity_merge("redis", "nightfall", rationale="nightfall is another name")
        graph.propose_entity_merge("redis", "mesh", rationale="mesh is another name")
    edges = _tool(ws, "list_edge_proposals")["proposals"]
    assert {row.get("subject") for row in edges} == {"open", "early", None}
    withheld = next(row for row in edges if "withheld" in row)
    assert withheld["proposal_id"] and _tool(ws, "reject_edge", proposal_id=withheld["proposal_id"])["status"] == "rejected"
    merges = _tool(ws, "list_entity_merge_proposals")["proposals"]
    assert sorted("withheld" in row for row in merges) == [False, True]
    assert "nightfall" not in json.dumps(edges + merges)


def test_a_hidden_entity_joins_no_equivalence_and_no_corroboration(ws: str) -> None:
    from mind_mem.graph_sources import GraphSources

    with KnowledgeGraph(default_db_path(ws)) as graph:
        graph.add_edge("nightfall", "depends_on", "x", source_block_id=HELD)
        graph.add_edge("gateway", "depends_on", "redis", source_block_id=HELD)
        graph.approve_entity_merge(graph.propose_entity_merge("redis", "nightfall", rationale="the same thing").proposal_id)
        graph.sources = GraphSources(ws)
        assert graph.same_as_component("redis") == ("redis",)
        assert graph.same_as_component("nightfall") == ()
        assert graph.corroboration_of("gateway", "depends_on", "redis").source_block_ids == (LIVE,)


@pytest.mark.parametrize("door", ["graph_add_edge", "propose_edge"])
def test_a_write_of_an_edge_that_no_door_shows_says_so(ws: str, door: str) -> None:
    def write(subject: str, source: str) -> dict:
        return _tool(ws, door, subject=subject, predicate="part_of", object="x", source_block_id=source)

    before = _tool(ws, "graph_stats")["edges_not_shown"]
    web, rfc, live = write("one", "https://wiki.example/a"), write("two", "RFC-9110"), write("three", LIVE)
    assert web["shown"] is False and "no block can have this id" in web["shown_reason"]
    assert rfc["shown"] is False and "RFC-9110" in rfc["shown_reason"] and "can have" not in rfc["shown_reason"]
    assert "shown" not in live and "error" not in live
    assert (before, _tool(ws, "graph_stats")["edges_not_shown"]) == (1, 3 if door == "graph_add_edge" else 1)


def test_one_chat_reads_the_corpus_one_time_for_each_check(ws: str, monkeypatch) -> None:
    from mind_mem import namespace_retrieval
    from mind_mem.chat_memory import chat_with_memory

    read, calls = namespace_retrieval.operator_blocks, []
    monkeypatch.setattr(namespace_retrieval, "operator_blocks", lambda workspace: calls.append(1) or read(workspace))
    assert chat_with_memory(ws, "what does the gateway depend on?", graph_seed="gateway").grounded
    assert len(calls) <= 3


def test_a_chat_that_cites_a_live_block_outside_of_the_graph_says_what_is_wrong(ws: str) -> None:
    from mind_mem.chat_memory import chat_with_memory

    other = "D-20260101-008"
    with (Path(ws) / "decisions" / "DECISIONS.md").open("a", encoding="utf-8") as corpus:
        corpus.write(_block(other))
    answer = chat_with_memory(
        ws, "what does the gateway depend on?", graph_seed="gateway", generator=lambda _r: f"It is so [[{other}]].", on_invalid="abstain"
    )
    assert answer.rejected and "unresolvable" not in " ".join(answer.warnings)


def test_the_lineage_and_the_stale_list_leave_out_a_withdrawn_block(ws: str) -> None:
    from mind_mem.causal_graph import CausalGraph
    from mind_mem.mcp.tools.lineage import add_block_edge, block_lineage
    from mind_mem.mcp.tools.memory_ops import stale_blocks

    CausalGraph(ws).add_edge(HELD, LIVE, "depends_on")
    CausalGraph(ws).add_edge(SHARED, HELD, "depends_on")
    CausalGraph(ws).propagate_staleness(HELD)
    CausalGraph(ws).propagate_staleness(LIVE)
    with use_workspace(ws):
        for target in (HELD, SHARED):
            assert "error" not in json.loads(add_block_edge(LIVE, target, "cites"))
        lineage, stale = block_lineage(LIVE), stale_blocks()
    assert SHARED in lineage and HELD not in lineage
    assert SHARED in stale and HELD not in json.dumps(json.loads(stale).get("stale_blocks", json.loads(stale))).replace("Upstream", "")


def test_the_fused_recall_finds_an_entity_with_a_number() -> None:
    from types import SimpleNamespace

    from mind_mem.kg_fusion import resolve_query_entities

    known = SimpleNamespace(lookup=lambda name: name if name in {"phase 2", "d-20260101-001"} else None)
    assert resolve_query_entities("phase 2 status of D-20260101-001", known) == ["phase 2", "d-20260101-001"]


def test_an_edge_without_a_source_block_stays() -> None:
    from mind_mem.graph_sources import GraphSources

    sources = GraphSources("/nowhere", ids=())
    assert sources.served("") and sources.served(None) and not sources.served(LIVE)


def test_an_id_with_one_withdrawn_copy_is_not_served(ws: str) -> None:
    from mind_mem.graph_sources import admitted_source_ids, withdrawn_ids

    folder = Path(ws) / "agents" / "bob" / "decisions"
    folder.mkdir(parents=True)
    (folder / "DECISIONS.md").write_text(_block(LIVE, "quarantined"), encoding="utf-8")
    assert admitted_source_ids(ws, None) == {SHARED}
    assert withdrawn_ids(ws) == {LIVE, HELD}


def test_the_filter_of_a_scope_is_the_scope(ws: str) -> None:
    from mind_mem.graph_sources import GraphSources

    scope = SimpleNamespace(workspace=ws, principal="bob", servable=frozenset({SHARED}))
    with KnowledgeGraph(default_db_path(ws)) as graph:
        graph.sources = GraphSources.of_scope(scope)
        assert _names(graph.neighbors("gateway", depth=2)) == {"mesh"}
        assert graph.stats().edges == 1
        assert [claim.source_block_ids for claim in graph.corroboration_index().values()] == [(SHARED,)]


def test_a_read_that_needs_no_source_does_not_read_the_corpus(ws: str, monkeypatch) -> None:
    from mind_mem import graph_sources

    monkeypatch.setattr(graph_sources, "admitted_source_ids", lambda *_a: pytest.fail("the corpus was read"))
    assert _tool(ws, "graph_query", entity="never-heard")["neighbors"] == []
