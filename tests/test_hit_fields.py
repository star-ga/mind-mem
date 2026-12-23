# Copyright 2026 STARGA, Inc.
"""Which names with an underscore leave a search door: a closed list, in the document too, and the same at every exit."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
FLOOR = {"_namespace_floor_override", "_namespace_floor_none"}
#: Marks of single stages of the ranking. A door may show none of them.
STAGES = {"_validity_demoted", "_temporal_decay", "_session_boost", "_fact_boost", "_retrieval_source", "_fallback", "_kg_hop"}
MARKS = sorted(FLOOR | STAGES)
QUERY = "frost telemetry"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A plain workspace whose namespace floor leaves its two marks on a hit of the scan leg."""
    from mind_mem.init_workspace import init

    root = str(tmp_path / "ws")
    init(root)
    Path(root, "decisions", "DECISIONS.md").write_text(
        "".join(
            f"[D-2026120{n}-001]\nDate: 2026-12-0{n}\nStatus: active\nStatement: Frost telemetry rollout part {n}.\n\n" for n in (1, 2, 3)
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    return root


def _planted(monkeypatch: pytest.MonkeyPatch, module: Any, name: str) -> None:
    """Let *name* of *module*, a leg, give each hit every mark of :data:`MARKS`."""
    real = getattr(module, name)

    def leg(*args: Any, **kwargs: Any) -> Any:
        hits = real(*args, **kwargs)
        for hit in hits:
            hit.update(dict.fromkeys(MARKS, True))
        return hits

    monkeypatch.setattr(module, name, leg)


def _python(ws: str) -> Any:
    from mind_mem.recall import recall

    return recall(ws, QUERY)


def _mcp(tool: str, **kwargs: Any) -> Any:
    def call(ws: str) -> Any:
        from mind_mem import mcp_server

        return json.loads(getattr(mcp_server, tool)(QUERY, **kwargs))["results"]

    return call


def _axis(ws: str) -> Any:
    from mind_mem.axis_recall import recall_with_axis
    from mind_mem.observation_axis import AxisWeights, ObservationAxis

    return recall_with_axis(ws, QUERY, weights=AxisWeights.uniform({ObservationAxis.LEXICAL}))["results"]


DOORS = {
    "python recall": _python,
    "python recall_with_axis": _axis,
    "mcp recall": _mcp("recall"),
    "mcp hybrid_search": _mcp("hybrid_search"),
    "mcp recall_with_axis": _mcp("recall_with_axis", axes="lexical"),
    "mcp prefetch": _mcp("prefetch"),
}


@pytest.mark.parametrize("door", DOORS)
def test_no_mark_of_a_leg_leaves_a_door(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    from mind_mem import _recall_core, recall
    from mind_mem.hit_fields import KEPT

    _planted(monkeypatch, recall, "_engine_recall")
    _planted(monkeypatch, _recall_core, "recall")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    hits = DOORS[door](ws)
    assert hits, "the door finds nothing, so it shows nothing"
    assert all(hit["_id"].startswith("D-202612") and hit["score"] for hit in hits)
    assert {name for hit in hits for name in hit if name.startswith("_")} <= set(KEPT)


@pytest.mark.parametrize(
    "words",
    [
        ["mm_cli", "recall", QUERY],
        ["mm_cli", "recall", QUERY, "--intended-use", "answer"],
        ["mm_cli", "context", QUERY],
        ["recall", "--query", QUERY, "--json"],
        ["recall", "--query", QUERY, "--json", "--limit", "1", "--rerank-debug"],
    ],
    ids=["mm recall", "mm recall --intended-use", "mm context", "mind-mem-recall", "mind-mem-recall --rerank-debug"],
)
def test_no_mark_leaves_a_command(ws: str, words: list[str]) -> None:
    from mind_mem.hit_fields import KEPT

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path), MIND_MEM_WORKSPACE=ws)
    done = subprocess.run(
        [sys.executable, "-m", f"mind_mem.{words[0]}", *words[1:]], capture_output=True, encoding="utf-8", env=env, timeout=120
    )
    assert done.returncode == 0, done.stderr
    names = set(re.findall(r'"(_[a-z_]+)":', done.stdout))
    assert "_id" in names
    assert names <= set(KEPT)
    assert ("_rerank_features" in names) == ("--rerank-debug" in words)


@pytest.mark.parametrize("module", ["sqlite_index", "recall_vector"])
def test_no_mark_leaves_the_command_of_an_index(
    ws: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], module: str
) -> None:
    from mind_mem import recall_vector, search_exits, sqlite_index
    from mind_mem.hit_fields import KEPT

    hit = {"_id": "D-20261201-001", "score": 1.0, "_tier": 2, **dict.fromkeys(MARKS, True)}
    monkeypatch.setattr(sqlite_index, "query_index", lambda *_a, **_k: [dict(hit)])
    monkeypatch.setattr(recall_vector.VectorBackend, "search", lambda *_a, **_k: [dict(hit)])
    monkeypatch.setattr(search_exits, "current_rows", lambda rows, *_a, **_k: rows)
    words = {"sqlite_index": ["query", "-w", ws, "-q", QUERY], "recall_vector": ["-w", ws, "-q", QUERY]}[module]
    monkeypatch.setattr(sys, "argv", [module, *words, "--json"])
    {"sqlite_index": sqlite_index, "recall_vector": recall_vector}[module].main()
    shown = json.loads(capsys.readouterr().out)
    assert shown == [{name: value for name, value in hit.items() if not name.startswith("_") or name in KEPT}]


def test_the_ranking_still_reads_the_floor_marks(ws: str) -> None:
    """The control: the marks go at the exit, not in the leg, whose cut needs them."""
    from mind_mem._recall_core import recall

    assert all(set(hit) >= FLOOR for hit in recall(ws, QUERY))


def test_a_shared_hit_stays_whole_and_the_carrier_is_the_same() -> None:
    from mind_mem.hit_fields import public_hits
    from mind_mem.recall import ServedResults

    held = {"_id": "D-1", "score": 1.0, "_validity_demoted": True}
    served = ServedResults([held, {"_id": "D-2"}])
    served.attestation = {"tag": "x"}
    assert public_hits(served) is served
    assert (served.attestation, list(served)) == ({"tag": "x"}, [{"_id": "D-1", "score": 1.0}, {"_id": "D-2"}])
    assert held["_validity_demoted"] is True


@pytest.mark.parametrize("raw", ["", "no json", "[1]", '{"error": "x"}', '{"results": [{"_id": "D-1"}], "_schema_version": "1.0"}'])
def test_an_answer_with_nothing_to_take_out_is_given_as_it_is(raw: str) -> None:
    from mind_mem.hit_fields import public_envelope

    assert public_envelope(raw) is raw


def test_the_list_is_closed_and_the_document_gives_the_same_names() -> None:
    from mind_mem.hit_fields import KEPT

    assert set(KEPT) == {
        *("_id", "_source", "_source_file", "_source_label", "_axis_score", "_explain", "_rerank_features"),
        *("_graph_hop", "_prefetch", "_tier", "_token_cost"),
    }
    assert all(reason.strip() for reason in KEPT.values())
    text = (ROOT / "docs" / "api-reference.md").read_text(encoding="utf-8")
    table = text.split("### Names with an underscore in a hit", 1)[1].split("\n#", 1)[0]
    assert set(re.findall(r"^\| `(_\w+)` \|", table, re.M)) == set(KEPT)
