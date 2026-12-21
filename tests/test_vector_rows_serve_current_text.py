# Copyright 2026 STARGA, Inc.
"""A local vector row is served only with the text its named file holds now.

Each local form of the vector index (the local JSON written by
``VectorBackend.index``, the local JSON written by ``rebuild_index``, and
sqlite-vec) stores an excerpt at build time. After one block is edited and no
vector build runs, no door may serve that block with its index-time text: the
row is bound to the current block of the file it names, or withheld. A fixed
embedder stands in for the model, so nothing is downloaded and no network is
used.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

DEC = "decisions/DECISIONS.md"
OLD = "kestrelvault"
NEW = "harrierroost"
FORMS = ("local index", "local rebuild", "sqlite_vec")


def fixed_embed(texts: list[str]) -> list[list[float]]:
    """A bag of words hashed into 32 dimensions, normalised: equal words give near vectors, with no model."""
    out = []
    for text in texts:
        vec = [0.0] * 32
        for word in re.findall(r"[a-z0-9]+", str(text).lower()):
            vec[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 32] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        out.append([v / norm for v in vec])
    return out


@pytest.fixture(autouse=True)
def _fixed_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.recall_vector import VectorBackend

    for name in ("embed", "_embed_for_provider", "embed_llama_cpp"):
        monkeypatch.setattr(VectorBackend, name, lambda self, texts: fixed_embed(texts))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)  # an earlier test can leave it set to another folder


def _block(block_id: str, statement: str) -> str:
    return f"[{block_id}]\nType: Decision\nStatement: {statement}\nDate: 2026-12-01\nStatus: active\n\n"


def built(tmp_path: Path, form: str, backend: str = "vector") -> str:
    """A workspace whose vector index of *form* was built, then one block edited with no vector build."""
    from mind_mem.init_workspace import init
    from mind_mem.recall_vector import VectorBackend, rebuild_index

    ws = tmp_path / "ws"
    init(str(ws))
    provider = "sqlite_vec" if form == "sqlite_vec" else "local"
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config.setdefault("recall", {}).update({"backend": backend, "provider": provider, "vector_enabled": True})
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    (ws / DEC).write_text(
        _block("D-20261201-001", f"the {OLD} crane plan") + _block("D-20261201-002", "the ospreyledger harbour plan"),
        encoding="utf-8",
    )
    if form == "local rebuild":
        assert rebuild_index(str(ws)) == 2
    else:
        VectorBackend(config["recall"]).index(str(ws))
    text = (ws / DEC).read_text(encoding="utf-8")
    (ws / DEC).write_text(text.replace(f"the {OLD} crane plan", f"the {NEW} crane plan"), encoding="utf-8")
    return str(ws)


def _recall_cfg(ws: str) -> dict:
    return json.loads(Path(ws, "mind-mem.json").read_text(encoding="utf-8"))["recall"]


def door_search(ws: str) -> list[dict]:
    from mind_mem.recall_vector import VectorBackend

    return list(VectorBackend(_recall_cfg(ws)).search(ws, OLD, 5))


def door_search_batch(ws: str) -> list[dict]:
    from mind_mem.recall_vector import search_batch

    return list(search_batch(ws, OLD, 5))


def door_core(ws: str) -> list[dict]:
    from mind_mem._recall_core import recall

    return list(recall(ws, OLD, limit=5))


def door_hybrid(ws: str) -> list[dict]:
    from mind_mem.hybrid_recall import HybridBackend

    return list(HybridBackend(_recall_cfg(ws)).search(OLD, ws, limit=5))


def door_mcp(ws: str) -> list[dict]:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import _recall_impl

    with use_workspace(ws):
        reply = json.loads(_recall_impl(OLD, backend="hybrid"))
    return reply.get("results", []) if isinstance(reply, dict) else reply


def _cli(main, argv: list[str], monkeypatch: pytest.MonkeyPatch) -> list[dict]:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(sys, "argv", argv)
    out = io.StringIO()
    with redirect_stdout(out):
        main()
    text = out.getvalue()
    return json.loads(text[text.index("[") :]) if "[" in text else []


DOORS = {
    "search": door_search,
    "search_batch": door_search_batch,
    "core recall": door_core,
    "hybrid": door_hybrid,
    "mcp recall": door_mcp,
}


def _stale(hits: list[dict]) -> list[str]:
    return [str(h.get("_id")) for h in hits if OLD in json.dumps(h)]


@pytest.mark.xfail(strict=True, reason="a local vector row serves its index-time excerpt (row N vector leg)")
@pytest.mark.parametrize("door", sorted(DOORS))
@pytest.mark.parametrize("form", FORMS)
def test_no_door_serves_the_index_time_text_of_an_edited_block(tmp_path: Path, form: str, door: str) -> None:
    ws = built(tmp_path, form, backend="hybrid" if door in ("hybrid", "mcp recall") else "vector")
    assert _stale(DOORS[door](ws)) == []


@pytest.mark.xfail(strict=True, reason="a local vector row serves its index-time excerpt (row N vector leg)")
@pytest.mark.parametrize("form", FORMS)
def test_the_vector_command_line_serves_no_index_time_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str) -> None:
    from mind_mem.recall_vector import main

    ws = built(tmp_path, form)
    assert _stale(_cli(main, ["recall_vector", "-w", ws, "-q", OLD, "--json"], monkeypatch)) == []


@pytest.mark.xfail(strict=True, reason="a local vector row serves its index-time excerpt (row N vector leg)")
@pytest.mark.parametrize("form", FORMS)
def test_the_recall_command_line_serves_no_index_time_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str) -> None:
    from mind_mem._recall_core import main

    ws = built(tmp_path, form)
    argv = ["recall", "-w", ws, "-q", OLD, "--json", "--backend", "auto"]
    assert _stale(_cli(main, argv, monkeypatch)) == []
