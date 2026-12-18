# Copyright 2026 STARGA, Inc.
"""The guards of the five hybrid rows of ``NO_ENTRY_PATH``, measured on and off from MCP ``recall`` (a stdio caller).

FUSED: ``HybridBackend._search`` loads the corpus (``_load_corpus_if_needed``)
and prefetches entity blocks (``entity_prefetch._load_entity_blocks``) only on
its fused path, which runs when ``recall.vector_enabled`` is set (and the vector
extra imports); the gates of the legs then auto-enable on a query that names an
entity. The sweep's template has no vector leg, so the sweep does not reach them.

OWN READ: the search passes the shared corpus to ``_maybe_graph_expand``,
``_maybe_kg_expand`` and, through ``_maybe_entity_prefetch``,
``prefetch_entity_blocks``; each reads the corpus by itself only when it gets
none, which is when the shared load failed with an error that is not a refusal.
The caller search pins that each call passes the shared corpus. The guard is an
injected load error.

With each guard on, the row is reached on the plain twin; with it off, it is
not. With each guard on, recall refuses each cause case and touches nothing.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import shutil
from pathlib import Path

import pytest
from _f6_entries import mcp_tools
from _f6_lists import NO_ENTRY_PATH
from _f6_sites import NAMESPACE_FILE, QUERY, TOKEN, build
from _f6_sweep import cause_code, copy, no_leak, pinned, refusal_of, snapshot
from test_encrypted_start_entry_sweep import _rows_of
from test_encrypted_start_no_entry_guards import _as_unbound
from test_encrypted_start_refuses_doors import CASES, GOOD

import mind_mem
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import EncryptionManager

FUSED = ("hybrid_recall.py:_load_corpus_if_needed", "entity_prefetch.py:_load_entity_blocks")
OWN = ("hybrid_recall.py:_maybe_graph_expand", "hybrid_recall.py:_maybe_kg_expand", "entity_prefetch.py:prefetch_entity_blocks")
#: The legs whose call hands each one the shared corpus, and the function that calls each.
CALLS = {"_maybe_graph_expand": "_search", "_maybe_kg_expand": "_search", "_maybe_entity_prefetch": "_search"}
SRC = Path(mind_mem.__file__).resolve().parent


def _config(ws: str, *, vector: bool) -> None:
    """The three gates on and the graph file that the KG leg needs; *vector* sets the fused path."""
    path = os.path.join(ws, "mind-mem.json")
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    recall = cfg.setdefault("recall", {})
    recall["vector_enabled"] = vector
    recall["retrieval"] = {name: {"enabled": True} for name in ("multi_hop", "kg_fusion", "entity_prefetch")}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    from mind_mem.knowledge_graph import default_db_path

    db = default_db_path(ws)
    os.makedirs(os.path.dirname(db), exist_ok=True)
    open(db, "ab").close()


@pytest.fixture(scope="module")
def templates(tmp_path_factory):
    """(mode, vector) -> a template whose plain twin has the config and whose sealed copy is sealed after it."""
    bases: dict[str, dict[str, str]] = {}
    made: dict[tuple[str, bool], dict[str, str]] = {}

    def get(mode: str, vector: bool = True) -> dict[str, str]:
        if mode not in bases:
            bases[mode] = build(str(tmp_path_factory.mktemp(f"f6-hyb-{mode}")), mode)
        if (mode, vector) not in made:
            root = tmp_path_factory.mktemp("f6-hyb-cfg")
            plain, ws = str(root / "plain"), str(root / "ws")
            shutil.copytree(bases[mode]["plain"], plain, symlinks=True)
            _config(plain, vector=vector)
            shutil.copytree(plain, ws, symlinks=True)
            with pytest.MonkeyPatch.context() as mp:
                mp.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
                assert encrypt_workspace(ws)["failed"] == 0
                EncryptionManager(ws, GOOD).encrypt_file(os.path.join(ws, NAMESPACE_FILE))
            made[(mode, vector)] = {"ws": ws, "plain": plain, "staged": bases[mode]["staged"], "mode": mode}
        return made[(mode, vector)]

    return get


def _load_fails(mp: pytest.MonkeyPatch) -> None:
    """The OWN READ guard: the shared load of the search fails with an error that is not a refusal."""

    def fail(*_a, **_k):
        raise RuntimeError("injected failure of the shared corpus load")

    mp.setattr("mind_mem.hybrid_recall.admit_corpus", fail)


def _recall(ws: str) -> tuple[str, dict]:
    """MCP ``recall`` as a stdio (unbound) caller, whose view is the whole workspace: the legs get hits to expand."""
    import mind_mem.mcp.infra.rate_limit as rate_limit

    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    with pinned(ws) as seen, _as_unbound(ws), contextlib.redirect_stdout(io.StringIO()):
        try:
            answer = str(mcp_tools()["recall"](query=QUERY))
        except Exception as exc:  # noqa: BLE001 - recorded, then judged
            answer = f"EXC {type(exc).__name__}: {exc}"
    return answer, seen


def test_each_row_is_listed_with_this_guard() -> None:
    for row in (*FUSED, *OWN):
        assert "test_encrypted_start_hybrid_guards" in NO_ENTRY_PATH[row][1], row


def test_caller_search_each_leg_gets_the_shared_corpus_of_the_search() -> None:
    """Each call of a leg passes ``corpus=corpus``, and in ``_search`` that name comes from ``_load_corpus_if_needed``."""
    found: dict[str, list[tuple[str, str]]] = {}
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
            for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call)):
                name = getattr(call.func, "attr", getattr(call.func, "id", ""))
                if name in CALLS or name == "prefetch_entity_blocks":
                    corpus = next((ast.unparse(k.value) for k in call.keywords if k.arg == "corpus"), "")
                    found.setdefault(name, []).append((fn.name, corpus))
    assert {n: c for n, c in found.items() if n in CALLS} == {n: [(caller, "corpus")] for n, caller in CALLS.items()}, found
    assert found["prefetch_entity_blocks"] == [("_maybe_entity_prefetch", "corpus")], found
    tree = ast.parse((SRC / "hybrid_recall.py").read_text(encoding="utf-8"))
    search = next(n for n in ast.walk(tree) if getattr(n, "name", "") == "_search")
    loads = [ast.unparse(a.value) for a in ast.walk(search) if isinstance(a, ast.Assign) and ast.unparse(a.targets[0]) == "corpus"]
    assert loads == ["self._load_corpus_if_needed(query, workspace)"], loads


@pytest.mark.parametrize("row", FUSED)
def test_with_the_vector_leg_the_fused_row_is_reached_and_without_it_not(templates, tmp_path, monkeypatch, row) -> None:
    for on in (True, False):
        (tmp_path / str(on)).mkdir()
        ws = copy(templates("backend", on), "unsealed", tmp_path / str(on), monkeypatch, None)
        answer, seen = _recall(ws)
        assert (row in _rows_of(seen)) is on, f"{row} with the vector leg {'on' if on else 'off'} -> {answer[:300]}"


@pytest.mark.parametrize("row", OWN)
def test_with_the_load_failure_the_own_read_row_is_reached_and_without_it_not(templates, tmp_path, monkeypatch, row) -> None:
    for on in (True, False):
        (tmp_path / str(on)).mkdir()
        ws = copy(templates("backend"), "unsealed", tmp_path / str(on), monkeypatch, None)
        with pytest.MonkeyPatch.context() as mp:
            if on:
                _load_fails(mp)
            answer, seen = _recall(ws)
        assert (row in _rows_of(seen)) is on, f"{row} with the load failure {'on' if on else 'off'} -> {answer[:300]}"


@pytest.mark.parametrize("guard", ["fused", "own-read"])
@pytest.mark.parametrize("state", ["sealed", "unsealed"])
@pytest.mark.parametrize("case", CASES)
def test_with_each_guard_on_recall_refuses_each_case_and_touches_nothing(templates, tmp_path, monkeypatch, case, state, guard) -> None:
    template = templates(case.split(":")[0])
    ws = copy(template, state, tmp_path, monkeypatch, case)
    if guard == "own-read":
        _load_fails(monkeypatch)
    before = snapshot(ws)
    answer, seen = _recall(ws)
    assert seen["opens"] == [], f"recall opened {sorted({f for _p, f in seen['opens']})[:5]} -> {answer[:300]}"
    assert snapshot(ws) == before and no_leak(answer, ws, TOKEN) is None
    assert refusal_of("mcp", answer, cause_code(case), ws) is None, answer[:400]
