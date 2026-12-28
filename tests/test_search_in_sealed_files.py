# Copyright 2026 STARGA, Inc.
"""A search finds the memories of sealed files, serves only what may be served, and writes none of their words down."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.init_workspace import init
from mind_mem.recall import recall
from mind_mem.sqlite_index import build_index
from mind_mem.storage.refusal import StoreRefused

PASSPHRASE = "made for this test only"


def _block(number: int, statement: str, status: str = "active") -> str:
    return (
        f"\n[D-20260101-{number:03d}]\nDate: 2026-01-0{number}\nStatus: {status}\nScope: global\nStatement: {statement}\n"
        "Rationale: made\nSupersedes: none\nTags: none\nSources: none\n"
    )


@pytest.fixture(params=["scan", "sqlite", "hybrid"])
def sealed(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A workspace that was sealed before the first search, with one more decision in a plain file."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    ws = str(tmp_path / "ws")
    init(ws)
    path = Path(ws, "mind-mem.json")
    config: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    config.setdefault("block_store", {})["backend"] = "encrypted"
    config.setdefault("recall", {})["backend"] = request.param
    path.write_text(json.dumps(config), encoding="utf-8")
    with Path(ws, "decisions", "DECISIONS.md").open("a", encoding="utf-8") as handle:
        handle.write(_block(1, "The quartz lamp is repaired in winter.") + _block(2, "The quartz lamp was sold.", "revoked"))
        handle.write(_block(4, "The quartz lamp was never here.", "quarantined"))
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    shutil.copytree(ws, ws + "-plain")
    encrypt_workspace(ws)
    assert Path(ws, "decisions", "DECISIONS.md").read_bytes().startswith(b"MMENC1")
    return ws


def _set(ws: str, section: str, **values: Any) -> None:
    path = Path(ws, "mind-mem.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    config.setdefault(section, {}).update(values)
    path.write_text(json.dumps(config), encoding="utf-8")


def _ids(ws: str, words: str) -> list[str]:
    return [hit["_id"] for hit in recall(ws, words, limit=10)]


def _holds(ws: str, word: bytes) -> list[str]:
    found = []
    for folder, _dirs, names in os.walk(ws):
        found += [os.path.join(folder, name) for name in names if word in Path(folder, name).read_bytes()]
    return found


def test_a_search_finds_a_sealed_memory_and_leaves_no_word_of_it(sealed: str) -> None:
    before = _ids(sealed + "-plain", "quartz lamp")
    assert "D-20260101-001" in before and "D-20260101-004" not in before, "the control: the same files, not sealed"
    assert _ids(sealed, "quartz lamp") == before
    build_index(sealed, incremental=False)
    assert _ids(sealed, "quartz lamp") == before, "also with an index, which holds no word of a sealed file"
    assert _holds(sealed, b"quartz") == []


def test_a_plain_file_beside_the_sealed_ones_is_found_too(sealed: str) -> None:
    Path(sealed, "memory", "INGEST.md").write_text("# made\n" + _block(3, "The granite table is new."), encoding="utf-8")
    build_index(sealed, incremental=False)
    assert _ids(sealed, "granite table") == ["D-20260101-003"]
    assert "D-20260101-001" in _ids(sealed, "quartz lamp")


@pytest.mark.parametrize("passphrase", ["another passphrase", ""])
def test_without_the_right_passphrase_a_search_refuses_and_is_not_empty(
    sealed: str, monkeypatch: pytest.MonkeyPatch, passphrase: str
) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", passphrase)
    with pytest.raises(StoreRefused):
        recall(sealed, "quartz lamp", limit=10)


def test_a_sealed_file_that_somebody_changed_stops_the_search(sealed: str) -> None:
    path = Path(sealed, "decisions", "DECISIONS.md")
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(StoreRefused):
        recall(sealed, "quartz lamp", limit=10)


@pytest.mark.parametrize("door", ["mm", "mcp", "served"])
def test_no_door_of_the_search_writes_the_text_or_the_question_down(
    sealed: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], door: str
) -> None:
    """The question stands beside the ids of its hits, so its words would say what the sealed file holds."""
    monkeypatch.setenv("MIND_MEM_WORKSPACE", sealed)
    question = "quartz lamp"
    if door == "mm":
        from mind_mem import mm_cli

        assert mm_cli.main(["recall", question]) == 0
        answer = capsys.readouterr().out
    elif door == "mcp":
        pytest.importorskip("fastmcp")
        from mind_mem.mcp.tools.recall import recall as tool

        answer = str(tool(question))
    else:
        from mind_mem.http_transport import _handle_query

        answer = json.dumps(_handle_query(sealed, {"query": question})[1])
    assert "D-20260101-001" in answer, "the control: the door serves the memory"
    assert _holds(sealed, b"quartz") == []


def _replaced(ws: str) -> None:
    Path(ws, "decisions", "DECISIONS.md").write_text(_block(7, "The quartz lamp is another one."), encoding="utf-8")


def _deleted(ws: str) -> None:
    Path(ws, "decisions", "DECISIONS.md").unlink()


def _by_hybrid(ws: str) -> Any:
    from mind_mem.hybrid_recall import HybridBackend

    return HybridBackend.from_config({}).search("quartz lamp", ws, limit=5)


def _by_prefetch(ws: str) -> Any:
    from mind_mem._recall_core import prefetch_context

    return prefetch_context(ws, ["quartz lamp", "granite table"], limit=5)


SEARCHES = {"library": lambda ws: recall(ws, "quartz lamp", limit=5), "hybrid": _by_hybrid, "prefetch": _by_prefetch}


@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("change", [_replaced, _deleted, "another passphrase", "no passphrase"])
def test_every_search_refuses_and_gives_no_empty_answer(sealed: str, monkeypatch: pytest.MonkeyPatch, change: Any, search: str) -> None:
    from mind_mem import sealed_list

    monkeypatch.setattr(sealed_list, "READ_WAIT", 0.0)
    assert "D-20260101-001" in [hit["_id"] for hit in SEARCHES[search](sealed)], "the control"
    if callable(change):
        change(sealed)
    else:
        monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", change if change != "no passphrase" else "")
    with pytest.raises(StoreRefused):
        SEARCHES[search](sealed)


def test_a_sealed_file_with_no_passphrase_and_the_plain_backend_is_a_refusal(sealed: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _set(sealed, "block_store", backend="markdown")
    assert "D-20260101-001" in _ids(sealed, "quartz lamp"), "the control: the passphrase alone selects the store"
    build_index(sealed, incremental=False)
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    for search in (SEARCHES["library"], SEARCHES["hybrid"]):
        with pytest.raises(StoreRefused) as caught:
            search(sealed)
        assert caught.value.cause == "passphrase_missing"


def test_a_gone_sealed_file_of_a_namespace_is_a_refusal_for_its_agent(sealed: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import sealed_list
    from mind_mem.encryption import EncryptionManager

    monkeypatch.setattr(sealed_list, "READ_WAIT", 0.0)
    path = Path(sealed, "shared", "decisions", "DECISIONS.md")
    path.parent.mkdir(parents=True)
    path.write_text(_block(5, "The quartz lamp is shared."), encoding="utf-8")
    EncryptionManager(sealed, PASSPHRASE).encrypt_file(str(path))
    assert "D-20260101-005" in [hit["_id"] for hit in recall(sealed, "quartz lamp", limit=5, agent_id="coder")], "the control"
    path.unlink()
    with pytest.raises(StoreRefused):
        recall(sealed, "quartz lamp", limit=5, agent_id="coder")


@pytest.fixture
def derived(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """One entry for each time that a key was derived."""
    from mind_mem import encryption

    real, seen = encryption._derive_pair, []

    def count(passphrase: str, salt: bytes) -> Any:
        seen.append(1)
        return real(passphrase, salt)

    monkeypatch.setattr(encryption, "_derive_pair", count)
    return seen


@pytest.mark.parametrize("door", ["library", "hybrid", "prefetch", "mm", "mcp", "mcp prefetch"])
def test_one_search_derives_the_key_one_time(sealed: str, monkeypatch: pytest.MonkeyPatch, derived: list[int], door: str) -> None:
    monkeypatch.setenv("MIND_MEM_WORKSPACE", sealed)
    if door == "mm":
        from mind_mem import mm_cli

        assert mm_cli.main(["recall", "quartz lamp"]) == 0
    elif door.startswith("mcp"):
        pytest.importorskip("fastmcp")
        from mind_mem.mcp.tools import recall as tools

        answer = str(tools.recall("quartz lamp", backend="hybrid") if door == "mcp" else tools.prefetch("quartz lamp, granite table"))
        assert "D-20260101-001" in answer
    else:
        assert SEARCHES[door](sealed)
    assert len(derived) == 1


def test_the_answer_of_a_sealed_workspace_goes_into_no_shared_cache(sealed: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastmcp")
    from mind_mem import recall_cache
    from mind_mem.mcp.tools.recall import recall as tool

    held: dict[str, str] = {}

    class Shared:
        def get(self, key: str) -> str | None:
            return held.get(key)

        def set(self, key: str, value: str, ttl_seconds: int = 0) -> None:
            held[key] = value

    cache = recall_cache.RecallCache()
    cache._redis = Shared()  # type: ignore[assignment]
    monkeypatch.setattr(recall_cache, "_singleton", cache)
    monkeypatch.setattr("mind_mem.mcp.tools.recall._corpus_stamp", lambda *_a: "one state")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", sealed)
    assert "D-20260101-001" in str(tool("quartz lamp")) and held == {}
    monkeypatch.setenv("MIND_MEM_WORKSPACE", sealed + "-plain")
    _set(sealed + "-plain", "block_store", backend="markdown")
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    assert "D-20260101-001" in str(tool("quartz lamp")) and len(held) == 1, "the control: a plain workspace uses it"


def test_no_text_of_a_sealed_file_goes_to_a_model_that_ranks_or_labels(sealed: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import _recall_core as core

    sent: list[str] = []
    monkeypatch.setattr(core, "llm_rerank", lambda _query, hits, **_more: sent.append("rank") or hits)
    monkeypatch.setattr(core, "_llm_enrich_results", lambda hits, **_more: sent.append("label") or hits)
    monkeypatch.setattr(core, "_HAS_LLM_EXTRACTOR", True)
    for ws in (sealed, sealed + "-plain"):
        _set(ws, "recall", llm_rerank=True, backend="scan")
        assert "D-20260101-001" in _ids(ws, "quartz lamp")
        assert sent == ([] if ws == sealed else ["rank", "label"]), "the plain workspace is the control"


def test_a_build_after_the_seal_leaves_no_old_word_in_the_index(sealed: str) -> None:
    ws = sealed + "-plain"
    build_index(ws, incremental=False)
    folder = os.path.join(ws, ".mind-mem-index")
    assert _holds(folder, b"quartz"), "the control: the index of the plain file"
    encrypt_workspace(ws)
    build_index(ws, incremental=True)
    assert _holds(folder, b"quartz") == []


def test_the_member_of_an_ensemble_that_sends_text_is_left_out(sealed: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import hybrid_recall, rerank_ensemble

    asked: list[bool] = []
    monkeypatch.setattr(rerank_ensemble, "create_ensemble", lambda _config, *, sends_text: asked.append(sends_text))
    backend = hybrid_recall.HybridBackend.from_config({"retrieval": {"reranker_ensemble": {"enabled": True, "rerankers": ["llm"]}}})
    for ws in (sealed, sealed + "-plain"):
        backend._maybe_cross_encoder_rerank("quartz lamp", [{"_id": "D-1", "score": 1.0}], 5, ce_active=True, workspace=ws)
    assert asked == [False, True], "the plain workspace is the control"


def test_an_ensemble_with_no_other_member_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import rerank_ensemble
    from mind_mem.rerank_ensemble import create_ensemble

    monkeypatch.setattr(rerank_ensemble, "_build_llm", lambda _section: object())
    config = {"retrieval": {"reranker_ensemble": {"enabled": True, "rerankers": ["llm"]}}}
    assert create_ensemble(config) is not None, "the control"
    assert create_ensemble(config, sends_text=False) is None


def test_the_server_keeps_no_answer_of_a_sealed_workspace_for_a_later_question(sealed: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastmcp")
    from mind_mem import prefetch
    from mind_mem.mcp.tools import recall as tools

    kept: list[str] = []
    monkeypatch.setattr(type(prefetch.get_cache()), "record", lambda _self, ws, *_a, **_k: kept.append(ws))
    monkeypatch.setattr(tools, "_anticipation_generation_key", lambda *_a: "one state")
    for ws in (sealed, sealed + "-plain"):
        _set(ws, "cache", anticipation={"enabled": True})
        monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
        assert "D-20260101-001" in str(tools.recall("quartz lamp")) and "D-20260101-001" in str(tools.prefetch("quartz lamp"))
    assert set(kept) == {sealed + "-plain"}, "the plain workspace is the control"


def test_a_lost_key_folder_is_no_reason_for_an_answer_with_a_gap(sealed: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _set(sealed, "block_store", backend="markdown")
    assert "D-20260101-001" in _ids(sealed, "quartz lamp"), "the control, and the list of the sealed files is made"
    shutil.rmtree(Path(sealed, ".mind-mem-keys"))
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    with pytest.raises(StoreRefused):
        recall(sealed, "quartz lamp", limit=5)


@pytest.mark.skipif(os.name == "nt", reason="a link needs a right there")
def test_a_workspace_behind_a_link_derives_the_key_one_time_too(sealed: str, monkeypatch: pytest.MonkeyPatch, derived: list[int]) -> None:
    pytest.importorskip("fastmcp")
    from mind_mem.mcp.tools.recall import recall as tool

    link = sealed + "-link"
    os.symlink(sealed, link)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", link)
    assert "D-20260101-001" in str(tool("quartz lamp"))
    assert len(derived) == 1
