"""A query on a workspace with sealed files is served by the scan leg.

The index holds nothing from a sealed file, so an index with a sealed count
above zero does not serve the query: the indexed leg, and the lexical leg of
hybrid, hand the whole query to the scan leg, which reads sealed files
through the store's decrypt path. The reply names the leg that served and
carries one fixed sentence with the count. With no passphrase the reply is
the scan leg's refusal, never an empty or plain-only reply.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from _sealed_workspace import PASSPHRASE, PLAIN_ID, PLAIN_TOKEN, SEALED_ID, SEALED_TOKEN, make_workspace, seal, unseal

from mind_mem.block_create import BlockStoreError
from mind_mem.recall import recall
from mind_mem.sealed_index import SCAN_SERVED, leg_not_covered
from mind_mem.sqlite_index import build_index, query_index

INSTANT = "2026-06-02"


def door(ws: Path, query: str, backend: str) -> dict:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools import recall as recall_tool

    with use_workspace(str(ws)):
        return json.loads(recall_tool.recall(query, limit=5, backend=backend, scoring_instant=INSTANT))


def ids(envelope: dict) -> list[str]:
    return [r.get("_id") for r in envelope.get("results", [])]


@pytest.fixture
def sealed_ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    ws = make_workspace(tmp_path)
    seal(ws)
    build_index(str(ws), incremental=False)
    return ws


def test_the_sentences_are_the_fixed_text() -> None:
    assert SCAN_SERVED.format(n=2) == (
        "2 sealed corpus files are not in the index. The scan leg served this query through the decrypt path of the store."
    )
    assert leg_not_covered("vector", 3) == "The vector leg does not cover 3 sealed corpus files."


def test_the_indexed_leg_hands_the_query_to_the_scan_leg(sealed_ws: Path) -> None:
    envelope = door(sealed_ws, SEALED_TOKEN, "bm25")
    assert SEALED_ID in ids(envelope)
    assert envelope["backend"] == "scan"
    assert SCAN_SERVED.format(n=1) in envelope["warnings"]


def test_the_indexed_leg_still_finds_plain_blocks(sealed_ws: Path) -> None:
    envelope = door(sealed_ws, PLAIN_TOKEN, "bm25")
    assert PLAIN_ID in ids(envelope)
    assert envelope["backend"] == "scan"


def test_the_lexical_leg_of_hybrid_hands_the_query_to_the_scan_leg(sealed_ws: Path) -> None:
    envelope = door(sealed_ws, SEALED_TOKEN, "hybrid")
    assert SEALED_ID in ids(envelope)
    assert envelope["backend"] == "hybrid"
    assert SCAN_SERVED.format(n=1) in envelope["warnings"]
    assert leg_not_covered("vector", 1) in envelope["warnings"]


def test_a_library_caller_of_query_index_gets_the_scan_leg(sealed_ws: Path) -> None:
    assert SEALED_ID in [r.get("_id") for r in query_index(str(sealed_ws), SEALED_TOKEN, limit=5, scoring_instant=INSTANT)]


@pytest.mark.parametrize("backend", ["bm25", "hybrid"])
def test_no_passphrase_gives_the_refusal(sealed_ws: Path, monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    envelope = door(sealed_ws, PLAIN_TOKEN, backend)  # the refusal body of a store that cannot start
    assert envelope.get("cause") == "passphrase_missing" and ids(envelope) == []


def test_the_way_back_serves_from_the_index_again(sealed_ws: Path) -> None:
    unseal(sealed_ws)
    build_index(str(sealed_ws), incremental=True)
    envelope = door(sealed_ws, SEALED_TOKEN, "bm25")
    assert SEALED_ID in ids(envelope)
    assert envelope["backend"] == "sqlite"
    assert not any("sealed corpus files" in w for w in envelope.get("warnings", []))


@pytest.mark.parametrize("indexed", [True, False])
@pytest.mark.parametrize("passphrase", [True, False])
def test_a_sealed_file_under_the_markdown_backend_is_the_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, indexed: bool, passphrase: bool
) -> None:
    # The markdown backend has no decrypt path, so its reader refuses a sealed file: never an empty reply, never the
    # plain-file hits alone. A passphrase alone selects the encrypted store, which reads the sealed file.
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    ws = make_workspace(tmp_path, backend="markdown")
    seal(ws)
    if not passphrase:
        monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    if indexed:
        build_index(str(ws), incremental=False)
    for backend in ("bm25", "hybrid"):
        if passphrase:
            assert SEALED_ID in ids(door(ws, SEALED_TOKEN, backend))
        else:  # the refusal body of the door, never an empty reply
            envelope = door(ws, PLAIN_TOKEN, backend)
            assert envelope.get("cause") == "passphrase_missing" and ids(envelope) == []
    if not passphrase:
        with pytest.raises(BlockStoreError, match="sealed corpus file"):  # a library caller gets the store's error
            recall(str(ws), PLAIN_TOKEN, limit=5, scoring_instant=INSTANT)
