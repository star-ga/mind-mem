"""Each recall door refuses a sealed file it cannot open; none answers with an empty result.

On a Markdown store with no passphrase, a sealed corpus file cannot be read.
The recall itself refuses with ``passphrase_missing``. The prefetch caught that
refusal in a broad handler and answered with no hit and no error, so a reader
took a refusal for "nothing found". Each door that runs a recall now passes the
refusal on. (``find_similar`` reads the co-occurrence counts and no corpus file,
so it has nothing to refuse.)
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from _sealed_workspace import PASSPHRASE, PLAIN_TOKEN, make_workspace, seal

from mind_mem.block_create import BlockStoreError


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    root = make_workspace(tmp_path, backend="markdown")
    seal(root)
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    return root


def _tool(ws: Path, call: Callable[[], str]) -> dict:
    from mind_mem.mcp.infra.workspace import use_workspace

    with use_workspace(str(ws)):
        return json.loads(call())


def _doors() -> dict[str, Callable[[], str]]:
    from mind_mem.mcp.tools import recall as tools

    return {
        "prefetch": lambda: tools.prefetch(PLAIN_TOKEN, limit=5),
        "hybrid_search": lambda: tools.hybrid_search(PLAIN_TOKEN, limit=5),
        "recall_with_axis": lambda: tools.recall_with_axis(PLAIN_TOKEN, limit=5),
        "pack_recall_budget": lambda: tools.pack_recall_budget(PLAIN_TOKEN),
    }


@pytest.mark.parametrize("door", sorted(_doors()))
def test_each_mcp_recall_door_refuses_and_gives_no_result(ws: Path, door: str) -> None:
    reply = _tool(ws, _doors()[door])
    assert reply.get("cause") == "passphrase_missing", (door, reply)
    assert not reply.get("results") and not reply.get("blocks") and not reply.get("hits"), (door, reply)


def test_the_core_prefetch_passes_the_refusal_on(ws: Path) -> None:
    from mind_mem._recall_core import prefetch_context

    with pytest.raises(BlockStoreError, match="sealed corpus file"):
        prefetch_context(str(ws), [PLAIN_TOKEN], limit=5)
