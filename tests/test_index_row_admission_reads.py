"""What a search does with the rows of an index when the file behind them changes or cannot be opened.

One search admits the index rows of each source from one live read of the
sources. A status that changes after that read is served by the next search,
which withholds the row. A store that refuses (an encrypted workspace with no
passphrase) makes the search refuse; it never answers with an empty list.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from _sealed_workspace import PASSPHRASE, PLAIN_ID, PLAIN_TOKEN, make_workspace, seal

from mind_mem._recall_core import _refresh_stale_index_sources

INSTANT = "2026-06-02"


def _row(status: str = "active") -> dict[str, str]:
    return {"_id": PLAIN_ID, "status": status, "_source_file": "decisions/DECISIONS.md", "file": "decisions/DECISIONS.md"}


def _refresh(ws: Path) -> list[str]:
    rows = _refresh_stale_index_sources([_row()], str(ws), status_key="status", leg="bm25", allow=frozenset())
    return [r["_id"] for r in rows]


def test_the_next_search_withholds_a_row_whose_status_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    ws = make_workspace(tmp_path, backend="markdown")
    assert _refresh(ws) == [PLAIN_ID]
    path = ws / "decisions" / "DECISIONS.md"
    path.write_text(path.read_text(encoding="utf-8").replace("Status: active", "Status: quarantined"), encoding="utf-8")
    assert _refresh(ws) == []  # the next search reads the file again


def _doors(ws: Path) -> dict[str, dict]:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools import recall as tools

    out = {}
    with use_workspace(str(ws)):
        for backend in ("bm25", "hybrid", "auto"):
            out[f"recall {backend}"] = json.loads(tools.recall(PLAIN_TOKEN, limit=5, backend=backend, scoring_instant=INSTANT))
        out["prefetch"] = json.loads(tools.prefetch(PLAIN_TOKEN, limit=5))
        out["hybrid_search"] = json.loads(tools.hybrid_search(PLAIN_TOKEN, limit=5))
    return out


def test_an_encrypted_workspace_with_no_passphrase_refuses_at_each_recall_door(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.sqlite_index import build_index

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    ws = make_workspace(tmp_path, backend="encrypted")
    seal(ws)
    build_index(str(ws), incremental=False)
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    for door, reply in _doors(ws).items():
        assert reply.get("cause") == "passphrase_missing" and not reply.get("results"), (door, reply)
