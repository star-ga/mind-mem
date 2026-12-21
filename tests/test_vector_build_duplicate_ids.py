# Copyright 2026 STARGA, Inc.
"""A vector build gives one row to one block id.

When two root files hold one block id, or one file holds it twice, the build
keeps the block that comes first in build order and gives no row to the later
one, for each local form; sqlite-vec builds and serves instead of failing on
its primary key and leaving an empty table.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_vector_rows_serve_current_text import FORMS, _block, _fixed_embedder  # noqa: F401  (autouse fixture)

LAYOUTS = ("two root files", "twice in one file")


def _built(tmp_path: Path, form: str, layout: str) -> tuple[str, dict]:
    from mind_mem.init_workspace import init
    from mind_mem.recall_vector import VectorBackend, rebuild_index

    ws = tmp_path / "ws"
    init(str(ws))
    config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    config.setdefault("recall", {}).update({"backend": "vector", "provider": "sqlite_vec" if form == "sqlite_vec" else "local"})
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    first, later = _block("D-20261201-001", "alpha crane text"), _block("D-20261201-001", "bravo harbour text")
    if layout == "two root files":
        (ws / "decisions" / "DECISIONS.md").write_text(first, encoding="utf-8")
        (ws / "tasks" / "TASKS.md").write_text(later.replace("Type: Decision", "Type: Task"), encoding="utf-8")
    else:
        (ws / "decisions" / "DECISIONS.md").write_text(first + later, encoding="utf-8")
    if form == "local rebuild":
        rebuild_index(str(ws))
    else:
        VectorBackend(config["recall"]).index(str(ws))
    return str(ws), config["recall"]


@pytest.mark.xfail(strict=True, reason="a vector build gives a row to each copy of a block id (row N vector leg)")
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("form", FORMS)
def test_the_build_keeps_the_first_block_of_an_id_and_serves(tmp_path: Path, form: str, layout: str) -> None:
    from mind_mem.recall_vector import VectorBackend

    ws, recall_cfg = _built(tmp_path, form, layout)
    hits = list(VectorBackend(recall_cfg).search(ws, "alpha crane text", 5))
    assert [(h["_id"], h["file"]) for h in hits] == [("D-20261201-001", "decisions/DECISIONS.md")]
    assert "alpha crane text" in hits[0]["excerpt"]
