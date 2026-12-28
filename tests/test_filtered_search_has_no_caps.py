# Copyright 2026 STARGA, Inc.
"""The per-type and per-source caps cut no match of a search that has a filter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mind_mem.hybrid_recall import HybridBackend
from mind_mem.init_workspace import init
from mind_mem.recall import recall
from mind_mem.recall_vector import VectorBackend

WORDS = ("harbor", "meadow", "violin", "granite", "lantern", "orchid", "falcon", "pepper")
IDS = {f"D-20260301-{n:03d}" for n in range(1, len(WORDS) + 1)}
DEDUP = {"enabled": True, "type_cap": 3, "source_cap": 5}


def _embed(_self: Any, texts: list[str]) -> list[list[float]]:
    return [[1.0, len(t) % 97 / 1000, 0.0, 0.0] for t in texts]


def _workspace(tmp_path: Path, recall_config: dict[str, Any]) -> str:
    root = str(tmp_path / "ws")
    init(root)
    text = "".join(
        f"[D-20260301-{n:03d}]\nDate: 2026-03-01\nStatus: active\nStatement: zebra {word} {word}side {word}ward\n\n"
        for n, word in enumerate(WORDS, 1)
    )
    Path(root, "decisions/DECISIONS.md").write_text(text, encoding="utf-8")
    path = Path(root, "mind-mem.json")
    config = {**json.loads(path.read_text(encoding="utf-8")), "recall": {**recall_config, "knee_cutoff": False, "dedup": DEDUP}}
    path.write_text(json.dumps(config), encoding="utf-8")
    return root


def _ids(hits: list[dict[str, Any]]) -> set[str]:
    return {h["_id"] for h in hits}


@pytest.mark.parametrize(
    "filters",
    ({"since": "2026-01-01"}, {"until": "2026-12-31"}, {"lifecycle": "durable"}),
    ids=("since", "until", "lifecycle"),
)
def test_a_filtered_scan_gives_each_match(tmp_path: Path, filters: dict[str, str]) -> None:
    root = _workspace(tmp_path, {"backend": "scan"})
    assert len(recall(root, "zebra", limit=20)) == 3  # the caps of a search with no filter stay
    assert _ids(recall(root, "zebra", limit=20, **filters)) == IDS


def test_a_filtered_hybrid_search_gives_each_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = {"vector_enabled": True, "provider": "local", "index_path": ".mind-mem-vectors", "model": "stub", "dimension": 4}
    for name in ("embed", "_embed_for_provider"):
        monkeypatch.setattr(VectorBackend, name, _embed)
    root = _workspace(tmp_path, config)
    backend = HybridBackend({**config, "dedup": DEDUP, "knee_cutoff": False})
    VectorBackend(config).index(root)
    assert len(backend.search("zebra", root, limit=20)) == 3
    assert _ids(backend.search("zebra", root, limit=20, since="2026-01-01")) == IDS
