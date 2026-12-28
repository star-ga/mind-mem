# Copyright 2026 STARGA, Inc.
"""Honest uses beside the repairs: a saved model folder, a closed home folder, an index of 5.0.6, an apply during a scan."""

from __future__ import annotations

import json
import os
import sqlite3
import struct
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from mind_mem import apply_engine, intel_scan, sqlite_index
from mind_mem.init_workspace import init


def _model(folder: Path) -> Path:
    """The files that SentenceTransformer.save writes, weights in safetensors."""
    (folder / "1_Pooling").mkdir(parents=True)
    (folder / "2_Normalize").mkdir()
    head = json.dumps({"__metadata__": {"format": "pt"}, "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + b"\0\0\0\0")
    mods = [{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"}]
    special = {"unk_token": "[UNK]", "cls_token": "[CLS]"}
    texts = {
        "modules.json": mods,
        "config.json": {"_name_or_path": "nreimers/MiniLM-L6-H384-uncased", "model_type": "bert"},
        "config_sentence_transformers.json": {"__version__": {"sentence_transformers": "3.0.0"}, "prompts": {}},
        "sentence_bert_config.json": {"max_seq_length": 256, "do_lower_case": False},
        "tokenizer_config.json": {**special, "tokenizer_class": "BertTokenizer"},
        "special_tokens_map.json": special,
        "tokenizer.json": {"added_tokens": [{"id": 0, "content": "[PAD]"}], "model": {"vocab": {"[PAD]": 0}}},
        "1_Pooling/config.json": {"word_embedding_dimension": 384},
    }
    for name, value in texts.items():
        (folder / name).write_text(json.dumps(value), encoding="utf-8")
    (folder / "vocab.txt").write_text("[PAD]\n", encoding="utf-8")
    (folder / "README.md").write_text("# a model\n", encoding="utf-8")
    return folder


def _load(folder: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from mind_mem.recall_vector import VectorBackend

    loaded: list[str] = []
    stub = ModuleType("sentence_transformers")
    stub.SentenceTransformer = lambda name, **_more: loaded.append(name) or SimpleNamespace()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", stub)
    monkeypatch.delenv("MIND_MEM_SKIP_GATE", raising=False)
    monkeypatch.delenv("MIND_MEM_TRUST_WITHOUT_AUDIT", raising=False)
    assert VectorBackend({"model": str(folder)}).model is not None
    return loaded


def test_a_saved_embedder_passes_the_real_gate(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MIND_MEM_GATE_REGISTRY", str(tmp_path / "reg" / "gate.json"))
    folder = _model(tmp_path / "model")
    assert _load(folder, monkeypatch) == [str(folder)]


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="POSIX modes, not as root")
def test_a_clean_embedder_loads_where_the_home_folder_cannot_be_written(tmp_path, monkeypatch) -> None:
    shut = tmp_path / "home"
    shut.mkdir(mode=0o500)
    monkeypatch.setenv("HOME", str(shut))
    monkeypatch.delenv("MIND_MEM_GATE_REGISTRY", raising=False)
    folder = _model(tmp_path / "model")
    assert _load(folder, monkeypatch) == [str(folder)]


def _ws(tmp_path: Path) -> str:
    path = str(tmp_path / "ws")
    init(path)
    return path


@pytest.mark.parametrize("released", [False, True], ids=["control", "row that 5.0.6 left"])
def test_a_file_that_went_under_the_release_before_comes_back(released: bool, tmp_path) -> None:
    ws = _ws(tmp_path)
    name = os.path.join(ws, "decisions", "DECISIONS.md")
    with open(name, "a", encoding="utf-8") as handle:
        handle.write("\n[D-20260101-001]\nDate: 2026-01-01\nStatus: active\nStatement: The quokka is chosen.\n\n---\n")
    sqlite_index.build_index(ws)
    db = os.path.join(ws, ".mind-mem-index", "recall.db")
    with sqlite3.connect(db) as conn:
        rows = conn.execute("SELECT * FROM index_meta").fetchall()
    assert rows
    os.rename(name, name + ".aside")
    sqlite_index.build_index(ws)
    if released:  # 5.0.6 removed the blocks and the file_state row, and left these
        with sqlite3.connect(db) as conn:
            conn.executemany(f"INSERT OR REPLACE INTO index_meta VALUES ({','.join('?' * len(rows[0]))})", rows)
    os.rename(name + ".aside", name)
    sqlite_index.build_index(ws)
    assert [str(h.get("_id")) for h in sqlite_index.query_index(ws, "quokka", limit=5)] == ["D-20260101-001"]


@pytest.mark.parametrize("during", [False, True], ids=["control", "during the scan"])
def test_a_scan_keeps_the_time_of_an_apply_that_ran_meanwhile(during: bool, tmp_path, monkeypatch, capsys) -> None:
    ws = _ws(tmp_path)
    real = intel_scan.write_drift

    def then(*args: object) -> object:
        if during:
            apply_engine.update_last_apply_ts(ws)
        return real(*args)

    monkeypatch.setattr(intel_scan, "write_drift", then)
    monkeypatch.setattr(sys, "argv", ["mind-mem-scan", ws])
    if not during:
        apply_engine.update_last_apply_ts(ws)
    with pytest.raises(SystemExit):
        intel_scan.main()
    ok, why = apply_engine.check_no_touch_window(ws)
    assert not ok, f"the pause of ten minutes after an apply is gone: {why}"
