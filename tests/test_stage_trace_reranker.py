# Copyright 2026 STARGA, Inc.
"""What a trace says of the models that put the results in a new order.

* A reranker whose model is a folder is fingerprinted: other files are other inputs.
* A model known only by its name, an ensemble and a model service cannot be fingerprinted, so the query is unverified.
* A reranker that was due and gave no order is named, never passed over in silence.
* A query for which no reranker is due counts as before.
"""

from __future__ import annotations

import json
import sys
import types
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any

import pytest
from _stage_trace_fixture import _edit_config, diff, make, stages, trace

from mind_mem import _recall_core, cross_encoder_reranker, stage_trace_run
from mind_mem._recall_detection import detect_query_type

pytestmark = pytest.mark.timeout(240)

BY_NAME = "reranked by a model known only by its name"
NOT_RUN = "a reranker was due for this query and did not run"
TEMPORAL = "when was the harbour lantern repair"


class _CrossEncoder:
    """A reranker with no weights: the score of a text is its length. The name ``no-such-model`` does not load."""

    def __init__(self, model: str, device: str = "cpu") -> None:
        if model == "no-such-model":
            raise OSError("not a model")

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 32) -> list[float]:
        return [float(len(text)) for _query, text in pairs]


@pytest.fixture
def installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reranker package is there, and nothing is loaded yet."""
    module: Any = types.ModuleType("sentence_transformers")
    module.__spec__ = ModuleSpec("sentence_transformers", None)
    module.CrossEncoder = _CrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setattr(cross_encoder_reranker, "_CE_AVAILABLE", True)
    monkeypatch.setattr(cross_encoder_reranker, "_CE_MODELS", {})
    monkeypatch.setenv("MIND_MEM_SKIP_GATE", "1")  # the folder of the test holds no checkpoint to audit


@pytest.fixture
def absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cross_encoder_reranker, "_CE_AVAILABLE", False)


def _fixture(tmp: Path, cross_encoder: dict[str, Any], *, text: str | None = None, lexical: str = "fts5") -> tuple[str, str]:
    ws, queries = make(tmp / "fx", lexical)
    _edit_config(ws, lambda r: r.__setitem__("cross_encoder", cross_encoder))
    doc = json.loads(Path(queries).read_text(encoding="utf-8"))
    doc["queries"] = [{**doc["queries"][0], **({"text": text} if text else {})}]
    path = tmp / "one.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return ws, str(path)


def _verdict(ws: str, queries: str) -> tuple[str, str]:
    (q,) = stage_trace_run.run_trace(ws, queries)["queries"]
    return q["status"], q["reason"] or ""


def _on(model: str | None = None) -> dict[str, Any]:
    return {"enabled": True, **({"model": model} if model else {})}


def _model_folder(folder: Path) -> Path:
    folder.mkdir(parents=True)
    (folder / "weights.txt").write_text("one weight\n", encoding="utf-8")
    return folder


@pytest.mark.parametrize("model", [None, "a-reranker", "b-reranker"])
def test_a_reranker_known_only_by_name_makes_the_query_unverified(tmp_path: Path, installed: None, model: str | None) -> None:
    status, reason = _verdict(*_fixture(tmp_path, _on(model)))
    assert status == "unverified" and BY_NAME in reason, reason


def test_a_reranker_that_starts_by_itself_counts_the_same(tmp_path: Path, installed: None) -> None:
    assert detect_query_type(TEMPORAL) in ("multi-hop", "temporal")
    status, reason = _verdict(*_fixture(tmp_path, {}, text=TEMPORAL))
    assert status == "unverified" and BY_NAME in reason, reason


@pytest.mark.parametrize("named", ["by its whole path", "from the folder of the process"])
def test_a_reranker_in_a_folder_is_fingerprinted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, installed: None, named: str) -> None:
    folder = _model_folder(tmp_path / "models" / "reranker")
    if named == "from the folder of the process":
        monkeypatch.chdir(tmp_path / "models")
    ws, queries = _fixture(tmp_path, _on(str(folder) if named == "by its whole path" else "reranker"))
    first = trace(ws, queries, tmp_path / "a.json")
    assert [(q["status"], q["reason"]) for q in first["queries"]] == [("ok", None)]
    assert stages(first, "q01")["rerank"]["scores"] != stages(first, "q01")["fuse"]["scores"], "the reranker did not run"
    trace(ws, queries, tmp_path / "same.json")
    assert diff(tmp_path / "a.json", tmp_path / "same.json")[0] == 0
    (folder / "weights.txt").write_text("other weight\n", encoding="utf-8")
    trace(ws, queries, tmp_path / "b.json")
    assert diff(tmp_path / "a.json", tmp_path / "b.json") == (2, ["unverified: inputs differ: config_sha256"])


def test_a_reranker_folder_in_the_workspace_is_part_of_the_corpus(tmp_path: Path, installed: None) -> None:
    ws, queries = _fixture(tmp_path, {})
    folder = _model_folder(Path(ws) / "reranker")
    _edit_config(ws, lambda r: r.__setitem__("cross_encoder", _on(str(folder))))
    first = trace(ws, queries, tmp_path / "a.json")
    assert [q["status"] for q in first["queries"]] == ["ok"], first["queries"]
    assert first["inputs"]["config_sha256"] == stage_trace_run._sha256_bytes((Path(ws) / "mind-mem.json").read_bytes())
    (folder / "weights.txt").write_text("other weight\n", encoding="utf-8")
    trace(ws, queries, tmp_path / "b.json")
    assert diff(tmp_path / "a.json", tmp_path / "b.json") == (2, ["unverified: inputs differ: corpus_sha256"])


def test_a_reranker_that_is_on_and_not_installed_is_named(tmp_path: Path, absent: None) -> None:
    assert _verdict(*_fixture(tmp_path, _on("a-reranker"))) == ("unverified", NOT_RUN)


@pytest.mark.parametrize("config", [_on("no-such-model"), {"model": "no-such-model"}], ids=["on", "by itself"])
def test_a_reranker_that_does_not_load_is_named(tmp_path: Path, installed: None, config: dict[str, Any]) -> None:
    assert _verdict(*_fixture(tmp_path, config, text=TEMPORAL)) == ("unverified", NOT_RUN)


def test_a_reranker_ensemble_makes_the_query_unverified(tmp_path: Path, installed: None) -> None:
    folder = _model_folder(tmp_path / "reranker")
    ws, queries = _fixture(tmp_path, _on(str(folder)))
    _edit_config(ws, lambda r: r["retrieval"].__setitem__("reranker_ensemble", {"enabled": True, "rerankers": ["cross_encoder"]}))
    status, reason = _verdict(ws, queries)
    assert status == "unverified" and "a reranker ensemble is on" in reason, reason


@pytest.mark.parametrize(("lexical", "asked"), [("scan", True), ("fts5", False)])
def test_a_model_service_that_reranks_the_text_leg_makes_the_query_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lexical: str, asked: bool
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(_recall_core, "llm_rerank", lambda query, hits, **_: calls.append(query) or hits)
    ws, queries = _fixture(tmp_path, {"enabled": False, "auto_enable": False}, lexical=lexical)
    _edit_config(ws, lambda r: r.__setitem__("llm_rerank", True))
    status, reason = _verdict(ws, queries)
    assert bool(calls) is asked
    if asked:
        assert status == "unverified" and "reranked by a model service" in reason, reason
    else:
        assert (status, reason) == ("ok", "")


def test_a_query_for_which_no_reranker_is_due_counts(tmp_path: Path, installed: None) -> None:
    assert _verdict(*_fixture(tmp_path, {"model": "a-reranker"})) == ("ok", "")


def test_a_reranker_folder_with_no_package_is_named(tmp_path: Path, absent: None) -> None:
    config = {"model": str(_model_folder(tmp_path / "models" / "reranker"))}
    status, reason = _verdict(*_fixture(tmp_path, config, text=TEMPORAL))
    assert status == "unverified" and "the package of the reranker is absent" in reason, reason


def test_a_reranker_that_would_start_by_itself_and_is_not_installed_changes_nothing(tmp_path: Path, absent: None) -> None:
    assert _verdict(*_fixture(tmp_path, {}, text=TEMPORAL)) == ("ok", "")
