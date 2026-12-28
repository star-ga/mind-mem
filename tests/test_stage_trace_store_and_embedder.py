# Copyright 2026 STARGA, Inc.
"""Which store and which embedder a trace run uses, and what its verbs leave behind.

* The vector that a query carries is the vector of the search, whichever provider the index names.
* A query with no vector counts only when the embedder that answered is one whose files the run fingerprints.
* A workspace whose blocks are in a database is not searched: its copy would read and write the live database.
* The trace of a sealed workspace says what its search says, and no record of a removed copy stays in the home of the user.
* The trace file is for its owner only, and ``trace-diff`` needs no workspace.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from _stage_trace_fixture import _edit_config, diff, keep_env, make, stages, trace

from mind_mem import stage_trace_run
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.mcp.tools import recall as recall_tool
from mind_mem.recall_vector import VectorBackend
from mind_mem.stage_trace import Recorder

pytestmark = pytest.mark.timeout(240)

PROVIDERS = ("ollama", "llama_cpp", "fastembed", "sentence-transformers")


def _one_query(queries: str, tmp: Path, *, vector: bool = True) -> str:
    doc = json.loads(Path(queries).read_text(encoding="utf-8"))
    doc["queries"] = [{k: v for k, v in doc["queries"][0].items() if vector or k != "vector"}]
    path = tmp / "one.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


def _name_provider(ws: str, provider: str) -> None:
    """The index as a build writes it: it names the provider that made its vectors."""
    path = Path(ws) / ".mind-mem-vectors" / "index.json"
    index = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**index, "provider": provider}), encoding="utf-8")


@pytest.mark.parametrize("provider", PROVIDERS)
def test_the_vector_of_a_query_is_used_for_an_index_of_each_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    asked: list[str] = []
    for method in ("embed", "embed_ollama", "embed_llama_cpp", "embed_fastembed"):
        monkeypatch.setattr(VectorBackend, method, lambda self, texts, _name=method: asked.append(_name) or [])
    ws, queries = make(tmp_path / "fx")
    one = _one_query(queries, tmp_path)
    plain = stage_trace_run.run_trace(ws, one)
    _name_provider(ws, provider)
    named = stage_trace_run.run_trace(ws, one)
    assert [(q["status"], q["reason"]) for q in named["queries"]] == [("ok", None)]
    assert asked == [], "a real embedder was asked for the vector that the query carries"
    assert stages(named, "q01") == stages(plain, "q01")
    assert stages(named, "q01")["retrieve.vector"]["count"] > 0


def test_an_index_of_another_model_makes_the_query_unverified(tmp_path: Path) -> None:
    ws, queries = make(tmp_path / "fx")
    _edit_config(ws, lambda r: r.__setitem__("model", "another-model"))
    doc = stage_trace_run.run_trace(ws, _one_query(queries, tmp_path))
    assert [(q["status"], q["reason"]) for q in doc["queries"]] == [("unverified", "leg degraded: vector (index_model_mismatch)")]


def _use_model(ws: str, name: str) -> None:
    """The configuration and the index name the model *name*."""
    _edit_config(ws, lambda r: r.__setitem__("model", name))
    index = Path(ws) / ".mind-mem-vectors" / "index.json"
    index.write_text(json.dumps({**json.loads(index.read_text(encoding="utf-8")), "model": name}), encoding="utf-8")


def _model_folder(folder: Path) -> Path:
    folder.mkdir()
    (folder / "weights.txt").write_text("one weight\n", encoding="utf-8")
    return folder


OWN_METHOD = {
    "ollama": "embed_ollama",
    "llama_cpp": "embed_llama_cpp",
    "fastembed": "embed_fastembed",
    "sentence-transformers": "embed",
}


def _only_answers(monkeypatch: pytest.MonkeyPatch, provider: str, queries: str) -> None:
    """The embedder of *provider* answers with the vector of the first query; each other one fails."""
    vector = json.loads(Path(queries).read_text(encoding="utf-8"))["queries"][0]["vector"]

    def answers(self, texts):  # type: ignore[no-untyped-def]
        return [list(vector) for _ in texts]

    def fails(self, texts):  # type: ignore[no-untyped-def]
        raise RuntimeError("not here")

    for name, method in OWN_METHOD.items():
        monkeypatch.setattr(VectorBackend, method, answers if name == provider else fails)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_query_with_no_vector_counts_by_the_embedder_that_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    ws, queries = make(tmp_path / "fx")
    _use_model(ws, str(_model_folder(Path(ws) / "model")))
    _name_provider(ws, provider)
    _only_answers(monkeypatch, provider, queries)
    (q,) = stage_trace_run.run_trace(ws, _one_query(queries, tmp_path, vector=False))["queries"]
    if provider == "sentence-transformers":
        assert (q["status"], q["reason"]) == ("ok", None)
    else:
        assert q["status"] == "unverified" and f"the query was embedded by {provider}" in q["reason"], q


@pytest.mark.parametrize("named", ["by its whole path", "from the folder of the process"])
def test_an_edited_model_folder_outside_the_workspace_shows_as_differing_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: str
) -> None:
    folder = _model_folder(tmp_path / "model")
    monkeypatch.chdir(tmp_path)
    ws, queries = make(tmp_path / "fx")
    _use_model(ws, str(folder) if named == "by its whole path" else "model")
    _only_answers(monkeypatch, "sentence-transformers", queries)
    one = _one_query(queries, tmp_path, vector=False)
    first = trace(ws, one, tmp_path / "a.json")
    assert [(q["status"], q["reason"]) for q in first["queries"]] == [("ok", None)]
    trace(ws, one, tmp_path / "same.json")
    assert diff(tmp_path / "a.json", tmp_path / "same.json")[0] == 0
    (folder / "weights.txt").write_text("other weight\n", encoding="utf-8")
    trace(ws, one, tmp_path / "b.json")
    assert diff(tmp_path / "a.json", tmp_path / "b.json") == (2, ["unverified: inputs differ: config_sha256"])


def test_a_model_folder_of_the_workspace_that_the_loader_does_not_see_is_only_a_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model library reads a relative name from the folder of the process, not from the workspace."""
    ws, queries = make(tmp_path / "fx")
    _model_folder(Path(ws) / "model")
    _use_model(ws, "model")
    _only_answers(monkeypatch, "sentence-transformers", queries)
    monkeypatch.chdir(tmp_path)
    (q,) = stage_trace_run.run_trace(ws, _one_query(queries, tmp_path, vector=False))["queries"]
    assert q["status"] == "unverified" and "known only by name" in q["reason"], q


def test_another_text_does_not_get_the_vector_of_the_query(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(VectorBackend, "embed", lambda self, texts: [[7.0] for _ in texts])
    backend, recorder = VectorBackend({}), Recorder()
    with stage_trace_run._query_vector({"text": "the query", "vector": [1.0, 0.0]}, recorder):
        assert backend.embed(["the query"]) == backend.embed_ollama(["the query"]) == [[1.0, 0.0]]
        assert recorder.unverified == []
        assert backend.embed(["the text of a block"]) == [[7.0]]
    assert recorder.unverified == ["another text than the query was embedded, by a model that the run does not fingerprint"]
    assert backend.embed(["the query"]) == [[7.0]]


def test_a_workspace_with_its_blocks_in_a_database_is_not_searched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, queries = make(tmp_path / "fx")
    config = Path(ws) / "mind-mem.json"
    store = {"backend": "postgres", "dsn": "postgresql://none@127.0.0.1:1/none"}
    config.write_text(json.dumps({**json.loads(config.read_text(encoding="utf-8")), "block_store": store}), encoding="utf-8")
    searched: list[str] = []
    monkeypatch.setattr(recall_tool, "recall", lambda text, **_: searched.append(text))
    doc = stage_trace_run.run_trace(ws, _one_query(queries, tmp_path))
    assert searched == []
    assert [q["status"] for q in doc["queries"]] == ["unverified"]
    assert "the blocks are in a database (postgres)" in doc["queries"][0]["reason"]


def test_a_sealed_workspace_is_traced_as_its_search_is_and_leaves_no_record_of_its_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mind_mem.block_store_encrypted import encrypt_workspace

    ws, queries = make(tmp_path / "fx")
    one = _one_query(queries, tmp_path)
    records = tmp_path / "records"
    monkeypatch.setenv("MIND_MEM_WORKSPACE_REGISTRY", str(records))
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "a good long passphrase for a test")
    assert encrypt_workspace(ws)["failed"] == 0
    before = sorted(p.name for p in records.iterdir())
    assert before, "the sealed workspace itself has a record"
    sealed = stage_trace_run.run_trace(ws, one)
    assert sorted(p.name for p in records.iterdir()) == before
    text = json.loads(Path(one).read_text(encoding="utf-8"))["queries"][0]
    with use_workspace(ws), stage_trace_run._query_vector(text):
        served = json.loads(recall_tool.recall(text["text"], limit=10, backend="hybrid", scoring_instant="2026-06-01"))
    marker = served["degraded"]  # the text index of a sealed workspace holds nothing, and the search says so
    assert [q["reason"] for q in sealed["queries"]] == [f"leg degraded: {marker['leg']} ({marker['reason']})"]
    assert stages(sealed, "q01")["final"]["ids"] == [r["_id"] for r in served["results"]]


def test_a_trace_that_cannot_be_written_is_said_with_no_traceback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from mind_mem import mm_cli

    ws, queries = make(tmp_path / "fx")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    out = tmp_path / "no-folder" / "t.json"
    assert mm_cli.main(["trace-run", "--queries", _one_query(queries, tmp_path), "--out", str(out)]) == 2
    assert "unverified: the trace cannot be written" in capsys.readouterr().out


@pytest.mark.skipif(os.name != "posix", reason="permission bits")
def test_the_trace_file_is_for_its_owner_only(tmp_path: Path) -> None:
    ws, queries = make(tmp_path / "fx")
    out = tmp_path / "out"
    out.mkdir()
    stage_trace_run.write_trace(stage_trace_run.run_trace(ws, _one_query(queries, tmp_path)), str(out / "t.json"))
    assert [p.name for p in out.iterdir()] == ["t.json"]
    assert stat.S_IMODE((out / "t.json").stat().st_mode) == 0o600


def _mm(cwd: str, *argv: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in keep_env().items() if k != "MIND_MEM_WORKSPACE"}
    argv = (sys.executable, "-m", "mind_mem.mm_cli", *argv)
    return subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)


def test_trace_diff_compares_two_files_in_a_folder_that_nobody_took(tmp_path: Path) -> None:
    """The refusal of such a folder exits 1, which is the word of trace-diff for "they differ"."""
    ws, queries = make(tmp_path / "fx")
    one = _one_query(queries, tmp_path)
    for name in ("a.json", "b.json"):
        stage_trace_run.write_trace(stage_trace_run.run_trace(ws, one), str(tmp_path / name))
    refused = _mm(ws, "trace-run", "--queries", one, "--out", str(tmp_path / "c.json"))
    assert refused.returncode == 1 and "workspace_not_registered" in refused.stderr, refused.stderr
    assert not (tmp_path / "c.json").exists()
    equal = _mm(ws, "trace-diff", str(tmp_path / "a.json"), str(tmp_path / "b.json"))
    assert equal.returncode == 0 and equal.stdout.startswith("equal: 1 queries"), equal.stderr
