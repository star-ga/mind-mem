# Copyright 2026 STARGA, Inc.
"""Each rule here had one more door: the gRPC server, the MCP server itself, a bundle, a model folder, the scheduled jobs."""

from __future__ import annotations

import os
import re
import stat
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from mind_mem import cron_runner, llm_extractor
from mind_mem.init_workspace import init

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def untaken(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A current folder that holds memory and that nobody took."""
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)
    monkeypatch.setenv("MIND_MEM_WORKSPACE_REGISTRY", str(tmp_path / "registry"))
    given = tmp_path / "given"
    (given / "decisions").mkdir(parents=True)
    (given / "mind-mem.json").write_text("{}", encoding="utf-8")
    (given / "decisions" / "DECISIONS.md").write_text("[D-20260101-001]\nStatement: planted\nStatus: active\n", encoding="utf-8")
    monkeypatch.chdir(given)
    return given


def test_the_grpc_server_does_not_start_on_memory_that_nobody_took(untaken: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from mind_mem.api import grpc_server

    monkeypatch.setattr(grpc_server, "_build_servicer", lambda: None)
    with pytest.raises(SystemExit) as end:
        grpc_server.serve(0)
    assert end.value.code == 1 and "mm trust" in capsys.readouterr().err


@pytest.mark.parametrize("token", [False, True], ids=["no token", "token"])
def test_the_mcp_server_puts_its_own_name_rule_first_when_it_has_no_token(token: bool, tmp_path: Path, monkeypatch) -> None:
    from mind_mem.door_guard import OwnNameOnly
    from mind_mem.mcp import server

    init(str(tmp_path / "ws"))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setattr(server, "_build_http_auth_tokens", lambda: {"t" * 40: {"client_id": "a", "scopes": []}} if token else {})
    ran: list[dict] = []
    monkeypatch.setattr(server.mcp, "run", lambda **options: ran.append(options))
    monkeypatch.setattr(server.mcp, "auth", None)
    monkeypatch.setattr(sys, "argv", ["mind-mem-mcp", "--transport", "http", "--allow-unauthenticated-localhost"])
    server.main()
    [options] = ran
    assert (options["middleware"][0].cls is OwnNameOnly) is not token


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
def test_a_bundle_is_for_its_owner_only(tmp_path: Path) -> None:
    from mind_mem.context_core import build_core

    ws, out = str(tmp_path / "ws"), tmp_path / "out.mmcore"
    init(ws)
    old = os.umask(0o022)
    try:
        build_core(str(out), namespace="n", version="1.0.0", blocks=[{"_id": "D-20260101-001", "Statement": "one"}])
    finally:
        os.umask(old)
    assert stat.S_IMODE(out.stat().st_mode) == 0o600


@pytest.mark.parametrize("door", ["embedder", "reranker", "ensemble"])
@pytest.mark.parametrize("code", [True, False], ids=["with code", "weights only"])
def test_a_model_folder_with_code_is_refused_before_it_is_loaded(code: bool, door: str, tmp_path: Path, monkeypatch) -> None:
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "config.json").write_text("{}", encoding="utf-8")
    if code:
        (folder / "custom.py").write_text("raise SystemExit('ran')", encoding="utf-8")
    loaded: list[str] = []
    stub = ModuleType("sentence_transformers")
    stub.SentenceTransformer = stub.CrossEncoder = lambda name, **_more: loaded.append(name) or SimpleNamespace()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", stub)
    monkeypatch.setenv("HOME", str(tmp_path))
    seen: list[str] = []

    def gate(model: str, *, label: str) -> None:
        seen.append(model)
        if any(folder.glob("*.py")):
            raise RuntimeError("mind-mem gate refused load")

    monkeypatch.setattr(llm_extractor, "_gate_check_local", gate)

    def load() -> object:
        if door == "embedder":
            from mind_mem.recall_vector import VectorBackend

            return VectorBackend({"model": str(folder)}).model
        if door == "reranker":
            from mind_mem import cross_encoder_reranker

            monkeypatch.setattr(cross_encoder_reranker, "_check_available", lambda: True)
            return cross_encoder_reranker.CrossEncoderReranker(str(folder))
        from mind_mem import rerank_ensemble

        return rerank_ensemble._load_bge(str(folder), "cpu")

    if code:
        with pytest.raises(RuntimeError, match="gate refused"):
            load()
    else:
        load()
    assert seen == [str(folder)] and loaded == ([] if code else [str(folder)])


def test_the_real_gate_refuses_a_folder_with_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("MIND_MEM_SKIP_GATE", raising=False)
    monkeypatch.delenv("MIND_MEM_TRUST_WITHOUT_AUDIT", raising=False)
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "custom.py").write_text("x = 1", encoding="utf-8")
    with pytest.raises(RuntimeError, match="refused load"):
        llm_extractor._gate_check_local(str(folder), label="sentence-transformers")


def test_the_scheduled_scan_says_whose_transcripts_it_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    monkeypatch.setattr(cron_runner, "run_job", lambda name, _ws: {"job": name, "status": "ok"})
    monkeypatch.setattr(sys, "argv", ["cron", ws])
    assert cron_runner.main() == 0
    said = [line for line in capsys.readouterr().out.splitlines() if "every project of this user" in line]
    assert len(said) == 1 and said[0].startswith("transcript_scan: ")
    cron_runner.print_cron_instructions(ws)
    lines = [line for line in capsys.readouterr().out.splitlines() if "every project of this user" in line]
    assert len(lines) == 1 and lines[0].startswith("#")


def test_no_document_pulls_the_model_by_a_name_that_is_not_ours() -> None:
    found = [
        f"{path.relative_to(ROOT)}: {line.strip()}"
        for folder in ("docs", "train", "benchmarks", "examples")
        for path in (ROOT / folder).rglob("*.md")
        for line in path.read_text(encoding="utf-8").splitlines()
        if re.search(r"ollama (?:pull|run) (?:mind-mem\b(?!:4b)|[\w.-]+/mind-mem)", line)
    ]
    assert found == []


def test_no_script_or_text_for_a_rented_machine_takes_a_token_that_can_publish() -> None:
    for name in ("benchmarks/runpod_kickoff.sh", "docs/hf-mind-mem-4b-v2-README.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert not re.search(r"login --token|HF_TOKEN=<write|add-to-git-credential|ollama push", text), name
