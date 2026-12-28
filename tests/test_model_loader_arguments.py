# Copyright 2026 STARGA, Inc.
"""The in-process model loader takes weights and settings from a model, and code only from the installed packages."""

from __future__ import annotations

import ast
import pathlib
import sys
import types

import pytest

from mind_mem import llm_extractor

ROOT = pathlib.Path(__file__).resolve().parent.parent
HUB_NAME = "example-org/example-model"


class _Recorder:
    """The three loaders of ``transformers``: each call keeps its options, and the model call ends the test."""

    def __init__(self) -> None:
        self.calls: dict[str, dict] = {}

    def loader(self, name: str, result: object) -> type:
        calls = self.calls

        class Loader:
            @staticmethod
            def from_pretrained(source: str, **options: object) -> object:
                calls[name] = {"source": source, **options}
                return result

        return Loader


@pytest.fixture
def loaders(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    recorder = _Recorder()
    model = types.SimpleNamespace(eval=lambda: (_ for _ in ()).throw(RuntimeError("the load is done")))
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = recorder.loader("tokenizer", types.SimpleNamespace(pad_token="p", eos_token="e"))
    transformers.AutoConfig = recorder.loader("config", types.SimpleNamespace(model_type="gpt2"))
    transformers.AutoModelForCausalLM = recorder.loader("model", model)
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16"
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(llm_extractor._transformers_call, "_cache", {}, raising=False)
    monkeypatch.delenv("MIND_MEM_TRUST_WITHOUT_AUDIT", raising=False)
    monkeypatch.delenv("MIND_MEM_SKIP_GATE", raising=False)
    return recorder


def _load(source: str, recorder: _Recorder) -> dict[str, object]:
    with pytest.raises(RuntimeError, match="the load is done"):
        llm_extractor._transformers_call("a prompt", source)
    assert set(recorder.calls) == {"tokenizer", "config", "model"}
    return {name: call.get("trust_remote_code", False) for name, call in recorder.calls.items()}


NO_CODE = {"tokenizer": False, "config": False, "model": False}


@pytest.mark.parametrize("variable", ["", "MIND_MEM_TRUST_WITHOUT_AUDIT", "MIND_MEM_SKIP_GATE"])
def test_a_hub_name_loads_no_code_of_the_model(loaders: _Recorder, monkeypatch: pytest.MonkeyPatch, variable: str) -> None:
    if variable:
        monkeypatch.setenv(variable, "1")
    assert _load(HUB_NAME, loaders) == NO_CODE


def test_a_local_folder_loads_no_code_of_the_model(loaders: _Recorder, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    monkeypatch.setattr(llm_extractor, "_gate_check_local", lambda *a, **k: None)
    assert _load(str(tmp_path), loaders) == NO_CODE


def test_the_audited_override_of_the_operator_still_covers_a_local_folder(
    loaders: _Recorder, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The override is a variable of the operator, the gate writes it to its ledger, and the folder is on this disk."""
    monkeypatch.setattr(llm_extractor, "_gate_check_local", lambda *a, **k: None)
    monkeypatch.setenv("MIND_MEM_TRUST_WITHOUT_AUDIT", "1")
    assert set(_load(str(tmp_path), loaders).values()) == {True}


def _switched_on(tree: ast.AST) -> list[int]:
    """The lines that give ``trust_remote_code`` the constant ``True``, as an argument or as a key of a dict."""
    lines = [n.value.lineno for n in ast.walk(tree) if isinstance(n, ast.keyword) and n.arg == "trust_remote_code" and _is_true(n.value)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            pairs = zip(node.keys, node.values, strict=True)
            lines += [v.lineno for k, v in pairs if isinstance(k, ast.Constant) and k.value == "trust_remote_code" and _is_true(v)]
    return lines


def _is_true(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def test_no_loader_of_the_repository_switches_the_code_of_a_model_on() -> None:
    assert _switched_on(ast.parse("f(trust_remote_code=True)\ng({'trust_remote_code': True})")) == [1, 2]
    found, seen = {}, 0
    for folder in ("src", "train", "benchmarks", "scripts"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            seen += 1
            if lines := _switched_on(ast.parse(path.read_text(encoding="utf-8"))):
                found[path.relative_to(ROOT).as_posix()] = lines
    assert seen > 100
    assert found == {}
