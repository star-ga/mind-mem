"""A model may not bring its own code.

The transformers extraction backend loads its tokenizer, configuration and
model with ``trust_remote_code`` off, unless ``extraction.trust_remote_code``
names that model. A stand-in library records the flag at each of the three
calls. A closed scan finds any new ``trust_remote_code=True`` in src.
"""

from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from mind_mem import llm_extractor, model_audit, remote_code

ROOT = Path(__file__).resolve().parents[1]
MODEL = "org/some-model"


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """Stand-in transformers and torch; returns the (call, trust_remote_code) of each load."""
    seen: list[tuple[str, Any]] = []

    class _Tok:
        pad_token = "p"
        eos_token = "e"

        def apply_chat_template(self, *a: Any, **k: Any) -> dict:
            return {"input_ids": _Ids()}

        def decode(self, *a: Any, **k: Any) -> str:
            return "answer"

    class _Ids:
        shape = (1, 3)

    class _Tokens:
        def __init__(self, n: int) -> None:
            self.shape = (n,)

        def __getitem__(self, cut: slice) -> "_Tokens":
            return _Tokens(len(range(self.shape[0])[cut]))

    class _Model:
        device = "cpu"

        def eval(self) -> None:
            pass

        def generate(self, **k: Any) -> list[_Tokens]:
            return [_Tokens(4)]

    def loader(name: str, made: Any) -> Any:
        def from_pretrained(source: str, **kwargs: Any) -> Any:
            seen.append((name, kwargs.get("trust_remote_code", "absent")))
            return made()

        return types.SimpleNamespace(from_pretrained=from_pretrained)

    tf = types.ModuleType("transformers")
    tf.AutoTokenizer = loader("tokenizer", _Tok)  # type: ignore[attr-defined]
    tf.AutoConfig = loader("config", lambda: types.SimpleNamespace())  # type: ignore[attr-defined]
    tf.AutoModelForCausalLM = loader("model", _Model)  # type: ignore[attr-defined]
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
    torch.no_grad = lambda: _Null()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr("mind_mem.causal_lm_loader.normalize_causal_lm_config", lambda c: c)
    monkeypatch.setattr(llm_extractor._transformers_call, "_cache", {}, raising=False)
    return seen


class _Null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *a: Any) -> None:
        return None


def _workspace(tmp_path: Path, extraction: dict | None) -> str:
    tmp_path.mkdir(parents=True, exist_ok=True)
    if extraction is not None:
        (tmp_path / "mind-mem.json").write_text(json.dumps({"extraction": extraction}), encoding="utf-8")
    return str(tmp_path)


def test_by_default_no_load_runs_the_models_own_code(library, tmp_path) -> None:
    assert llm_extractor._query_llm("q", MODEL, "transformers", workspace=_workspace(tmp_path, {})) == "answer"
    assert library == [("tokenizer", False), ("config", False), ("model", False)]


def test_with_no_workspace_the_flag_is_off(library) -> None:
    assert llm_extractor._query_llm("q", MODEL, "transformers") == "answer"
    assert [trust for _call, trust in library] == [False, False, False]


def test_an_operator_names_a_model_that_may_run_its_own_code(library, tmp_path) -> None:
    ws = _workspace(tmp_path, {"trust_remote_code": [MODEL]})
    assert llm_extractor._query_llm("q", MODEL, "transformers", workspace=ws) == "answer"
    assert library == [("tokenizer", True), ("config", True), ("model", True)]


@pytest.mark.parametrize("value", [True, "org/some-model", ["org/other-model"], {"org/some-model": True}])
def test_only_a_list_naming_the_model_turns_it_on(library, tmp_path, value) -> None:
    llm_extractor._query_llm("q", MODEL, "transformers", workspace=_workspace(tmp_path, {"trust_remote_code": value}))
    assert [trust for _call, trust in library] == [False, False, False]


def test_a_model_loaded_with_the_flag_off_is_not_reused_with_it_on(library, tmp_path) -> None:
    llm_extractor._query_llm("q", MODEL, "transformers", workspace=_workspace(tmp_path / "a", {}))
    llm_extractor._query_llm("q", MODEL, "transformers", workspace=_workspace(tmp_path, {"trust_remote_code": [MODEL]}))
    assert [trust for _call, trust in library] == [False, False, False, True, True, True]


def test_the_audit_finding_and_the_default_say_the_same(tmp_path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"trust_remote_code": True}), encoding="utf-8")
    result = model_audit.check_remote_code_hooks(tmp_path)
    assert not result.passed and any(remote_code.RISK in e for e in result.evidence)


def _true_flags(path: Path) -> list[int]:
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.keyword) and node.arg == "trust_remote_code" and getattr(node.value, "value", None) is True:
            found.append(node.lineno)
        if isinstance(node, ast.Dict):
            for key, val in zip(node.keys, node.values):
                if getattr(key, "value", None) == "trust_remote_code" and getattr(val, "value", None) is True:
                    found.append(node.lineno)
    return found


@pytest.mark.parametrize("tree", ["src", "train"])
def test_no_source_turns_the_flag_on(tree) -> None:
    hits = {str(p.relative_to(ROOT)): lines for p in sorted((ROOT / tree).rglob("*.py")) if (lines := _true_flags(p))}
    assert hits == {}, f"trust_remote_code=True is set in: {hits}"


def test_the_scan_finds_a_planted_true(tmp_path) -> None:
    planted = tmp_path / "x.py"
    planted.write_text('f(trust_remote_code=True)\ng(config_kwargs={"trust_remote_code": True})\n', encoding="utf-8")
    assert _true_flags(planted) == [1, 2]
