"""Both QLoRA scripts train on assistant tokens only, with per-fact weights."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("train/train_qlora.py", "train/qlora_local_3080.py", "train/runpod_full_ft.py")


def _calls(tree: ast.AST) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            names.add(fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", ""))
    return names


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_uses_answer_only_weighted_path(script: str) -> None:
    source = (ROOT / script).read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = _calls(tree)
    assert {"build_features", "first_batch_gate", "answer_only_trainer"} <= calls
    # The full-sequence trainer path is gone.
    assert "SFTTrainer" not in calls and "SFTConfig" not in calls
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert "SFTTrainer" not in imported


@pytest.mark.parametrize("script", SCRIPTS)
def test_no_row_duplication_for_upweighting(script: str) -> None:
    tree = ast.parse((ROOT / script).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            assert not isinstance(node.left, (ast.Name, ast.List)) or not _is_rows(node.left), ast.unparse(node)


def _is_rows(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id in {"addendum", "corpus", "rows", "combined"}


def test_local_script_records_the_addendum_weight_in_a_manifest() -> None:
    source = (ROOT / "train/qlora_local_3080.py").read_text(encoding="utf-8")
    assert "train_weights.json" in source and "ADDENDUM_UPWEIGHT" in source
