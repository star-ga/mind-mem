"""The RunPod release file list lives in its own module, unchanged by the move."""

from __future__ import annotations

import ast
from pathlib import Path

from train import runpod_deploy, runpod_release_files

ROOT = Path(__file__).resolve().parents[1]

ORIGINAL = (
    "train/runpod_full_ft.py",
    "train/_causal_lm_import.py",
    "train/eval_harness.py",
    "train/eval_holdout.py",
    "train/eval_receipt.py",
    "train/build_corpus.py",
    "train/build_model_card.py",
    "train/upload_to_hf.py",
    "src/mind_mem/causal_lm_loader.py",
    "src/mind_mem/__init__.py",
    "scripts/count_mcp_tools.py",
)


ADDED = (
    "train/sft_masking.py",
    "train/sft_weights.py",
    "train/sft_data.py",
    "train/sft_trainer.py",
)


def test_original_list_is_kept_byte_for_byte() -> None:
    files = runpod_release_files.RELEASE_FILES
    assert repr(files[: len(ORIGINAL)]) == repr(ORIGINAL)
    assert files[len(ORIGINAL) :] == ADDED


def test_every_train_module_the_full_ft_script_imports_is_staged() -> None:
    tree = ast.parse((ROOT / "train/runpod_full_ft.py").read_text(encoding="utf-8"))
    local = {p.stem for p in (ROOT / "train").glob("*.py")}
    needed = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            mod = node.module.removeprefix("train.").removeprefix("train")
            names = [mod] if mod else [a.name for a in node.names]
            needed |= {n for n in names if n in local}
        elif isinstance(node, ast.Import):
            needed |= {a.name for a in node.names if a.name in local}
    assert needed >= {"sft_data", "sft_weights", "sft_trainer"}
    staged = {Path(f).stem for f in runpod_release_files.RELEASE_FILES if f.startswith("train/")}
    assert needed <= staged
    # sft_data and sft_trainer import these two at run time.
    assert {"sft_masking", "sft_weights"} <= staged


def test_deploy_uses_the_module_list() -> None:
    assert runpod_deploy.RELEASE_FILES is runpod_release_files.RELEASE_FILES
