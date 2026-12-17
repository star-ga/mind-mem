"""The RunPod release file list lives in its own module, unchanged by the move."""

from __future__ import annotations

from train import runpod_deploy, runpod_release_files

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


def test_list_is_unchanged_byte_for_byte() -> None:
    assert repr(runpod_release_files.RELEASE_FILES) == repr(ORIGINAL)


def test_deploy_uses_the_module_list() -> None:
    assert runpod_deploy.RELEASE_FILES is runpod_release_files.RELEASE_FILES
