"""Source files staged into the RunPod release bundle.

These are the source files needed by training, both gated evaluations, the
receipt validator, the model-card builder, and the canonical Qwen loader.
Every destination keeps its checkout-relative train/src/scripts path.
"""

from __future__ import annotations

RELEASE_FILES = (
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
    "train/sft_masking.py",
    "train/sft_weights.py",
    "train/sft_data.py",
    "train/sft_trainer.py",
)
