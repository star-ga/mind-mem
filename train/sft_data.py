"""Build answer-only, per-fact-weighted training features from corpus files.

Ties ``sft_masking`` and ``sft_weights`` together for the training scripts:
read each named JSONL source once (no duplicated rows), weight each row by
its source's explicit weight over its fact's variant count, encode with
assistant-only labels, and report what was built so a run records it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    from train import sft_masking, sft_weights
except ModuleNotFoundError as exc:  # bare script bundle without the package
    if exc.name not in {"train", "train.sft_masking", "train.sft_weights"}:
        raise
    import sft_masking  # type: ignore[no-redef]
    import sft_weights  # type: ignore[no-redef]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_features(
    tokenizer: Any,
    sources: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
    weights: Mapping[str, float],
    *,
    max_length: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Return ``(features, rows, report)``; ``rows[i]`` is the source row of ``features[i]``."""
    pairs = [(name, row) for name, rows in sources for row in rows]
    row_w = sft_weights.row_weights(pairs, weights)
    all_rows = [row for _, row in pairs]
    feats, dropped = sft_masking.prepare_rows(tokenizer, all_rows, max_length=max_length)
    kept_rows: list[dict[str, Any]] = []
    for f in feats:
        f["weight"] = row_w[f["row"]]
        kept_rows.append(dict(all_rows[f["row"]]))
    for pos, f in enumerate(feats):
        f["row"] = pos
    report = {
        "rows": len(pairs),
        "per_source": {name: len(rows) for name, rows in sources},
        "facts": len({sft_weights.fact_key(row) for row in all_rows}),
        "dropped_no_answer": dropped,
        "assistant_tokens": sum(f["n_assistant"] for f in feats),
        "source_weights": dict(weights),
    }
    return feats, kept_rows, report


def first_batch_gate(tokenizer: Any, rows: Sequence[Mapping[str, Any]], feats: Sequence[Mapping[str, Any]], size: int) -> dict[str, int]:
    """Run the answer-only gate on the first ``size`` features and print the result."""
    n = max(1, min(size, len(feats)))
    report = sft_masking.check_batch(tokenizer, rows[:n], feats[:n])
    print(f"mask gate: trainable={report['trainable']} assistant={report['assistant']} system_tokens_masked={report['system_tokens_checked']}")
    return report
