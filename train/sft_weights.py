"""Per-source-fact training weights.

A fact that the corpus rewords into many variants should not outweigh a fact
stated once. Each row gets ``source_weight / variants_of_its_fact``; weights
are then scaled so their mean over the dataset is 1, which keeps the overall
loss scale and makes the weight survive any batch size (no per-batch
renormalisation, which would cancel the weight at batch size 1).

Deliberate upweighting (for example a small addendum) is an explicit
per-source weight in a weights manifest, not duplicated rows.

The fact of a row is its explicit ``source_fact`` field when present; else the
tool its answer opens with (the first backticked identifier, which is how the
corpus builder writes every tool variant); else the whitespace-normalised
answer text, so only exact restatements share a key.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SCHEMA = "mind-mem/train-weights/1"
IGNORE = -100

_LEAD_TOOL = re.compile(r"^[^`]*?`([A-Za-z_][A-Za-z0-9_]*)(?:\([^`]*\))?`")


class WeightError(ValueError):
    """A weights manifest or a row source is invalid."""


def _answer(row: Mapping[str, Any]) -> str:
    for msg in reversed(row.get("messages", [])):
        if msg.get("role") == "assistant":
            return str(msg.get("content", ""))
    return ""


def fact_key(row: Mapping[str, Any]) -> str:
    explicit = row.get("source_fact")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    answer = _answer(row)
    match = _LEAD_TOOL.match(answer)
    if match:
        return f"tool:{match.group(1)}"
    text = " ".join(answer.split())
    return "text:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def validate_manifest(manifest: Mapping[str, Any]) -> dict[str, float]:
    if manifest.get("schema") != SCHEMA:
        raise WeightError(f"weights manifest schema must be {SCHEMA}")
    sources = manifest.get("sources")
    if not isinstance(sources, Mapping) or not sources:
        raise WeightError("weights manifest needs a non-empty 'sources' map")
    out: dict[str, float] = {}
    for name, value in sources.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise WeightError(f"weight for {name!r} must be a number")
        if not math.isfinite(value) or value <= 0:
            raise WeightError(f"weight for {name!r} must be positive and finite")
        out[str(name)] = float(value)
    return out


def load_manifest(path: Path) -> tuple[dict[str, float], str]:
    """Return the source weights and the sha256 of the manifest bytes."""
    raw = Path(path).read_bytes()
    return validate_manifest(json.loads(raw.decode("utf-8"))), hashlib.sha256(raw).hexdigest()


def row_weights(rows: Sequence[tuple[str, Mapping[str, Any]]], sources: Mapping[str, float]) -> list[float]:
    """Weights for ``(source_name, row)`` pairs, mean 1 over the dataset."""
    if not rows:
        return []
    keys = [fact_key(row) for _, row in rows]
    variants = Counter(keys)
    raw: list[float] = []
    for (source, _), key in zip(rows, keys):
        if source not in sources:
            raise WeightError(f"row source {source!r} has no weight in the manifest")
        raw.append(sources[source] / variants[key])
    scale = len(raw) / sum(raw)
    return [value * scale for value in raw]


def weighted_batch_loss(token_loss: Any, labels: Any, weights: Any, *, xp: Any) -> Any:
    """Mean over rows of ``weight * mean token loss over the row's trainable tokens``.

    ``token_loss`` and ``labels`` are aligned ``[batch, seq]`` arrays (labels
    already shifted to the predicted positions); ``xp`` is the array module
    (numpy or torch). A row with no trainable token contributes 0.
    """
    mask = labels != IGNORE
    maskf = mask.astype(token_loss.dtype) if hasattr(mask, "astype") else mask.to(token_loss.dtype)
    per_row = (token_loss * maskf).sum(-1)
    counts = maskf.sum(-1)
    ones = xp.ones_like(counts)
    per_row = per_row / xp.maximum(counts, ones)
    return (per_row * weights).mean()
