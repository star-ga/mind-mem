# Copyright 2026 STARGA, Inc.
"""Raw rows -> published numbers for multiple-choice memory QA (MemBench, PersonaMem).

Pure functions of the rows, like the rest of ``repro_metrics``: no clock, no
latency, no filesystem. The chosen option is re-parsed from the answerer's
raw text with the same rule the harness used, so a row whose stored verdict
disagrees with its own answer is reported, never trusted.
"""

from __future__ import annotations

import re
from typing import Any

STATUS_OK = "ok"
HIT_KS = (1, 3, 5, 10)

_LETTER = re.compile(r"\b([A-Z])\b")


def parse_choice(raw: str, n_options: int) -> int | None:
    """The option an answer names: the first standalone capital letter in range, else None."""
    for m in _LETTER.finditer(str(raw or "").upper()):
        idx = ord(m.group(1)) - ord("A")
        if 0 <= idx < n_options:
            return idx
    return None


def _rate(num: int, den: int) -> float:
    return round(num / den, 6) if den else 0.0


def memqa_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy overall and by category, retrieval hit@k on gold turns, and integrity."""
    groups: dict[str, list[tuple[bool, dict]]] = {}
    disagree: list[str] = []
    killed = 0
    hits = {k: 0 for k in HIT_KS}
    with_gold = 0
    for row in rows:
        if str(row.get("unit_status", STATUS_OK)) != STATUS_OK:
            killed += 1
        chosen = parse_choice(row.get("answer_raw", ""), len(row.get("options", [])))
        correct = chosen is not None and chosen == int(row["answer_index"])
        if bool(row.get("correct")) != correct or row.get("chosen_index") != chosen:
            disagree.append(str(row["unit_id"]))
        groups.setdefault(str(row.get("category", "unknown")), []).append((correct, row))
        gold = {str(g) for g in row.get("gold_turn_ids", [])}
        if gold:
            with_gold += 1
            retrieved = [str(r) for r in row.get("retrieved", [])]
            for k in HIT_KS:
                hits[k] += 1 if gold & set(retrieved[:k]) else 0
    total = sum(1 for g in groups.values() for c, _ in g if c)
    accuracy = _rate(total, len(rows))
    return {
        "benchmark": str(rows[0].get("benchmark", "")) if rows else "",
        "headline": {"metric": "accuracy", "value": accuracy, "as_text": f"{total}/{len(rows)} ({accuracy:.4f})"},
        "overall": {"n": len(rows), "correct": total, "accuracy": accuracy},
        "by_category": {
            cat: {"n": len(items), "correct": sum(1 for c, _ in items if c), "accuracy": _rate(sum(1 for c, _ in items if c), len(items))}
            for cat, items in sorted(groups.items())
        },
        "retrieval": {"n_with_gold_turns": with_gold, **{f"hit@{k}": _rate(hits[k], with_gold) for k in HIT_KS}},
        "integrity": {
            "rows": len(rows),
            "killed_or_crashed": killed,
            "rows_whose_stored_verdict_disagrees_with_their_evidence": disagree,
        },
    }
