# Copyright 2026 STARGA, Inc.
"""The default-gate rule against the Raw-RAG baseline, and coverage versus utilization.

Decision rule, paired per question on the held-out split: ``b`` counts the
questions the candidate answers correctly and the baseline does not, ``c`` the
reverse. The candidate beats the baseline only if the one-sided exact binomial
probability of at least ``b`` successes in ``b + c`` discordant pairs at
p = 1/2 is below 0.05. It is computed with integers only:
``20 * sum(C(n, i) for i in b..n) < 2**n``. Ties and discordant counts are
always published. Both runs must cover exactly the same questions: no
post-hoc subset.

A change that cannot alter what is retrieved is judged on non-regression
instead: it must not lose to the baseline by more than a margin declared
before the run.

Coverage is the share of questions whose gold evidence is wholly inside the
context the answerer received; utilization is accuracy among those covered
questions. Together they separate "did not find it" from "found it, answered
wrong".
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from fractions import Fraction
from math import comb
from typing import Any

ALPHA = Fraction(1, 20)
SPLIT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "public_release", "HELDOUT_SPLIT_20261029.json")
SPLITS = ("full", "dev", "held-out")


class GateError(ValueError):
    """The two runs cannot be compared under the rule."""


def upper_tail(b: int, n: int) -> tuple[int, int]:
    """``P(X >= b)`` for ``X ~ Binomial(n, 1/2)`` as an exact integer fraction (numerator, 2**n)."""
    if b < 0 or n < 0 or b > n:
        raise GateError(f"no tail for {b} successes in {n} trials")
    return sum(comb(n, i) for i in range(b, n + 1)), 2**n


def beats(b: int, c: int, alpha: Fraction = ALPHA) -> bool:
    """True only when the candidate's ``b`` wins are significant at ``alpha``, one-sided."""
    if b + c == 0:
        return False
    num, den = upper_tail(b, b + c)
    return num * alpha.denominator < alpha.numerator * den


def pair(candidate: Mapping[str, bool], baseline: Mapping[str, bool]) -> dict[str, int]:
    """The four cells of the paired table. The two runs must hold the same questions."""
    if set(candidate) != set(baseline):
        only = sorted(set(candidate) ^ set(baseline))
        raise GateError(f"the runs do not cover the same questions ({len(only)} differ, e.g. {only[:3]})")
    cells = {"b": 0, "c": 0, "both_correct": 0, "both_wrong": 0}
    for qid in sorted(candidate):
        cand, base = bool(candidate[qid]), bool(baseline[qid])
        key = "b" if cand and not base else "c" if base and not cand else "both_correct" if cand else "both_wrong"
        cells[key] += 1
    return cells


def decide(candidate: Mapping[str, bool], baseline: Mapping[str, bool], alpha: Fraction = ALPHA) -> dict[str, Any]:
    cells = pair(candidate, baseline)
    num, den = upper_tail(cells["b"], cells["b"] + cells["c"])
    return {
        **cells,
        "n": len(candidate),
        "p_one_sided": float(Fraction(num, den)),
        "alpha": str(alpha),
        "candidate_beats_baseline": beats(cells["b"], cells["c"], alpha),
    }


def non_regression(candidate: Mapping[str, bool], baseline: Mapping[str, bool], margin: int) -> dict[str, Any]:
    """For changes that cannot alter retrieval: lose by at most ``margin`` questions, declared up front."""
    if margin < 0:
        raise GateError("the margin is a number of questions and cannot be negative")
    cells = pair(candidate, baseline)
    return {**cells, "n": len(candidate), "margin": margin, "passes": cells["c"] - cells["b"] <= margin}


def coverage_utilization(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Rows carry ``gold_turn_ids``, ``context_turn_ids`` and ``correct``."""
    with_gold = [r for r in rows if r.get("gold_turn_ids")]
    covered = [r for r in with_gold if set(map(str, r["gold_turn_ids"])) <= set(map(str, r.get("context_turn_ids", [])))]
    right = sum(1 for r in covered if r.get("correct"))
    return {
        "n_with_gold": len(with_gold),
        "covered": len(covered),
        "coverage": round(len(covered) / len(with_gold), 6) if with_gold else 0.0,
        "covered_correct": right,
        "utilization": round(right / len(covered), 6) if covered else 0.0,
    }


def load_split(path: str = SPLIT_FILE) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def split_of(benchmark: str, key: str, split: Mapping[str, Any]) -> str:
    """``dev`` or ``held-out`` for a LoCoMo conversation id or a LongMemEval-S question id."""
    if benchmark == "LoCoMo":
        if key in split["locomo_heldout_conversations"]:
            return "held-out"
        if key in split["locomo_dev_conversations"]:
            return "dev"
        raise GateError(f"conversation {key!r} is in neither part of the frozen split")
    if benchmark == "LongMemEval-S":
        return "held-out" if key in set(split["lme_heldout_question_ids"]) else "dev"
    raise GateError(f"no frozen split for {benchmark!r}")


def three_ways(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    """Rows grouped as full, dev and held-out (each row carries its ``split``)."""
    return {name: [r for r in rows if name == "full" or r.get("split") == name] for name in SPLITS}
