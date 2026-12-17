# Copyright 2026 STARGA, Inc.
"""Score aggregation and the results table of the LoCoMo judge harness.

Moved out of ``locomo_judge.py`` unchanged, so that file can take new flags
without growing; ``locomo_judge`` imports these names back.
"""

from __future__ import annotations


def _compute_metrics_from_scores(score_agg: dict[str, list[int]]) -> dict:
    """Compute metrics from {category: [scores]} dict. Memory-efficient."""

    def _group_stats(scores):
        n = len(scores)
        if not n:
            return {"count": 0, "mean_score": 0, "accuracy_50": 0, "accuracy_75": 0, "min_score": 0, "max_score": 0}
        avg = sum(scores) / n
        acc50 = sum(1 for s in scores if s >= 50) / n
        acc75 = sum(1 for s in scores if s >= 75) / n
        return {
            "count": n,
            "mean_score": round(avg, 2),
            "accuracy_50": round(acc50 * 100, 2),
            "accuracy_75": round(acc75 * 100, 2),
            "min_score": min(scores),
            "max_score": max(scores),
        }

    all_scores = []
    for cat_scores in score_agg.values():
        all_scores.extend(cat_scores)

    return {
        "overall": _group_stats(all_scores),
        "by_category": {cat: _group_stats(scores) for cat, scores in sorted(score_agg.items())},
    }


def aggregate_judge_metrics(all_results: list[dict]) -> dict:
    """Compute aggregate LLM-as-judge metrics."""
    if not all_results:
        return {"error": "no results"}

    # Group by category
    by_category = {}
    for r in all_results:
        cat = r["category"]
        if cat not in by_category:
            by_category[cat] = []
        by_category[cat].append(r)

    def compute_group(group: list[dict]) -> dict:
        n = len(group)
        scores = [r["judge_score"] for r in group]
        avg = sum(scores) / n if n else 0
        # Accuracy = % of questions scored >= 50
        accurate = sum(1 for s in scores if s >= 50) / n if n else 0
        # High accuracy = % scored >= 75
        high_acc = sum(1 for s in scores if s >= 75) / n if n else 0
        return {
            "count": n,
            "mean_score": round(avg, 2),
            "accuracy_50": round(accurate * 100, 2),
            "accuracy_75": round(high_acc * 100, 2),
            "min_score": min(scores) if scores else 0,
            "max_score": max(scores) if scores else 0,
        }

    metrics = {
        "overall": compute_group(all_results),
        "by_category": {},
    }
    for cat, group in sorted(by_category.items()):
        metrics["by_category"][cat] = compute_group(group)

    # Non-adversarial aggregate
    non_adv = [r for r in all_results if r.get("category") != "adversarial"]
    if non_adv:
        metrics["non_adversarial"] = compute_group(non_adv)

    # Adversarial detail metrics
    adv = [r for r in all_results if r.get("category") == "adversarial"]
    if adv:
        n_adv = len(adv)
        metrics["adversarial_detail"] = {
            "count": n_adv,
            "abstention_accuracy": round(sum(1 for r in adv if r.get("abstention")) / n_adv * 100, 2),
            "hallucination_rate": round(sum(1 for r in adv if r.get("wrong_entity_hallucination")) / n_adv * 100, 2),
            "correct_rejection_rate": round(sum(1 for r in adv if r.get("entity_correct")) / n_adv * 100, 2),
            "mean_rejection_quality": round(sum(r.get("rejection_quality", 0) for r in adv) / n_adv, 2),
        }

    return metrics


def print_judge_table(metrics: dict) -> None:
    """Print formatted LLM-as-judge results table."""
    print()
    print("=" * 80)
    print("LoCoMo LLM-as-Judge Results — Mind-Mem + BM25 Recall")
    print("=" * 80)

    header = f"{'Category':<20} {'N':>5} {'Mean':>7} {'Acc≥50':>8} {'Acc≥75':>8} {'Min':>5} {'Max':>5}"
    print(header)
    print("-" * 80)

    overall = metrics.get("overall", {})
    print(
        f"{'OVERALL':<20} {overall.get('count', 0):>5} "
        f"{overall.get('mean_score', 0):>7.1f} "
        f"{overall.get('accuracy_50', 0):>7.1f}% "
        f"{overall.get('accuracy_75', 0):>7.1f}% "
        f"{overall.get('min_score', 0):>5} "
        f"{overall.get('max_score', 0):>5}"
    )
    print("-" * 80)

    for cat, cm in sorted(metrics.get("by_category", {}).items()):
        print(
            f"{cat:<20} {cm.get('count', 0):>5} "
            f"{cm.get('mean_score', 0):>7.1f} "
            f"{cm.get('accuracy_50', 0):>7.1f}% "
            f"{cm.get('accuracy_75', 0):>7.1f}% "
            f"{cm.get('min_score', 0):>5} "
            f"{cm.get('max_score', 0):>5}"
        )

    # Non-adversarial row
    na = metrics.get("non_adversarial")
    if na:
        print("-" * 80)
        print(
            f"{'NON-ADVERSARIAL':<20} {na.get('count', 0):>5} "
            f"{na.get('mean_score', 0):>7.1f} "
            f"{na.get('accuracy_50', 0):>7.1f}% "
            f"{na.get('accuracy_75', 0):>7.1f}% "
            f"{na.get('min_score', 0):>5} "
            f"{na.get('max_score', 0):>5}"
        )

    # Adversarial detail block
    ad = metrics.get("adversarial_detail")
    if ad:
        print("-" * 80)
        print(f"  Adversarial Detail (n={ad.get('count', 0)}):")
        print(f"    Abstention accuracy:     {ad.get('abstention_accuracy', 0):>6.1f}%")
        print(f"    Hallucination rate:      {ad.get('hallucination_rate', 0):>6.1f}%")
        print(f"    Correct rejection rate:  {ad.get('correct_rejection_rate', 0):>6.1f}%")
        print(f"    Mean rejection quality:  {ad.get('mean_rejection_quality', 0):>6.1f}")

    print("=" * 80)
    print()
