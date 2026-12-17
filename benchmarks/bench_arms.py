# Copyright 2026 STARGA, Inc.
"""Benchmark wiring for the two opt-in A/B arms (both default off).

* ``--evidence-time-order all`` packs every evidence set in time order after
  selection (:mod:`mind_mem.evidence_time_order`).
* ``--recent-window N`` puts the last ``N`` blocks of the active session into
  the context unscored and takes the rest of the budget only from older
  blocks (:mod:`mind_mem.recent_window`).

With both arms off every helper here is a no-op: no flag is passed to a child
process, no key is added to a scorecard or an NDJSON row, no config reaches
the packer, and the retrieved list is returned as it came. That is what keeps
every existing scorecard byte-identical.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

#: Mirrors ``mind_mem.evidence_time_order.ARM_KEY`` / ``ARM_ON``; the
#: orchestrator process imports this module and must stay free of the package.
#: ``tests/test_bench_arms.py`` pins the two against each other.
ARM_KEY = "evidence_time_order"
ARM_ON = "all"


def add_arm_args(parser: argparse.ArgumentParser) -> None:
    """Register the two arm flags on a harness parser."""
    parser.add_argument(
        "--evidence-time-order",
        choices=[ARM_ON],
        default=None,
        help="A/B arm: pack every evidence set in time order after selection (default: off)",
    )
    add_window_arg(parser)


def _window_size(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be 0 (off) or positive, got {value}")
    return value


def add_window_arg(parser: argparse.ArgumentParser) -> None:
    """Register only the recent-window flag (for harnesses that pack no evidence)."""
    parser.add_argument(
        "--recent-window",
        type=_window_size,
        default=0,
        help="A/B arm: last N blocks of the active session go in unscored (default: 0 = off)",
    )


def arms_on(args: Any) -> dict[str, Any]:
    """The arms that are on, as recorded in a scorecard. Empty when both are off."""
    on: dict[str, Any] = {}
    if getattr(args, "evidence_time_order", None):
        on[ARM_KEY] = args.evidence_time_order
    window = int(getattr(args, "recent_window", 0) or 0)
    if window < 0:
        raise ValueError(f"--recent-window must be 0 (off) or positive, got {window}")
    if window:
        on["recent_window"] = window
    return on


def arm_cmd(args: Any) -> list[str]:
    """Flags that pass the arms on to a child process. Empty when both are off."""
    on = arms_on(args)
    cmd: list[str] = []
    if ARM_KEY in on:
        cmd += ["--evidence-time-order", str(on[ARM_KEY])]
    if "recent_window" in on:
        cmd += ["--recent-window", str(on["recent_window"])]
    return cmd


def arm_record(args: Any) -> dict[str, Any]:
    """Scorecard keys for the arms. Empty when both are off, so the card is unchanged."""
    on = arms_on(args)
    return {"arms": on} if on else {}


def pack_config(args: Any) -> dict[str, Any] | None:
    """The packer config for the time-order arm, or ``None`` (the default path)."""
    on = arms_on(args)
    return {ARM_KEY: on[ARM_KEY]} if ARM_KEY in on else None


def retrieval_limit(args: Any, top_k: int) -> int:
    """How many ranked hits to fetch: widened by the window so older blocks can fill ``top_k``."""
    return top_k + arms_on(args).get("recent_window", 0)


def locomo_corpus(sample: dict) -> list[dict]:
    """Every dialogue turn of a LoCoMo sample as a hit-shaped block, in time order."""
    from locomo_harness import _parse_sessions, turn_text

    conversation = sample.get("conversation", {})
    names = {"speaker_a": conversation.get("speaker_a", "speaker_a")}
    names["speaker_b"] = conversation.get("speaker_b", "speaker_b")
    corpus = []
    for _num, date_str, turns in _parse_sessions(conversation):
        for turn in turns:
            dia_id = turn.get("dia_id", "")
            speaker = names.get(turn.get("speaker", "unknown"), turn.get("speaker", "unknown"))
            corpus.append(
                {
                    "_id": f"DIA-{dia_id.replace(':', '-')}",
                    "excerpt": f"[{speaker}] {turn_text(turn)}",
                    "speaker": speaker,
                    "Date": date_str,
                    "DiaID": dia_id,
                }
            )
    return corpus


def apply_window(ranked: Sequence[dict], corpus: Sequence[dict], args: Any, top_k: int) -> list[dict]:
    """The recent-window arm at a matched budget: ``top_k`` blocks in all.

    Off, the ranked list is cut to ``top_k`` exactly as the harness did before.
    """
    window = arms_on(args).get("recent_window", 0)
    if not window:
        return list(ranked[:top_k])
    from mind_mem.recent_window import apply_recent_window

    return apply_recent_window(ranked, corpus, n=window, k=max(top_k - window, 0))[:top_k]


def window_doc_ids(doc_ids: Sequence[str], ranked_ids: Sequence[str], window: int, k: int) -> list[str]:
    """The recent-window arm over one-block sessions (LongMemEval).

    Each haystack session is one document, so document ``i`` (in haystack
    order) is session ``i + 1`` with one turn. The active session is the last
    document, and the window applies only for ``window == 1``.
    """
    order = {d: i for i, d in enumerate(doc_ids)}
    corpus = [{"DiaID": f"D{i + 1}:1", "doc_id": d} for i, d in enumerate(doc_ids)]
    ranked = [{"DiaID": f"D{order[d] + 1}:1", "doc_id": d} for d in ranked_ids if d in order]
    if window < 1:
        return list(ranked_ids[:k])
    from mind_mem.recent_window import apply_recent_window

    picked = apply_recent_window(ranked, corpus, n=window, k=max(k - window, 0))
    return [str(b["doc_id"]) for b in picked][:k]
