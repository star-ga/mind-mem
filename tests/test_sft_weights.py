"""Per-source-fact weights: reworded variants share one unit of weight."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from train import sft_weights as w


def row(answer: str, **extra: object) -> dict[str, object]:
    return {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": answer}], **extra}


def test_fact_key_prefers_explicit_field() -> None:
    assert w.fact_key(row("`recall` finds blocks.", source_fact="tool:propose_update")) == "tool:propose_update"


def test_tool_variants_share_one_key() -> None:
    answers = [
        "`recall(query, limit)` — Search the workspace.",
        "Call `recall`. Signature: `recall(query, limit)`.",
        "`recall` returns a JSON envelope.",
        "Use `recall` — call as `recall(query, limit)`.",
    ]
    assert {w.fact_key(row(a)) for a in answers} == {"tool:recall"}


def test_plain_answers_key_by_normalised_text() -> None:
    assert w.fact_key(row("Blocks  are\nappend-only.")) == w.fact_key(row("Blocks are append-only."))
    assert w.fact_key(row("Blocks are append-only.")) != w.fact_key(row("Blocks are mutable."))


def test_weights_are_one_over_variants_then_mean_one() -> None:
    rows = [row(f"`recall` variant {i}") for i in range(5)] + [row("A lone fact.")]
    weights = w.row_weights([("corpus", r) for r in rows], {"corpus": 1.0})
    raw = [1 / 5] * 5 + [1.0]
    scale = len(raw) / sum(raw)
    assert weights == pytest.approx([x * scale for x in raw])
    assert sum(weights) == pytest.approx(len(rows))
    # The five variants together weigh the same as the lone fact.
    assert sum(weights[:5]) == pytest.approx(weights[5])


def test_explicit_source_weight_replaces_duplication() -> None:
    rows = [("corpus", row("A.")), ("corpus", row("B.")), ("addendum", row("C."))]
    weights = w.row_weights(rows, {"corpus": 1.0, "addendum": 32.0})
    assert weights[2] / weights[0] == pytest.approx(32.0)
    dup = [("corpus", row("A.")), ("corpus", row("B."))] + [("corpus", row("C."))] * 32
    # Same total mass share as 32 duplicated rows, without per-fact division.
    share_weighted = weights[2] / sum(weights)
    assert share_weighted == pytest.approx(32 / len(dup))


def test_unknown_source_and_bad_weights_are_refused() -> None:
    with pytest.raises(w.WeightError):
        w.row_weights([("extra", row("A."))], {"corpus": 1.0})
    for bad in (0, -1, math.inf, math.nan, True, "2"):
        with pytest.raises(w.WeightError):
            w.validate_manifest({"schema": w.SCHEMA, "sources": {"corpus": bad}})


def test_manifest_round_trip_and_hash(tmp_path) -> None:
    path = tmp_path / "weights.json"
    manifest = {"schema": w.SCHEMA, "sources": {"corpus": 1, "addendum": 32}}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    sources, digest = w.load_manifest(path)
    assert sources == {"corpus": 1.0, "addendum": 32.0}
    assert len(digest) == 64
    path.write_text(json.dumps({"schema": "other", "sources": {}}), encoding="utf-8")
    with pytest.raises(w.WeightError):
        w.load_manifest(path)


def test_weighted_loss_is_row_mean_times_weight() -> None:
    token_loss = np.array([[1.0, 2.0, 3.0, 9.0], [4.0, 4.0, 8.0, 8.0]])
    labels = np.array([[-100, 5, 6, -100], [7, 7, -100, -100]])
    weights = np.array([2.0, 0.5])
    got = w.weighted_batch_loss(token_loss, labels, weights, xp=np)
    expected = (2.0 * 2.5 + 0.5 * 4.0) / 2
    assert float(got) == pytest.approx(expected)


def test_weighted_loss_does_not_renormalise_by_batch_weight() -> None:
    # With batch size 1 a per-batch weighted mean would cancel the weight.
    token_loss = np.array([[2.0, 2.0]])
    labels = np.array([[1, 1]])
    assert float(w.weighted_batch_loss(token_loss, labels, np.array([3.0]), xp=np)) == pytest.approx(6.0)


def test_row_without_trainable_tokens_adds_nothing() -> None:
    token_loss = np.array([[5.0, 5.0], [1.0, 1.0]])
    labels = np.array([[-100, -100], [1, 1]])
    got = w.weighted_batch_loss(token_loss, labels, np.array([1.0, 1.0]), xp=np)
    assert float(got) == pytest.approx(0.5)
