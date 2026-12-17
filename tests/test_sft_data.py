"""Corpus files to answer-only, per-fact-weighted features."""

from __future__ import annotations

import json

import pytest

from tests.test_sft_masking import SYSTEM, ChatTok
from train import sft_data, sft_masking


def chat(q: str, a: str) -> dict[str, object]:
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}, {"role": "assistant", "content": a}]}


def test_build_features_weights_masks_and_reports(tmp_path) -> None:
    corpus = [chat("what is recall ?", f"`recall` variant {i} .") for i in range(4)] + [chat("x ?", "A lone fact .")]
    addendum = [chat("kernel ?", "KernelKind is new .")]
    path = tmp_path / "corpus.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in corpus), encoding="utf-8")
    tok = ChatTok()
    feats, rows, report = sft_data.build_features(
        tok, [("corpus", sft_data.load_jsonl(path)), ("addendum", addendum)], {"corpus": 1.0, "addendum": 8.0}, max_length=512
    )
    assert report["rows"] == 6 and report["facts"] == 3
    assert report["per_source"] == {"corpus": 5, "addendum": 1}
    weights = [f["weight"] for f in feats]
    assert sum(weights) == pytest.approx(6)
    assert weights[5] / weights[4] == pytest.approx(8.0)
    assert sum(weights[:4]) == pytest.approx(weights[4])
    gate = sft_data.first_batch_gate(tok, rows, feats, size=len(feats))
    assert gate["trainable"] == report["assistant_tokens"]


def test_dropped_rows_keep_rows_and_features_aligned() -> None:
    tok = ChatTok()
    long_q = " ".join(["word"] * 50)
    srcs = [("corpus", [chat(long_q, "lost ."), chat("short ?", "kept .")])]
    feats, rows, report = sft_data.build_features(tok, srcs, {"corpus": 1.0}, max_length=20)
    assert report["dropped_no_answer"] == [0]
    assert len(feats) == len(rows) == 1
    assert rows[0]["messages"][2]["content"] == "kept ."
    sft_masking.check_batch(tok, rows, feats)
