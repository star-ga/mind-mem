#!/usr/bin/env python3
# Copyright 2026 STARGA, Inc.
"""Fixed-candidate rerank test over all ten LoCoMo conversations.

``crossencoder_ab.py`` compares rerank and no rerank on conv-0, each with its
own first stage. Here the first stage is frozen: one pinned small embedder
ranks every dialogue turn of the conversation for each question, the top
256 ids are saved once, and the file's SHA-256 is recorded beside it. Every
reranker then picks its top 20 from that same list. A rerank change can no
longer hide behind a recall change, because recall is the same file.

Two steps::

    rerank_fixed.py build --embedder-model M --embedder-revision R --out C.json
    rerank_fixed.py run --candidates C.json --sha256 HEX --reranker identity \\
        --reranker cross_encoder --output scorecard.json

``run`` refuses when the candidate file's hash is not the one given, or when
the dataset is not the one the list was built from. The identity reranker
returns the first-stage order, so it must score exactly the first-stage
baseline; that is the positive control.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections.abc import Callable, Sequence
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

SCHEMA = "mind-mem/rerank-candidates/1"
N_CANDIDATES = 256
TOP = 20

Embed = Callable[[Sequence[str]], list[list[float]]]
Rerank = Callable[[str, list[dict]], list[dict]]


class CandidateHashMismatch(RuntimeError):
    """The candidate list (or its dataset) is not the one that was frozen."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dataset_sha256(dataset: list[dict]) -> str:
    """Hash of the dataset content, independent of file formatting."""
    return sha256_bytes(json.dumps(dataset, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def hash_embedder(dim: int = 64, salt: str = "") -> Embed:
    """A deterministic bag-of-words embedder for fixtures (no model, no download)."""

    def embed(texts: Sequence[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * dim
            for tok in re.findall(r"[a-z0-9]+", text.lower()):
                vec[int(hashlib.sha256((salt + tok).encode()).hexdigest(), 16) % dim] += 1.0
            out.append(vec)
        return out

    return embed


def sentence_transformer_embedder(model: str, revision: str) -> Embed:
    """The pinned small embedder of a real run (sentence-transformers)."""
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model, revision=revision, device="cpu")

    def embed(texts: Sequence[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in st.encode(list(texts), batch_size=64, show_progress_bar=False)]

    return embed


def build_candidates(dataset: list[dict], embed: Embed, embedder_id: str, n: int = N_CANDIDATES) -> dict:
    """Rank every turn of each conversation per question; keep the top ``n`` ids."""
    from bench_arms import locomo_corpus

    questions = []
    for ci, sample in enumerate(dataset):
        corpus = locomo_corpus(sample)
        block_vecs = embed([b["excerpt"] for b in corpus])
        qa = [q for q in sample.get("qa", []) if q.get("question")]
        q_vecs = embed([q["question"] for q in qa])
        for qi, (q, qv) in enumerate(zip(qa, q_vecs)):
            sims = [(-round(_cosine(qv, bv), 12), i) for i, bv in enumerate(block_vecs)]
            ranked = [corpus[i]["DiaID"] for _, i in sorted(sims)[:n]]
            questions.append({"conv": ci, "qi": qi, "question": q["question"], "candidates": ranked})
    return {
        "schema": SCHEMA,
        "embedder": embedder_id,
        "n": n,
        "dataset_sha256": dataset_sha256(dataset),
        "questions": questions,
    }


def candidates_bytes(candidates: dict) -> bytes:
    return (json.dumps(candidates, sort_keys=True, indent=1) + "\n").encode("utf-8")


def load_candidates(path: str, expected_sha256: str, dataset: list[dict]) -> dict:
    """Read the frozen list; refuse on any hash difference."""
    with open(path, "rb") as handle:
        raw = handle.read()
    got = sha256_bytes(raw)
    if got != expected_sha256.strip().lower():
        raise CandidateHashMismatch(f"candidate list hash {got} is not the frozen {expected_sha256}; refusing to run")
    candidates = json.loads(raw.decode("utf-8"))
    if candidates.get("schema") != SCHEMA:
        raise CandidateHashMismatch(f"unknown candidate schema {candidates.get('schema')!r}")
    if candidates.get("dataset_sha256") != dataset_sha256(dataset):
        raise CandidateHashMismatch("the dataset is not the one the candidate list was built from; refusing to run")
    return candidates


def identity_reranker(question: str, pool: list[dict]) -> list[dict]:
    """Positive control: the first-stage order, unchanged."""
    return list(pool)


def cross_encoder_reranker(model: str, blend_weight: float) -> Rerank:
    """The opt-in cross-encoder leg."""
    from mind_mem.cross_encoder_reranker import CrossEncoderReranker

    ce = CrossEncoderReranker(model=model)

    def rerank(question: str, pool: list[dict]) -> list[dict]:
        return ce.rerank(question, [dict(b, content=b["excerpt"]) for b in pool], top_k=len(pool), blend_weight=blend_weight)

    return rerank


def _first_gold_rank(picked: Sequence[dict], gold: set[str]) -> int | None:
    for rank, block in enumerate(picked, 1):
        if block.get("DiaID") in gold:
            return rank
    return None


def score_rerankers(dataset: list[dict], candidates: dict, rerankers: dict[str, Rerank], top: int = TOP) -> dict:
    """Each reranker picks its top ``top`` from the same frozen list; scored on gold evidence ids."""
    from bench_arms import locomo_corpus
    from locomo_harness import CATEGORY_NAMES

    corpora = [{b["DiaID"]: b for b in locomo_corpus(s)} for s in dataset]
    rows = []
    for entry in candidates["questions"]:
        qa = [q for q in dataset[entry["conv"]].get("qa", []) if q.get("question")][entry["qi"]]
        gold = {str(e) for e in qa.get("evidence", [])}
        n_pool = len(entry["candidates"])
        pool = [dict(corpora[entry["conv"]][d], score=(n_pool - i) / n_pool) for i, d in enumerate(entry["candidates"])]
        row: dict[str, Any] = {"conv": entry["conv"], "qi": entry["qi"]}
        row["category"] = CATEGORY_NAMES.get(qa.get("category", 0), f"cat-{qa.get('category', 0)}")
        row["first_stage"] = _first_gold_rank(pool[:top], gold)
        for name, rerank in rerankers.items():
            picked = rerank(entry["question"], [dict(b) for b in pool])[:top]
            row[name] = _first_gold_rank(picked, gold)
        rows.append(row)
    return {"per_question": rows, "metrics": _aggregate(rows, ["first_stage", *rerankers])}


def _aggregate(rows: list[dict], legs: list[str]) -> dict:
    groups: dict[str, list[dict]] = {"overall": rows}
    for r in rows:
        groups.setdefault(r["category"], []).append(r)
    out = {}
    for cat in sorted(groups):
        items = groups[cat]
        n = len(items)
        out[cat] = {"count": n}
        for leg in legs:
            ranks = [r[leg] for r in items]
            out[cat][leg] = {
                "hit_at_top": sum(1 for x in ranks if x is not None),
                "mrr": round(sum(1.0 / x for x in ranks if x) / n, 6) if n else 0.0,
            }
    return out


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fixed-candidate rerank test (all ten LoCoMo conversations)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="freeze the first-stage list once")
    b.add_argument("--embedder-model", required=True)
    b.add_argument("--embedder-revision", required=True, help="exact model revision (commit)")
    b.add_argument("--out", required=True)
    r = sub.add_parser("run", help="score rerankers on the frozen list")
    r.add_argument("--candidates", required=True)
    r.add_argument("--sha256", required=True, help="the frozen candidate-list hash")
    r.add_argument("--reranker", action="append", choices=["identity", "cross_encoder"], required=True)
    r.add_argument("--ce-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    r.add_argument("--blend-weight", type=float, default=0.6)
    r.add_argument("--output", required=True)
    return ap


def main(argv: list[str] | None = None, dataset: list[dict] | None = None, embed: Embed | None = None) -> int:
    a = _parser().parse_args(argv)
    if dataset is None:
        from locomo_harness import download_dataset

        dataset = download_dataset()
    if a.cmd == "build":
        embedder_id = f"{a.embedder_model}@{a.embedder_revision}"
        built = build_candidates(dataset, embed or sentence_transformer_embedder(a.embedder_model, a.embedder_revision), embedder_id)
        data = candidates_bytes(built)
        with open(a.out, "wb") as handle:
            handle.write(data)
        with open(a.out + ".sha256", "w", encoding="utf-8") as handle:
            handle.write(sha256_bytes(data) + "\n")
        print(f"candidates: {a.out}\nsha256:     {sha256_bytes(data)}")
        return 0
    try:
        candidates = load_candidates(a.candidates, a.sha256, dataset)
    except CandidateHashMismatch as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    rerankers: dict[str, Rerank] = {}
    for name in a.reranker:
        rerankers[name] = identity_reranker if name == "identity" else cross_encoder_reranker(a.ce_model, a.blend_weight)
    card = score_rerankers(dataset, candidates, rerankers)
    card["config"] = {
        "candidates_sha256": a.sha256.strip().lower(),
        "embedder": candidates["embedder"],
        "n_candidates": candidates["n"],
        "top": TOP,
        "rerankers": a.reranker,
        "ce_model": a.ce_model if "cross_encoder" in a.reranker else None,
        "blend_weight": a.blend_weight if "cross_encoder" in a.reranker else None,
        "dataset_sha256": candidates["dataset_sha256"],
        "conversations": len(dataset),
    }
    with open(a.output, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(card, sort_keys=True, indent=1) + "\n")
    print(json.dumps(card["metrics"]["overall"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
