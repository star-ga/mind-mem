# Copyright 2026 STARGA, Inc.
"""Raw-RAG baseline harness: dense retrieval plus a reranker over the raw history.

Steps, each its own subcommand so every artifact is pinned before the next
step reads it:

    scores  embed every window and question with the pinned embedder, rerank
            the nearest windows with the pinned cross-encoder, and write the
            integer score artifact (and its .sha256);
    select  run the integer selection step from the config and the score
            artifact (refused unless its hash matches), writing one row per
            question: the windows kept, the turns they cover, the context
            tokens, coverage and the frozen split;
    answer  LoCoMo only: answer and judge each question from its selected
            context with the same answerer, judge and prompts as the
            canonical run (needs model access);
    report  coverage and utilization, and the retrieval metrics for
            LongMemEval-S, each three ways (full, dev, held-out);
    gate    the default-gate rule: a candidate's rows against the baseline's
            on the held-out split.

No benchmark label reaches either the scorer or the answerer: the category
travels only in the result row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "src"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.raw_rag_gate import coverage_utilization, decide, load_split, non_regression, split_of, three_ways  # noqa: E402
from benchmarks.raw_rag_select import DEFAULT_CONFIG, load_config, make_windows, quantise, select, top_k  # noqa: E402

SCORES_SCHEMA = "mind-mem/raw-rag-scores/1"
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
Scorer = tuple[Callable[[list[str]], list[list[float]]], Callable[[str, list[str]], list[float]]]


def sha256_file(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def load_units(benchmark: str, path: str) -> list[dict[str, Any]]:
    """One unit per question: its turns, gold evidence turns, split key and labels (labels never leave the row)."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    units: list[dict[str, Any]] = []
    if benchmark == "LoCoMo":
        from locomo_harness import _parse_sessions, turn_text

        for sample in data:
            turns = [
                {"id": str(t["dia_id"]), "time": date, "speaker": str(t.get("speaker", "")), "text": turn_text(t)}
                for _num, date, sess in _parse_sessions(sample["conversation"])
                for t in sess
            ]
            for qi, qa in enumerate(sample["qa"]):
                cat = qa.get("category")
                units.append(
                    {
                        "qid": f"{sample['sample_id']}-{qi}",
                        "split_key": sample["sample_id"],
                        "question": qa["question"],
                        "answer": str(qa.get("answer", qa.get("adversarial_answer", ""))),
                        "category": cat,
                        "turns": turns,
                        "gold_turn_ids": [str(e) for e in qa.get("evidence", [])],
                    }
                )
    elif benchmark == "LongMemEval-S":
        for q in data:
            if str(q["question_id"]).endswith("_abs"):
                continue  # the 470 eligible questions: abstention items carry no evidence session
            turns, gold = [], []
            for sid, date, sess in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]):
                for ti, t in enumerate(sess):
                    tid = f"{sid}:{ti}"
                    turns.append({"id": tid, "time": date, "speaker": t.get("role", ""), "text": t.get("content", "")})
                    if t.get("has_answer"):
                        gold.append(tid)
            units.append(
                {
                    "qid": str(q["question_id"]),
                    "split_key": str(q["question_id"]),
                    "question": q["question"],
                    "answer": str(q.get("answer", "")),
                    "category": q.get("question_type", ""),
                    "turns": turns,
                    "gold_turn_ids": gold,
                    "gold_sessions": [str(s) for s in q.get("answer_session_ids", [])],
                }
            )
    else:
        raise ValueError(f"unknown benchmark {benchmark!r}")
    return units


def pinned_scorer(config: dict[str, Any]) -> Scorer:
    """The pinned embedder and cross-encoder. Refuses a model whose revision is not a 40-hex commit."""
    for part in ("embedder", "cross_encoder"):
        if not _HEX40.match(str(config[part].get("revision", ""))):
            raise ValueError(f"config {part}.revision must be a 40-hex commit fixed before the run")
    from sentence_transformers import CrossEncoder, SentenceTransformer

    emb = SentenceTransformer(config["embedder"]["model"], revision=config["embedder"]["revision"], device="cpu")
    ce = CrossEncoder(config["cross_encoder"]["model"], revision=config["cross_encoder"]["revision"], device="cpu")
    return (
        lambda texts: [list(map(float, v)) for v in emb.encode(texts, normalize_embeddings=True)],
        lambda q, texts: [float(s) for s in ce.predict([(q, t) for t in texts])] if texts else [],
    )


def build_scores(units: list[dict[str, Any]], config: dict[str, Any], scorer: Scorer) -> dict[str, Any]:
    embed, cross = scorer
    scale, size, overlap = int(config["score_scale"]), int(config["window_tokens"]), int(config["overlap_tokens"])
    out: dict[str, Any] = {}
    cache: dict[int, tuple[list, list]] = {}
    for u in units:
        key = id(u["turns"])
        if key not in cache:
            windows = make_windows(u["turns"], size, overlap)
            cache[key] = (windows, embed([w.text for w in windows]))
        windows, vecs = cache[key]
        qv = embed([u["question"]])[0]
        first = [quantise(sum(a * b for a, b in zip(qv, v)), scale) for v in vecs]
        nearest = top_k(dict(enumerate(first)), int(config["first_stage_k"]))
        ce = cross(u["question"], [windows[i].text for i in nearest])
        out[u["qid"]] = {"first_stage": first, "rerank": {str(i): quantise(s, scale) for i, s in zip(nearest, ce)}}
    return out


def select_rows(
    benchmark: str, units: list[dict[str, Any]], config: dict[str, Any], config_sha: str, scores: dict[str, Any], scores_sha: str
) -> list[dict[str, Any]]:
    split = load_split()
    rows = []
    for u in units:
        windows = make_windows(u["turns"], int(config["window_tokens"]), int(config["overlap_tokens"]))
        s = scores[u["qid"]]
        got = select(windows, s["first_stage"], {int(k): v for k, v in s["rerank"].items()}, config)
        context = "\n\n".join(windows[i].text for i in got["selected"])
        session_order = list(dict.fromkeys(t.rsplit(":", 1)[0] for i in got["reranked"] for t in windows[i].turn_ids))
        rows.append(
            {
                "system": "Raw-RAG",
                "benchmark": benchmark,
                "qid": u["qid"],
                "split": split_of(benchmark, u["split_key"], split),
                "category": u["category"],
                "gold_turn_ids": u["gold_turn_ids"],
                "gold_sessions": u.get("gold_sessions", []),
                "selected_windows": got["selected"],
                "context_turn_ids": got["turn_ids"],
                "session_order": session_order,
                "context_tokens": got["context_tokens"],
                "context_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
                "config_sha256": config_sha,
                "scores_sha256": scores_sha,
            }
        )
    return rows


def retrieval_metrics(rows: Sequence[dict[str, Any]], k: int = 5) -> dict[str, Any]:
    """LongMemEval-S: recall_any@k, recall_all@k and MRR over sessions, in reranked window order."""
    any_hit = all_hit = 0
    rr = 0.0
    for r in rows:
        gold, order = set(r["gold_sessions"]), r["session_order"]
        any_hit += bool(gold & set(order[:k]))
        all_hit += bool(gold) and gold <= set(order[:k])
        rr += next((1.0 / (i + 1) for i, s in enumerate(order) if s in gold), 0.0)
    n = len(rows)
    return {
        "n": n,
        f"recall_any@{k}": round(any_hit / n, 4) if n else 0.0,
        f"recall_all@{k}": round(all_hit / n, 4) if n else 0.0,
        "mrr": round(rr / n, 4) if n else 0.0,
    }


def context_text(unit: dict[str, Any], row: dict[str, Any], windows: Sequence[Any], mode: str, budget: int) -> str | None:
    """``selected`` (the baseline), or an oracle row: ``gold`` evidence only, or the ``full`` history where it fits."""
    if mode == "selected":
        return "\n\n".join(windows[i].text for i in row["selected_windows"])
    pick = set(unit["gold_turn_ids"]) if mode == "gold" else None
    lines = [f"[{t['time']}] {t['speaker']}: {t['text']}" for t in unit["turns"] if pick is None or t["id"] in pick]
    text = "\n".join(lines)
    return None if mode == "full" and len(text.split()) > budget else text


def answer_rows(
    rows: list[dict[str, Any]], units: list[dict[str, Any]], config: dict[str, Any], mode: str, answerer: str, judge: str
) -> list[dict[str, Any]]:
    """LoCoMo: the canonical answerer and judge, Acc>=50 as correct; latency and context tokens per question."""
    import locomo_judge as lj

    lj._load_env()
    by_qid = {u["qid"]: u for u in units}
    cache: dict[int, list[Any]] = {}
    out = []
    for r in rows:
        u = by_qid[r["qid"]]
        windows = cache.setdefault(id(u["turns"]), make_windows(u["turns"], int(config["window_tokens"]), int(config["overlap_tokens"])))
        context = context_text(u, r, windows, mode, int(config["context_token_budget"]))
        if context is None:
            continue  # the full history does not fit this question's budget: the oracle row leaves it out, counted below
        adversarial = u["category"] == 5
        t0 = time.perf_counter()
        generated = lj.answer_question(u["question"], context, adversarial, model=answerer)
        verdict = lj.judge_answer(u["question"], u["answer"], generated, is_adversarial=adversarial, model=judge)
        score = int(verdict.get("score", 0))
        out.append(
            {
                **r,
                "system": "Raw-RAG" if mode == "selected" else f"oracle-{mode}",
                "context_tokens": len(context.split()) if mode != "selected" else r["context_tokens"],
                "answerer": answerer,
                "judge": judge,
                "generated": generated,
                "judge_score": score,
                "correct": score >= 50,
                "latency_s": round(time.perf_counter() - t0, 3),
            }
        )
    return out


def report(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, part in three_ways(rows).items():
        entry: dict[str, Any] = {"n": len(part), **coverage_utilization(part)}
        if part and "correct" in part[0]:
            entry["accuracy"] = round(sum(1 for r in part if r["correct"]) / len(part), 6)
        if part and part[0].get("benchmark") == "LongMemEval-S":
            entry.update(retrieval_metrics(part))
        entry["mean_context_tokens"] = (
            round(sum(r["context_tokens"] for r in part) / len(part), 2) if part and "context_tokens" in part[0] else None
        )
        out[name] = entry
    return out


def _read_rows(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_json(path: str, obj: Any) -> str:
    data = json.dumps(obj, sort_keys=True, indent=1).encode("utf-8") + b"\n"
    with open(path, "wb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None, scorer: Scorer | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("scores", "select", "answer"):
        p = sub.add_parser(name)
        p.add_argument("--benchmark", choices=["LoCoMo", "LongMemEval-S"], required=True)
        p.add_argument("--data", required=True)
        p.add_argument("--config", default=DEFAULT_CONFIG)
        p.add_argument("--out", required=True)
        if name != "scores":
            p.add_argument("--scores", required=True)
            p.add_argument("--sha256", required=True, help="pinned sha256 of the score artifact")
        if name == "answer":
            p.add_argument("--answerer-model", required=True)
            p.add_argument("--judge-model", required=True)
            p.add_argument("--context", choices=["selected", "gold", "full"], default="selected", help="the baseline, or an oracle row")
    rp = sub.add_parser("report")
    rp.add_argument("--rows", required=True)
    gp = sub.add_parser("gate")
    gp.add_argument("--candidate", required=True)
    gp.add_argument("--baseline", required=True)
    gp.add_argument("--margin", type=int, default=None, help="non-regression margin, declared before the run")
    a = ap.parse_args(argv)

    if a.cmd == "report":
        print(json.dumps(report(_read_rows(a.rows)), sort_keys=True, indent=1))
        return 0
    if a.cmd == "gate":
        held = {
            name: {r["qid"]: bool(r["correct"]) for r in _read_rows(path) if r["split"] == "held-out"}
            for name, path in (("c", a.candidate), ("b", a.baseline))
        }
        result = non_regression(held["c"], held["b"], a.margin) if a.margin is not None else decide(held["c"], held["b"])
        print(json.dumps({"split": "held-out", **result}, sort_keys=True, indent=1))
        return 0

    config, config_sha = load_config(a.config)
    units = load_units(a.benchmark, a.data)
    if a.cmd == "scores":
        artifact = {
            "schema": SCORES_SCHEMA,
            "config_sha256": config_sha,
            "dataset_sha256": sha256_file(a.data),
            "questions": build_scores(units, config, scorer or pinned_scorer(config)),
        }
        digest = _write_json(a.out, artifact)
        with open(a.out + ".sha256", "w", encoding="utf-8") as handle:
            handle.write(digest + "\n")
        print(f"scores for {len(units)} questions -> {a.out} (sha256 {digest})")
        return 0
    if sha256_file(a.scores) != a.sha256.strip().lower():
        print(f"REFUSED: {a.scores} is not the pinned score artifact", file=sys.stderr)
        return 2
    with open(a.scores, encoding="utf-8") as handle:
        artifact = json.load(handle)
    if artifact.get("config_sha256") != config_sha or artifact.get("dataset_sha256") != sha256_file(a.data):
        print("REFUSED: the score artifact was built from another config or dataset", file=sys.stderr)
        return 2
    rows = select_rows(a.benchmark, units, config, config_sha, artifact["questions"], a.sha256.strip().lower())
    if a.cmd == "answer":
        if a.benchmark != "LoCoMo":
            print("REFUSED: answer accuracy is scored for LoCoMo only (LongMemEval-S reports retrieval)", file=sys.stderr)
            return 2
        total = len(rows)
        rows = answer_rows(rows, units, config, a.context, a.answerer_model, a.judge_model)
        print(f"{a.context}: answered {len(rows)} of {total} questions", file=sys.stderr)
    with open(a.out, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    print(json.dumps(report(rows)["full"], sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
