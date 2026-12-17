# Copyright 2026 STARGA, Inc.
"""Shared engine for the multiple-choice memory QA harnesses (MemBench, PersonaMem).

Each case runs in its own hard-killed child process, as in ``repro_niah.py``:
the case's turns become one mind-mem block each in a fresh workspace, recall
takes the top ``k``, the evidence packer builds the context, and the answerer
picks one option. The run writes a repro package (raw rows, metrics recomputed
from them, the dataset pins, a manifest) that ``repro_verify.py package``
recomputes, plus ``scorecard.md``, which is rendered from the metrics and the
settings only, so two runs of the same cases give the same bytes.

A case, after a dataset loader has normalised it::

    {"case_id": str, "category": str, "question": str, "options": [str, ...],
     "answer_index": int, "gold_turn_ids": [str, ...],
     "turns": [{"id": str, "session": int, "text": str, "time": str}, ...]}

Answerers: ``scripted`` (fixtures: the option with the most words in common
with the context, ties to the lowest index) or ``llm`` (``--answerer-model``,
temperature 0). Options are scored by exact index match, so no judge model
is used; the scorecard says so.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from typing import Any

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.hard_timeout import OK, run_with_hard_timeout  # noqa: E402
from benchmarks.repro_manifest import (  # noqa: E402
    build_manifest,
    canonical_json,
    content_hash,
    environment_facts,
    sha256_bytes,
    write_package,
)
from benchmarks.repro_metrics_qa import parse_choice  # noqa: E402

DEFAULT_CASE_TIMEOUT_S = 300.0
JUDGE = "none: multiple choice, scored by exact match of the chosen option index"


class DatasetError(ValueError):
    """The data is not in the layout the loader expects, or not the pinned bytes."""


def fetch(url: str, cache_path: str, expected_sha256: str = "", download: bool = True) -> tuple[bytes, str]:
    """Download once into the cache (never into the repo); refuse a hash other than the pinned one."""
    if not os.path.isfile(cache_path) and not download:
        raise DatasetError(f"{cache_path}: no such file (a local copy was named, so nothing is downloaded)")
    if not os.path.isfile(cache_path):
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "mind-mem-benchmark/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        with open(cache_path, "wb") as handle:
            handle.write(data)
    with open(cache_path, "rb") as handle:
        data = handle.read()
    got = sha256_bytes(data)
    if expected_sha256 and got != expected_sha256.strip().lower():
        raise DatasetError(f"{url}: sha256 {got} is not the pinned {expected_sha256}")
    return data, got


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def scripted_answer(question: str, options: list[str], context: str) -> str:
    """Fixture answerer: the option sharing the most words with the context."""
    ctx = _tokens(context)
    scores = [len(_tokens(o) & ctx) for o in options]
    return chr(ord("A") + scores.index(max(scores)))


def _prompt(question: str, options: list[str], context: str) -> str:
    lines = [f"{chr(ord('A') + i)}. {o}" for i, o in enumerate(options)]
    return (
        "Answer the question from the memory below. Reply with the letter of one option only.\n\n"
        f"Memory:\n{context}\n\nQuestion: {question}\nOptions:\n" + "\n".join(lines) + "\nAnswer:"
    )


def llm_answer(question: str, options: list[str], context: str, model: str, max_tokens: int) -> str:
    bench = os.path.join(_REPO_ROOT, "benchmarks")
    if bench not in sys.path:
        sys.path.insert(0, bench)
    from locomo_judge import _llm_chat, _load_env

    _load_env()
    return _llm_chat([{"role": "user", "content": _prompt(question, options, context)}], model=model, max_tokens=max_tokens)


def _workspace(case: dict[str, Any], root: str) -> str:
    ws = os.path.join(root, "ws")
    os.makedirs(os.path.join(ws, "decisions"), exist_ok=True)
    blocks = []
    for i, t in enumerate(case["turns"]):
        text = " ".join(str(t["text"]).split())
        blocks.append(
            f"[TURN-{i}]\nStatement: {text}\nDate: {t.get('time') or 'unknown'}\nStatus: active\n"
            f"DiaID: D{int(t['session'])}:{i + 1}\nTags: session-{int(t['session'])}\n"
        )
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "w", encoding="utf-8") as handle:
        handle.write("# Memory\n\n" + "\n".join(blocks))
    return ws


def run_case(case: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """Retrieve, pack and answer one case. Runs in the CHILD process."""
    from mind_mem.evidence_packer import pack_evidence
    from mind_mem.recall import recall

    root = tempfile.mkdtemp(prefix="memqa_")
    try:
        hits = recall(_workspace(case, root), case["question"], limit=int(settings["k"]), active_only=False)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    ids = [str(h.get("_id", "")) for h in hits]
    retrieved = [str(case["turns"][int(i.split("-", 1)[1])]["id"]) for i in ids if i.startswith("TURN-")]
    context = pack_evidence(hits, question=case["question"], max_chars=int(settings["max_chars"]))
    if settings["answerer"] == "scripted":
        raw = scripted_answer(case["question"], case["options"], context)
    else:
        raw = llm_answer(case["question"], case["options"], context, settings["answerer_model"], int(settings["max_tokens"]))
    return {"retrieved": retrieved, "answer_raw": raw, "context_sha256": sha256_bytes(context.encode("utf-8"))}


def _row(benchmark: str, case: dict[str, Any], outcome: Any) -> dict[str, Any]:
    value = outcome.value if (outcome.status == OK and isinstance(outcome.value, dict)) else {}
    raw = str(value.get("answer_raw", ""))
    chosen = parse_choice(raw, len(case["options"]))
    return {
        "benchmark": benchmark,
        "unit_id": case["case_id"],
        "category": case["category"],
        "question": case["question"],
        "options": list(case["options"]),
        "answer_index": int(case["answer_index"]),
        "gold_turn_ids": [str(g) for g in case.get("gold_turn_ids", [])],
        # A killed case answers nothing and is scored wrong, labelled, never dropped.
        "retrieved": value.get("retrieved", []),
        "context_sha256": value.get("context_sha256", ""),
        "answer_raw": raw,
        "chosen_index": chosen,
        "correct": chosen is not None and chosen == int(case["answer_index"]),
        "unit_status": outcome.status,
        "unit_error": outcome.error[:400],
    }


def render_scorecard(benchmark: str, metrics: dict[str, Any], settings: dict[str, Any], dataset: dict[str, Any]) -> str:
    """Markdown from the metrics and the settings only: no clock, no host."""
    o = metrics["overall"]
    lines = [f"# {benchmark} memory QA scorecard", ""]
    lines.append(f"- **Dataset:** {dataset['name']} (content sha256 `{dataset['content_sha256']}`)")
    lines.append(f"- **Cases:** {o['n']}  **Correct:** {o['correct']}  **Accuracy:** {o['accuracy']}")
    lines.append(
        f"- **Answerer:** {settings['answerer']}"
        + (f" (`{settings['answerer_model']}`, temperature 0)" if settings["answerer"] == "llm" else "")
    )
    lines.append(f"- **Judge:** {JUDGE}")
    lines.append(f"- **Retrieval:** mind-mem recall, k={settings['k']}, evidence max {settings['max_chars']} chars")
    lines.append(f"- **Killed or crashed:** {metrics['integrity']['killed_or_crashed']} (scored wrong, never dropped)")
    lines += ["", "| category | n | correct | accuracy |", "|---|---|---|---|"]
    for cat, m in metrics["by_category"].items():
        lines.append(f"| {cat} | {m['n']} | {m['correct']} | {m['accuracy']} |")
    r = metrics["retrieval"]
    lines += [
        "",
        f"Retrieval on gold turns ({r['n_with_gold_turns']} cases): " + ", ".join(f"hit@{k} {r[f'hit@{k}']}" for k in (1, 3, 5, 10)),
        "",
    ]
    return "\n".join(lines)


def run_benchmark(
    benchmark: str, cases: list[dict[str, Any]], dataset: dict[str, Any], settings: dict[str, Any], out_dir: str, case_timeout: float
) -> int:
    """Run every case in its own child, then write the package and the scorecard."""
    from benchmarks.repro_metrics import METRIC_FNS

    started = time.time()
    rows = [_row(benchmark, c, run_with_hard_timeout(run_case, case_timeout, c, settings)) for c in cases]
    rows.sort(key=lambda r: str(r["unit_id"]))
    metrics = METRIC_FNS[benchmark](rows)
    killed = int(metrics["integrity"]["killed_or_crashed"])
    manifest = build_manifest(
        benchmark=benchmark,
        headline_claim=False,
        sampling=settings.get("sampling", f"{len(cases)} cases"),
        dataset=dataset,
        config=dict(settings),
        seeds={
            "rng": "none: option order and case order are fixed by the loader",
            "pythonhashseed": os.environ.get("PYTHONHASHSEED", "unset"),
        },
        adapter={"name": "memqa_mind_mem_recall", "version": "1", "source": "benchmarks/memqa_harness.py", "judge": JUDGE},
        embedder=None,
        k=int(settings["k"]),
        exclusions={"rule": "none: every case is scored; a killed case is scored wrong and counted", "excluded": 0, "eligible": len(cases)},
        run={
            "units_total": len(rows),
            "units_ok": len(rows) - killed,
            "units_killed_or_crashed": killed,
            "case_timeout_s": case_timeout,
            "wall_clock_s": round(time.time() - started, 2),
        },
        headline=metrics["headline"],
        commands={"recompute_metrics_from_raw_rows": f"python3 benchmarks/repro_verify.py package {out_dir}"},
        notes="Answerer and judge settings are in pinned.config and pinned.adapter.",
    )
    write_package(out_dir, manifest=manifest, raw_rows=rows, metrics=metrics, dataset=dataset, environment=environment_facts(()))
    card = render_scorecard(benchmark, metrics, settings, dataset).encode("utf-8")
    with open(os.path.join(out_dir, "scorecard.md"), "wb") as handle:
        handle.write(card)
    # The scorecard is hashed into the manifest too, so an edited card fails verification.
    manifest["artifacts"]["scorecard.md"] = {"sha256": sha256_bytes(card), "bytes": len(card), "run_to_run_stable": True}
    with open(os.path.join(out_dir, "manifest.json"), "wb") as handle:
        handle.write(canonical_json(manifest))
    print(f"{benchmark}: {metrics['headline']['as_text']} (killed/crashed {killed}) -> {out_dir}")
    return 0 if killed == 0 else 1


def add_common_args(ap: Any) -> None:
    ap.add_argument("--data-path", default="", help="local copy of the dataset file (skips the download)")
    ap.add_argument("--sha256", default="", help="pinned sha256 of the dataset file; a different file is refused")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max-chars", type=int, default=6000)
    ap.add_argument("--answerer", choices=["scripted", "llm"], default="llm")
    ap.add_argument("--answerer-model", default="mistral-small-latest")
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--case-timeout", type=float, default=DEFAULT_CASE_TIMEOUT_S)
    ap.add_argument("--out", required=True)


def settings_from(a: Any, sampling: str) -> dict[str, Any]:
    return {
        "k": a.k,
        "max_chars": a.max_chars,
        "answerer": a.answerer,
        "answerer_model": a.answerer_model if a.answerer == "llm" else "none",
        "temperature": 0,
        "max_tokens": a.max_tokens,
        "judge": JUDGE,
        "sampling": sampling,
    }


def describe(name: str, source: str, file_sha256: dict[str, str], cases: list[dict[str, Any]]) -> dict[str, Any]:
    """The dataset pins: file hashes and the hash of the normalised cases actually run."""
    desc = {
        "name": name,
        "source": source,
        "file_sha256": dict(sorted(file_sha256.items())),
        "cases": len(cases),
        "cases_sha256": content_hash(cases),
    }
    desc["content_sha256"] = content_hash({k: v for k, v in desc.items()})
    return desc


def stable_order(key: str, items: list[str]) -> list[int]:
    """A fixed permutation of option positions, derived from the case key (no RNG state)."""
    return sorted(range(len(items)), key=lambda i: hashlib.sha256(f"{key}\x00{items[i]}".encode()).hexdigest())
