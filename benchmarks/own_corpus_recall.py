# Copyright 2026 STARGA, Inc.
"""Before/after recall on our own corpus: does re-compaction keep what recall finds?

The fact-retention bench measures whether a merged block keeps the facts; this
harness measures end-to-end recall. It never touches the corpus it is given:
the corpus (a read-only exported copy of a governed workspace, never a live
store) is copied into a temporary directory, its tree hash is taken before and
checked after, and every change happens in the copy.

Steps:

1. ``before``: recall each gold query (``--queries``: JSON lines of
   ``{"qid", "query", "gold_ids"}``) over the copy, active blocks only.
2. Re-compact each cluster (``--clusters``: ``{"clusters": [[id, ...], ...]}``)
   with the chosen compressor. A converged, changed rewrite is applied in the
   copy the way an approved proposal would land: the source blocks are marked
   superseded and one merged block, listing them under ``Supersedes``, is
   added. A cluster refused by the retention floor or by non-convergence is
   left as it was and counted.
3. ``after``: the same queries again. A merged block counts as a hit for a
   gold id it supersedes.

The report gives hit@k before and after, and the paired per-query table for
hit@5 judged two ways: the default-gate rule (after against before) and
non-regression with the margin declared in ``--margin`` before the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.raw_rag_gate import decide, non_regression  # noqa: E402

KS = (1, 3, 5, 10)
_HEADER = re.compile(r"^\[([A-Z]+-[A-Za-z0-9_.-]+)\]\s*$")


def tree_sha256(root: str) -> str:
    """One hash over every file's relative path and bytes, in sorted order."""
    h = hashlib.sha256()
    for dirpath, dirs, names in os.walk(root):
        dirs.sort()
        for name in sorted(names):
            path = os.path.join(dirpath, name)
            h.update(os.path.relpath(path, root).replace(os.sep, "/").encode("utf-8") + b"\0")
            with open(path, "rb") as handle:
                h.update(hashlib.sha256(handle.read()).digest())
    return h.hexdigest()


def load_queries(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for r in rows:
        if not r.get("qid") or not r.get("query") or not r.get("gold_ids"):
            raise ValueError(f"{path}: every query needs qid, query and gold_ids ({r!r})")
    return rows


def _md_files(root: str) -> list[str]:
    return sorted(os.path.join(d, n) for d, _s, names in os.walk(root) for n in names if n.endswith(".md"))


def read_blocks(root: str, ids: list[str]) -> list[dict[str, Any]]:
    from mind_mem.block_parser import parse_file

    found: dict[str, dict[str, Any]] = {}
    for path in _md_files(root):
        for block in parse_file(path):
            if block.get("_id") in ids:
                found[block["_id"]] = block
    missing = [i for i in ids if i not in found]
    if missing:
        raise ValueError(f"cluster names blocks that are not in the corpus: {missing}")
    return [found[i] for i in ids]


def apply_merge(root: str, source_ids: list[str], text: str, merged_id: str) -> None:
    """In the copy only: mark the sources superseded and add the merged block."""
    for path in _md_files(root):
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().split("\n")
        current, changed = None, False
        for i, line in enumerate(lines):
            m = _HEADER.match(line)
            if m:
                current = m.group(1)
            elif current in source_ids and line.startswith("Status:"):
                lines[i], changed = "Status: superseded", True
        if changed:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("\n".join(lines))
    target = os.path.join(root, "decisions", "DECISIONS.md")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(f"\n[{merged_id}]\nStatement: {' '.join(text.split())}\nStatus: active\nSupersedes: {', '.join(source_ids)}\n")


def run_queries(root: str, queries: list[dict[str, Any]], k: int) -> dict[str, list[str]]:
    from mind_mem.recall import recall

    return {q["qid"]: [str(h.get("_id", "")) for h in recall(root, q["query"], limit=k, active_only=True)] for q in queries}


def _hits(retrieved: list[str], gold: set[str], aliases: dict[str, set[str]]) -> dict[str, bool]:
    expanded = [aliases.get(r, set()) | {r} for r in retrieved]
    return {f"hit@{k}": any(e & gold for e in expanded[:k]) for k in KS}


def recompact_all(
    root: str, clusters: list[list[str]], compressor: Callable[[str, list[dict[str, Any]]], str]
) -> tuple[dict[str, set[str]], list[dict[str, Any]]]:
    from mind_mem.recompaction import NonConvergenceError, recompact_cluster

    aliases: dict[str, set[str]] = {}
    log = []
    for ids in clusters:
        blocks = read_blocks(root, ids)
        try:
            res = recompact_cluster(blocks, compressor=compressor)
        except (NonConvergenceError, ValueError) as exc:
            log.append({"cluster": ids, "outcome": "refused", "reason": str(exc)[:200]})
            continue
        if not res.changed:
            log.append({"cluster": ids, "outcome": "unchanged"})
            continue
        merged_id = f"RC-{res.output_digest[:12]}"
        apply_merge(root, ids, res.text, merged_id)
        aliases[merged_id] = set(ids)
        log.append({"cluster": ids, "outcome": "merged", "merged_id": merged_id, "iterations": res.iterations})
    return aliases, log


def run(
    corpus: str,
    queries: list[dict[str, Any]],
    clusters: list[list[str]],
    compressor: Callable[[str, list[dict[str, Any]]], str],
    margin: int,
) -> dict[str, Any]:
    source_hash = tree_sha256(corpus)
    work = tempfile.mkdtemp(prefix="own_corpus_")
    try:
        copy = os.path.join(work, "ws")
        shutil.copytree(corpus, copy)
        k = max(KS)
        before = run_queries(copy, queries, k)
        aliases, log = recompact_all(copy, clusters, compressor)
        after = run_queries(copy, queries, k)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if tree_sha256(corpus) != source_hash:
        raise RuntimeError("the source corpus changed during the run; it must be a read-only copy")
    rows = []
    for q in queries:
        gold = set(q["gold_ids"])
        rows.append(
            {
                "qid": q["qid"],
                "before": before[q["qid"]],
                "after": after[q["qid"]],
                "before_hits": _hits(before[q["qid"]], gold, {}),
                "after_hits": _hits(after[q["qid"]], gold, aliases),
            }
        )
    n = len(rows)
    b5 = {r["qid"]: r["before_hits"]["hit@5"] for r in rows}
    a5 = {r["qid"]: r["after_hits"]["hit@5"] for r in rows}
    return {
        "corpus_tree_sha256": source_hash,
        "queries": n,
        "clusters": log,
        "before": {f"hit@{k}": round(sum(r["before_hits"][f"hit@{k}"] for r in rows) / n, 6) for k in KS},
        "after": {f"hit@{k}": round(sum(r["after_hits"][f"hit@{k}"] for r in rows) / n, 6) for k in KS},
        "paired_hit@5": {"rule": decide(a5, b5), "non_regression": non_regression(a5, b5, margin)},
        "rows": rows,
    }


def main(argv: list[str] | None = None, compressor: Callable[[str, list[dict[str, Any]]], str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", required=True, help="a read-only exported copy of the governed workspace")
    ap.add_argument("--queries", required=True)
    ap.add_argument("--clusters", required=True)
    ap.add_argument("--compressor", choices=["echo", "ollama"], default="echo")
    ap.add_argument("--model", default=None)
    ap.add_argument("--margin", type=int, required=True, help="non-regression margin in queries, declared before the run")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if compressor is None:
        from mind_mem.recompact_cli import compressor_for

        compressor = compressor_for(a.compressor, a.model)
    with open(a.clusters, encoding="utf-8") as handle:
        clusters = json.load(handle)["clusters"]
    result = run(a.corpus, load_queries(a.queries), clusters, compressor, a.margin)
    result["settings"] = {
        "compressor": a.compressor,
        "model": a.model,
        "margin": a.margin,
        "recall": "mind-mem recall, active blocks only, limit 10",
    }
    with open(a.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True, indent=1)
        handle.write("\n")
    print(json.dumps({k: result[k] for k in ("before", "after")} | {"paired_hit@5": result["paired_hit@5"]["rule"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
