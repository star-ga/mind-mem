#!/usr/bin/env python3
"""Memory contract v1 gate (Group U.2): this repository reproduces the goldens.

Loads the shared parity corpus into a fresh temporary workspace and checks three
legs against the frozen goldens, byte for byte:

* recall: ``mm recall`` finds every corpus block, and the block content it
  returns (id, statement, status, tags) hashes to the golden block digest;
* graph: every corpus edge lands through the governed edge door, the graph query
  API reads the adjacency back with its provenance, and the lex-sorted state
  hashes to the golden adjacency digest;
* vector: the local vector backend returns the golden Top-K ids per query. The
  query embedding is the corpus vector itself; scoring, the status filter and
  the ordering are the backend's own.

Each leg reports ``pass``, ``fail`` or ``unverified``. A leg that raised, or that
matched nothing at all, is ``unverified`` and never counts as a pass. Exit codes:
0 every leg passed, 1 at least one leg failed, 2 nothing failed but at least one
leg is unverified.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "tests" / "fixtures" / "memory_contract_v1" / "corpus.json"
GOLDENS = ROOT / "tests" / "fixtures" / "memory_contract_v1" / "goldens.json"
QUERY_PREFIX = "memory-contract-query:"
VECTOR_MODEL = "memory-contract-v1"
INDEX_PATH = ".mind-mem-vectors"
PASS, FAIL, UNVERIFIED = "pass", "fail", "unverified"


def _sha(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@contextlib.contextmanager
def _workspace_env(workspace: str) -> Iterator[None]:
    previous = os.environ.get("MIND_MEM_WORKSPACE")
    os.environ["MIND_MEM_WORKSPACE"] = workspace
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("MIND_MEM_WORKSPACE", None)
        else:
            os.environ["MIND_MEM_WORKSPACE"] = previous


def build_workspace(root: str, corpus: dict[str, Any]) -> str:
    """A fresh workspace whose decisions file holds exactly the corpus blocks."""
    from mind_mem.init_workspace import init

    workspace = os.path.join(root, "workspace")
    with contextlib.redirect_stdout(io.StringIO()):
        init(workspace)
    lines = ["# Decisions", ""]
    for block in corpus["blocks"]:
        lines += [f"[{block['id']}]", f"Statement: {block['statement']}", f"Status: {block['status']}", f"Tags: {block['tags']}", ""]
    Path(workspace, "decisions", "DECISIONS.md").write_text("\n".join(lines), encoding="utf-8")
    return workspace


def recall_leg(workspace: str, corpus: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    from mind_mem import mm_cli

    mismatched: list[str] = []
    matched = 0
    with _workspace_env(workspace):
        for block in corpus["blocks"]:
            marker = block["statement"].split()[-1].rstrip(".")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                mm_cli.main(["recall", marker, "--limit", "50"])
            rows = [r for r in json.loads(out.getvalue() or "[]") if r.get("_id") == block["id"]]
            if not rows:
                mismatched.append(f"{block['id']}: not recalled")
                continue
            matched += 1
            row = rows[0]
            content = {"id": row["_id"], "statement": row.get("excerpt", ""), "status": row.get("status", ""), "tags": row.get("tags", "")}
            if _sha(content) != gold["blocks"][block["id"]]:
                mismatched.append(f"{block['id']}: content digest differs")
    if matched == 0:
        return {"status": UNVERIFIED, "detail": "recall matched no corpus block"}
    return {"status": FAIL if mismatched else PASS, "matched": matched, "mismatched": mismatched}


def graph_rows(workspace: str, corpus: dict[str, Any]) -> list[list[str]]:
    """Land every corpus edge through the governed door, then read the adjacency back."""
    from mind_mem.governance_gate import get_gate
    from mind_mem.knowledge_graph import KnowledgeGraph, edge_id

    gate = get_gate(workspace)
    if gate is None:
        raise RuntimeError("no governance gate for the workspace")
    kg = KnowledgeGraph(os.path.join(workspace, "memory-contract-kg.db"))
    try:
        for edge in corpus["edges"]:
            eid = edge_id(edge["subject"], edge["predicate"], edge["object"], edge["provenance"])
            content = json.dumps(edge, sort_keys=True)
            with gate.admit_edge(eid, content, block_ids=[edge["provenance"]], actor="memory-contract-gate"):
                kg.add_edge(edge["subject"], edge["predicate"], edge["object"], source_block_id=edge["provenance"])
        rows: list[list[str]] = []
        for subject in sorted({e["subject"] for e in corpus["edges"]}):
            rows += [[e.subject, e.predicate.value, e.object, e.source_block_id] for e in kg.edges_from(subject)]
        return sorted(rows)
    finally:
        kg.close()


def graph_leg(workspace: str, corpus: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    rows = graph_rows(workspace, corpus)
    if not rows:
        return {"status": UNVERIFIED, "detail": "graph query read back no edge"}
    ok = _sha(rows) == gold["adjacency_sha256"]
    return {"status": PASS if ok else FAIL, "edges": len(rows)}


def vector_backend(corpus: dict[str, Any]) -> Any:
    """The local vector backend, with the corpus query vectors as its query embeddings."""
    from mind_mem.recall_vector import VectorBackend

    queries = {QUERY_PREFIX + q["name"]: [float(x) for x in q["vector"]] for q in corpus["queries"]}

    class CorpusQueryVectors(VectorBackend):
        def embed(self, texts: list[str]) -> list[list[float]]:
            return [queries[text] for text in texts]

    config = {"provider": "local", "model": VECTOR_MODEL, "dimension": corpus["vector_dimension"], "index_path": INDEX_PATH}
    return CorpusQueryVectors(config)


def vector_leg(workspace: str, corpus: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    from mind_mem.recall_vector import canonical_local_index, save_local_index

    # Descending id order, so a correct Top-K cannot come from insertion order.
    ordered = sorted(corpus["blocks"], key=lambda b: -int(b["vector_id"]))
    rows = [
        {"_id": b["id"], "type": "decision", "excerpt": b["statement"], "file": "decisions/DECISIONS.md", "line": 0, "status": b["status"]}
        for b in ordered
    ]
    save_local_index(
        workspace, INDEX_PATH, canonical_local_index(VECTOR_MODEL, corpus["vector_dimension"], rows, [b["vector"] for b in ordered])
    )
    backend = vector_backend(corpus)
    vid = {b["id"]: int(b["vector_id"]) for b in corpus["blocks"]}
    differing: list[str] = []
    returned = 0
    for query in corpus["queries"]:
        rule = corpus["filters"][query["filter"]]
        if rule not in ({"status": ["active"]}, {}):
            return {"status": UNVERIFIED, "detail": f"filter {query['filter']} is not expressible by the local backend"}
        hits = backend.search(workspace, QUERY_PREFIX + query["name"], limit=int(query["k"]), active_only=bool(rule))
        returned += len(hits)
        ids = [vid[h["_id"]] for h in hits]
        if _sha(ids) != gold["topk_sha256"][query["name"]]:
            differing.append(f"{query['name']}: got {ids}, golden {gold['topk'][query['name']]}")
    if returned == 0:
        return {"status": UNVERIFIED, "detail": "vector backend matched zero queries"}
    return {"status": FAIL if differing else PASS, "queries": len(corpus["queries"]), "differing": differing}


LEGS: dict[str, Callable[[str, dict[str, Any], dict[str, Any]], dict[str, Any]]] = {
    "recall": recall_leg,
    "graph": graph_leg,
    "vector": vector_leg,
}


def run(corpus_path: Path = CORPUS, goldens_path: Path = GOLDENS) -> dict[str, Any]:
    corpus_bytes = corpus_path.read_bytes()
    corpus = json.loads(corpus_bytes.decode("utf-8"))
    gold = json.loads(goldens_path.read_text(encoding="utf-8"))
    report: dict[str, Any] = {"contract": gold.get("contract"), "legs": {}}
    if hashlib.sha256(corpus_bytes).hexdigest() != gold.get("corpus_sha256"):
        report["legs"]["corpus"] = {"status": FAIL, "detail": "corpus differs from the one the goldens were frozen from"}
    with tempfile.TemporaryDirectory(prefix="memory-contract-") as root:
        workspace = build_workspace(root, corpus)
        for name, leg in LEGS.items():
            try:
                report["legs"][name] = leg(workspace, corpus, gold)
            except Exception as exc:  # a crashed leg is unverified, never a pass
                report["legs"][name] = {"status": UNVERIFIED, "detail": f"{type(exc).__name__}: {exc}"}
    states = {leg["status"] for leg in report["legs"].values()}
    report["status"] = FAIL if FAIL in states else UNVERIFIED if UNVERIFIED in states else PASS
    return report


def imports_from(source: Path) -> bool:
    """Put *source* first on the import path and prove ``mind_mem`` loads from it."""
    sys.path.insert(0, str(source.resolve()))
    for name in [m for m in sys.modules if m == "mind_mem" or m.startswith("mind_mem.")]:
        del sys.modules[name]
    import mind_mem

    return Path(mind_mem.__file__ or "").resolve().is_relative_to(source.resolve())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--goldens", type=Path, default=GOLDENS)
    parser.add_argument("--source", type=Path, help="check the mind_mem package under this source directory")
    args = parser.parse_args(argv)
    if args.source is not None and not imports_from(args.source):
        print(json.dumps({"status": UNVERIFIED, "detail": f"mind_mem was not imported from {args.source}"}))
        return 2
    report = run(args.corpus, args.goldens)
    print(json.dumps(report, indent=2, sort_keys=True))
    return {PASS: 0, FAIL: 1}.get(report["status"], 2)


if __name__ == "__main__":
    sys.exit(main())
