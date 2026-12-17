#!/usr/bin/env python3
"""Independent double-precision reference for memory contract v1 (Group U.1).

Reads the shared parity corpus and produces the golden digests every
implementation must reproduce byte for byte:

* one SHA-256 per block over its canonical content (id, statement, status, tags);
* one SHA-256 over the lex-sorted adjacency state, each row being
  ``[subject, predicate, object, provenance]``;
* the Top-K vector ids per query, and one SHA-256 per Top-K list.

Top-K uses the canonical comparator: cosine similarity in IEEE double
precision, descending score, ascending stable id on ties, and the query's
filter applied before admission (a filtered vector never takes a slot).

This file imports nothing from ``mind_mem``. It is the reference, not a
consumer: the goldens are produced from it once and then frozen.

Usage::

    python3 scripts/memory_contract_reference.py --check   # exit 0 when goldens match
    python3 scripts/memory_contract_reference.py --write   # regenerate (only for a new contract version)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "tests" / "fixtures" / "memory_contract_v1" / "corpus.json"
GOLDENS = ROOT / "tests" / "fixtures" / "memory_contract_v1" / "goldens.json"
U64_MAX = 2**64 - 1


def canonical_bytes(value: Any) -> bytes:
    """The one serialisation every digest in the contract is taken over."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def block_content(block: dict[str, Any]) -> dict[str, str]:
    return {key: str(block[key]) for key in ("id", "statement", "status", "tags")}


def adjacency_rows(edges: list[dict[str, Any]]) -> list[list[str]]:
    return sorted([str(e["subject"]), str(e["predicate"]), str(e["object"]), str(e["provenance"])] for e in edges)


def _is_f32(value: float) -> bool:
    return float(struct.unpack("<f", struct.pack("<f", value))[0]) == value


def validate(corpus: dict[str, Any]) -> None:
    """Refuse a corpus the contract cannot state: non-f32 values, bad ids, bad widths."""
    width = int(corpus["vector_dimension"])
    seen_ids: set[int] = set()
    for block in corpus["blocks"]:
        vid = block["vector_id"]
        if not isinstance(vid, int) or isinstance(vid, bool) or not 0 <= vid <= U64_MAX:
            raise ValueError(f"vector id {vid!r} is not a u64")
        if vid in seen_ids:
            raise ValueError(f"vector id {vid} repeats")
        seen_ids.add(vid)
        vector = block["vector"]
        if len(vector) != width:
            raise ValueError(f"vector {vid} has width {len(vector)}, expected {width}")
        if not all(isinstance(x, float) and math.isfinite(x) and _is_f32(x) for x in vector):
            raise ValueError(f"vector {vid} holds a value that is not an exact finite f32")
    for query in corpus["queries"]:
        if len(query["vector"]) != width or not all(_is_f32(float(x)) for x in query["vector"]):
            raise ValueError(f"query {query['name']} is not an f32 vector of width {width}")
        if query["filter"] not in corpus["filters"]:
            raise ValueError(f"query {query['name']} names an unknown filter")


def cosine(a: list[float], b: list[float]) -> float:
    dot = math.fsum(x * y for x, y in zip(a, b))
    na = math.sqrt(math.fsum(x * x for x in a))
    nb = math.sqrt(math.fsum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def order_key(pair: tuple[float, int]) -> tuple[float, int]:
    """The canonical comparator: descending score, then ascending stable id."""
    return (-pair[0], pair[1])


def admitted(block: dict[str, Any], rule: dict[str, list[str]]) -> bool:
    return all(str(block.get(field)) in allowed for field, allowed in rule.items())


def top_k(corpus: dict[str, Any], query: dict[str, Any]) -> list[int]:
    rule = corpus["filters"][query["filter"]]
    scored = [
        (cosine([float(x) for x in query["vector"]], block["vector"]), int(block["vector_id"]))
        for block in corpus["blocks"]
        if admitted(block, rule)
    ]
    scored.sort(key=order_key)
    return [vid for _, vid in scored[: int(query["k"])]]


def goldens(corpus: dict[str, Any], corpus_bytes: bytes) -> dict[str, Any]:
    validate(corpus)
    rows = adjacency_rows(corpus["edges"])
    tops = {q["name"]: top_k(corpus, q) for q in corpus["queries"]}
    return {
        "contract": corpus["contract"],
        "corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
        "comparator": "cosine-f64 desc, stable id asc on ties, filter before admission",
        "blocks": {b["id"]: sha256(block_content(b)) for b in corpus["blocks"]},
        "adjacency_sha256": sha256(rows),
        "topk": tops,
        "topk_sha256": {name: sha256(ids) for name, ids in tops.items()},
    }


def render(gold: dict[str, Any]) -> str:
    return json.dumps(gold, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="fail unless the frozen goldens are reproduced exactly")
    mode.add_argument("--write", action="store_true", help="write the goldens file")
    args = parser.parse_args(argv)
    corpus_bytes = CORPUS.read_bytes()
    text = render(goldens(json.loads(corpus_bytes.decode("utf-8")), corpus_bytes))
    if args.write:
        GOLDENS.write_text(text, encoding="utf-8")
        print(f"wrote {GOLDENS.relative_to(ROOT)}")
        return 0
    if GOLDENS.read_text(encoding="utf-8") != text:
        print("memory contract reference: goldens NOT reproduced", file=sys.stderr)
        return 1
    print("memory contract reference: every golden reproduced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
