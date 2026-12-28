#!/usr/bin/env python3
# Copyright 2026 STARGA, Inc.
"""Build the synthetic workspace and query set for the recall stage trace.

The output is byte-identical on every run and every host, so two jobs that
build it separately hash the same inputs. Nothing here is a dataset: the
corpus is a few lines of invented text, written by this script.

Every vector has 16 non-zero components of +0.25 or -0.25 in 32 dimensions,
so every dot product and every norm is exact in binary64 and no summation
order, FMA or kernel can change a bit of a cosine.

Usage: build_stage_trace_fixture.py --out DIR [--lexical fts5|scan]
writes DIR/workspace/ and DIR/queries.json.
"""

from __future__ import annotations

import argparse
import json
import os

DIM = 32
SCORING_INSTANT = "2026-06-01"

# (id, statement, status, date, vector seed). Two pairs are deliberate exact
# ties: D-01/D-02 share text, status and date (a lexical tie); D-05/D-06 share
# a vector, status and date (a dense tie). D-09 is withheld and lexically
# reachable; D-10 is withheld and shares no word with any query.
BLOCKS: tuple[tuple[str, str, str, str, int], ...] = (
    ("D-20260101-001", "harbour lantern repair schedule", "active", "2026-01-05", 1),
    ("D-20260101-002", "harbour lantern repair schedule", "active", "2026-01-05", 2),
    ("D-20260101-003", "orchard irrigation pump inspection", "active", "2026-01-09", 3),
    ("D-20260101-004", "orchard ladder storage rule", "todo", "2026-02-02", 4),
    ("D-20260101-005", "glacier survey camera budget", "active", "2026-02-11", 5),
    ("D-20260101-006", "meadow fence painting order", "active", "2026-02-11", 5),
    ("D-20260101-007", "lantern wick supplier change", "pending", "2026-03-01", 7),
    ("D-20260101-008", "glacier survey route closure", "superseded", "2026-03-04", 8),
    ("D-20260101-009", "harbour crane permit draft", "quarantined", "2026-03-08", 9),
    ("D-20260101-010", "quiet basement shelving note", "quarantined", "2026-03-10", 10),
    ("D-20260101-011", "pump pressure valve replacement", "active", "2026-03-15", 11),
    ("D-20260101-012", "camera tripod loan policy", "doing", "2026-04-01", 12),
    ("D-20260101-013", "fence post timber delivery", "active", "2026-04-03", 13),
    ("D-20260101-014", "irrigation timer battery swap", "active", "2026-04-07", 14),
    ("D-20260101-015", "route marker paint colour", "active", "2026-04-12", 15),
    ("D-20260101-016", "supplier invoice archive rule", "active", "2026-04-20", 16),
)

# (qid, text, vector seed). q05 shares no word with D-09 or D-10, and its
# vector is D-10's, so only the dense leg reaches a withheld block there.
QUERIES: tuple[tuple[str, str, int], ...] = (
    ("q01", "harbour lantern repair", 2),
    ("q02", "glacier survey camera", 5),
    ("q03", "orchard irrigation pump", 11),
    ("q04", "harbour crane permit", 9),
    ("q05", "timber delivery fence", 10),
    ("q06", "supplier invoice lantern wick", 16),
    ("q07", "route marker glacier", 15),
    ("q08", "camera tripod policy", 1),
)

#: The index and the configuration name the same model: a search refuses an index of another one.
MODEL = "stage-trace-fixture"

# (qid, text, near seed, far seed). Each vector leans toward the block of its
# near seed and shares 9 of 16 signs with the other, so the two tied lexical
# hits D-01 and D-02 come first and second in the dense leg, in the order that
# crosses their lexical order: one of the two then makes an exact tie at fuse
# for each lexical leg (fts5 breaks the lexical tie D-01 first, scan D-02).
BLENDED: tuple[tuple[str, str, int, int], ...] = (
    ("q09", "repair schedule", 2, 1),
    ("q10", "repair schedule notes", 1, 2),
)


def vector(seed: int) -> list[float]:
    """16 non-zero components of +-0.25 at seed-chosen positions, from integer arithmetic only."""
    out = [0.0] * DIM
    # An odd step visits all 32 positions, so the walk always places 16.
    pos, step, state = seed % DIM, 2 * (seed % 16) + 1, seed * 2654435761 % 4294967296
    placed = 0
    while placed < 16:
        if out[pos] == 0.0:
            state = (state * 1103515245 + 12345) % 2147483648
            out[pos] = 0.25 if (state >> 16) & 1 else -0.25
            placed += 1
        pos = (pos + step) % DIM
    return out


def blend(near: int, far: int) -> list[float]:
    """+-0.25 at 16 positions: both vectors' agreed signs, then 7 of *near*'s own and 5 of *far*'s own."""
    a, b = vector(near), vector(far)
    agreed = [i for i in range(DIM) if a[i] and a[i] == b[i]]
    own_a = [i for i in range(DIM) if a[i] and not b[i]]
    own_b = [i for i in range(DIM) if b[i] and not a[i]]
    out = [0.0] * DIM
    for i in agreed:
        out[i] = a[i]
    for i in own_a[:7]:
        out[i] = a[i]
    for i in own_b[:5]:
        out[i] = b[i]
    return out


def _config(lexical: str) -> dict:
    off = {"enabled": False, "auto_enable": False}
    return {
        "recall": {
            "backend": "scan",
            "vector_enabled": True,
            "provider": "local",
            "model": MODEL,
            "auto_build_index": lexical == "fts5",
            "query_expansion": dict(off),
            "cross_encoder": dict(off),
            "retrieval": {"query_decomposition": dict(off)},
        }
    }


def build(out: str, lexical: str = "fts5") -> tuple[str, str]:
    """Write the workspace and the query set under *out*; return their paths."""
    if lexical not in ("fts5", "scan"):
        raise ValueError(f"lexical must be fts5 or scan, not {lexical!r}")
    ws = os.path.join(out, "workspace")
    os.makedirs(os.path.join(ws, "decisions"), exist_ok=True)
    lines: list[str] = []
    for bid, text, status, day, _seed in BLOCKS:
        lines += [f"[{bid}]", "Type: Decision", f"Statement: {text}", f"Status: {status}", f"Date: {day}", ""]
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
    with open(os.path.join(ws, "mind-mem.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(_config(lexical), fh, indent=2, sort_keys=True)
        fh.write("\n")
    index = {
        "schema": 1,
        "model": MODEL,
        "dimension": DIM,
        "blocks": [
            {"_id": b, "type": "decision", "excerpt": t, "file": "decisions/DECISIONS.md", "line": 1, "status": s, "date": d}
            for b, t, s, d, _ in BLOCKS
        ],
        "embeddings": [vector(seed) for *_, seed in BLOCKS],
    }
    os.makedirs(os.path.join(ws, ".mind-mem-vectors"), exist_ok=True)
    from mind_mem.recall_vector import local_index_file

    with open(local_index_file(ws, ".mind-mem-vectors"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(index, fh, indent=2, sort_keys=True)
        fh.write("\n")
    qpath = os.path.join(out, "queries.json")
    queries = {
        "scoring_instant": SCORING_INSTANT,
        "limit": 10,
        "queries": [{"qid": q, "text": t, "vector": vector(seed)} for q, t, seed in QUERIES]
        + [{"qid": q, "text": t, "vector": blend(n, f)} for q, t, n, f in BLENDED],
    }
    with open(qpath, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(queries, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return ws, qpath


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--lexical", choices=("fts5", "scan"), default="fts5")
    args = ap.parse_args()
    ws, qpath = build(args.out, args.lexical)
    print(f"workspace: {ws}\nqueries: {qpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
