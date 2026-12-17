# Copyright 2026 STARGA, Inc.
"""Every benchmark table that lists a mind-mem result carries a Raw-RAG row from the same run.

Today no table has one yet, so the tables are listed in ``PENDING``. The list
may only shrink:

* an entry that is not in the frozen ``ORIGINAL`` list fails (nothing may be
  added), and editing ``ORIGINAL`` itself fails its pinned hash;
* a listed table that now carries its Raw-RAG row fails until its entry is
  removed, and so does an entry whose table no longer exists;
* a result table that is neither listed nor carries a Raw-RAG row fails.
"""

from __future__ import annotations

import hashlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.raw_rag_tables import lists_mind_mem_result, result_tables, tables_in  # noqa: E402

# Frozen when this rule landed. Never edited: its hash is pinned below.
ORIGINAL = (
    "README.md::category | n | acc (>=50) | mean score#1",
    "README.md::category | n | acc (>=50) | mean score#2",
    "README.md::category | n | acc (>=50) | mean score#3",
    "README.md::system | locomo acc>=50 (full 10-conv, 1986q) | infrastructure | dependencies#1",
    "README.md::adapter | recallany@5 | recallall@5 (official) | mrr#1",
    "README.md::feature | mind-mem | mem0 | letta | zep/graphiti | engram | basic memory | openviking#1",
    "README.md::what we protect | how#1",
    "docs/benchmarks.md::categories 1–4, saved accuracy | full | dev | held-out#1",
    "docs/benchmarks.md::metric | score#1",
    "docs/benchmarks.md::category | n | acc>=50 | mean#1",
    "docs/benchmarks.md::system | locomo acc>=50 (full 10-conv, 1986q) | infrastructure | dependencies#1",
    "docs/benchmarks/2026-07-30-longmemeval-s-mind_mem.md::metric | @1 | @3 | @5 | @10#1",
    "docs/benchmarks/2026-07-30-longmemeval-s-mind_mem.md::type | n | any@5 | all@5 | mrr#1",
    "docs/benchmarks/2026-07-31-locomo-baseline-mind_mem.md::metric | @1 | @3 | @5 | @10#1",
    "docs/benchmarks/2026-07-31-locomo-baseline-mind_mem.md::category | n | any@5 | all@5 | mrr#1",
    "docs/benchmarks/2026-09-03-longmemeval-s-full-mind_mem-rep1.md::metric | @1 | @3 | @5 | @10#1",
    "docs/benchmarks/2026-09-03-longmemeval-s-full-mind_mem-rep1.md::type | n | any@5 | all@5 | mrr#1",
    "docs/benchmarks/2026-09-03-longmemeval-s-full-mind_mem-rep2.md::metric | @1 | @3 | @5 | @10#1",
    "docs/benchmarks/2026-09-03-longmemeval-s-full-mind_mem-rep2.md::type | n | any@5 | all@5 | mrr#1",
    "docs/benchmarks/2026-09-04-lme-ablation-PREREGISTRATION.md::arm | recallany@5 | recallall@5 | mrr#1",
    "docs/benchmarks/2026-09-05-lme-ablation-RESULTS.md:: | recallany@5 | recallall@5 | mrr#1",
    "docs/benchmarks/2026-09-07-external-chroma.md::system | recallany@5 | recallall@5 | mrr#1",
    "docs/benchmarks/2026-09-07-external-chroma.md::comparison | any@5 | all@5 | mrr#1",
    "docs/benchmarks/head-20260907/lme-mind_mem-head.md::metric | @1 | @3 | @5 | @10#1",
    "docs/benchmarks/head-20260907/lme-mind_mem-head.md::type | n | any@5 | all@5 | mrr#1",
)
ORIGINAL_SHA256 = "74c8d106cf82dcea3d91f2480c8561286844a5a4880b02b6fc0dd6d305e2eb90"

# Tables still waiting for their Raw-RAG row. Remove an entry when its table gets one.
PENDING = ORIGINAL


def _frozen_hash(entries) -> str:
    return hashlib.sha256("\n".join(sorted(entries)).encode("utf-8")).hexdigest()


def test_the_pending_list_may_only_shrink():
    assert _frozen_hash(ORIGINAL) == ORIGINAL_SHA256, "ORIGINAL is frozen; shrink PENDING instead"
    assert len(set(PENDING)) == len(PENDING), "PENDING lists a table twice"
    added = sorted(set(PENDING) - set(ORIGINAL))
    assert not added, f"tables may not be added to PENDING: {added}"


def test_listed_tables_still_lack_their_raw_rag_row():
    tables = {t.table_id: t for t in result_tables()}
    gone = sorted(set(PENDING) - set(tables))
    assert not gone, f"remove these PENDING entries, their tables no longer exist: {gone}"
    filled = sorted(tid for tid in PENDING if tables[tid].has_raw_rag_row)
    assert not filled, f"these tables now carry a Raw-RAG row; remove them from PENDING: {filled}"


def test_every_other_result_table_carries_a_raw_rag_row():
    missing = sorted(f"{t.table_id} (line {t.line})" for t in result_tables() if t.table_id not in PENDING and not t.has_raw_rag_row)
    assert not missing, f"tables that list a mind-mem result with no Raw-RAG row from the same run: {missing}"


CARD = """# run

| type | n | any@5 | mrr |
|---|---|---|---|
| multi-session | 3 | 1.0 | 0.9 |

```
| metric | score |
|---|---|
| inside a fence | 1 |
```

| client | mode |
|---|---|
| a | b |
"""


def test_the_scanner_finds_metric_tables_and_skips_fences_and_other_tables():
    found = list(tables_in(CARD, "docs/benchmarks/x-mind_mem.md"))
    assert [t.header for t in found] == ["type | n | any@5 | mrr", "client | mode"]
    assert [lists_mind_mem_result(t) for t in found] == [True, False]
    assert not found[0].has_raw_rag_row


def test_a_raw_rag_row_is_recognised_and_other_systems_scorecards_are_not_counted():
    with_row = CARD.replace(
        "| multi-session | 3 | 1.0 | 0.9 |", "| multi-session | 3 | 1.0 | 0.9 |\n| Raw-RAG (config abc) | 3 | 0.9 | 0.8 |"
    )
    assert next(tables_in(with_row, "docs/benchmarks/x-mind_mem.md")).has_raw_rag_row
    other = next(tables_in(CARD, "docs/benchmarks/x-bm25_baseline.md"))
    assert not lists_mind_mem_result(other)
