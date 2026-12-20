# NM0 — Inventory, rights and baseline plan for optional model-native memory

This document is the NM0 row of "Group NM — Optional model-native memory research" in
`ROADMAP.md`. It is written first and holds no code. It changes no default, adds no
dependency and makes no claim about native memory. Every state below was read on
`main` at `c194bdad`.

MIND-Mem stays a standalone, local-first governed memory product. Native memory, if it
is ever built, is an optional derived cache and provider behind its own extra and a
default-off flag. It is never a source of truth and never a way around review, ACLs,
revocation or the served-set receipts.

## 1. The long-context overlap (the open question NM absorbs)

Facts at `c194bdad`:

- `v4.long_context_recall` is declared in `src/mind_mem/v4/feature_flags.py` with a
  `max_tokens` tunable, and `src/mind_mem/v4/flag_registry.py` records it as
  unimplemented: nothing reads `max_tokens`.
- The module that `src/mind_mem/v4/__init__.py` names for it,
  `v4.long_context_recall`, does not exist, and no `mode="long_context"` value is
  accepted anywhere in `src/`. No commit in the history ever added either.
- The v4.0 box "Long-context recall mode" in `ROADMAP.md` is ticked with the text
  "`mode="long_context"` ships in the recall API". That text does not match the code.
  This document does not change that box; the mismatch is listed in section 7 for its
  own correction.
- `v4.context_budget` is wired. With the flag on, the recall pack in
  `src/mind_mem/mcp/tools/recall.py` sizes its budget to the real context window of the
  named model (`tracking.resolve_pack_budget`), clamps a larger `max_tokens` to that
  window, reports the decision in a `context_budget` section, and leaves an unknown
  model unclamped with `model_known: false`. With the flag off the pack is unchanged.

Resolution:

1. There is one pack budget: the `context_budget` path. No second budget constant and
   no second packer is added for long context.
2. `long_context_recall` stays declared and unimplemented. It is not deleted. If NM2
   or a later item needs a long-context recall mode, that mode reads the window that
   `context_budget` resolves; it does not read its own `max_tokens`.
3. A long-context mode that changes what recall returns (more blocks, a different
   order, a derived summary) is input-changing. It lands default off, with a test that
   the flag-absent recall and render bytes equal a value pinned from its base commit.
4. Any bounded working summary that a long-context mode adds follows NM5.1: it is
   rebuilt from exact source records, it never replaces them, and deletion of a source
   span reaches every summary derived from it.

## 2. What already covers each NM part

| NM part | Existing item or code that covers it | State at `c194bdad` | What NM reuses, and the gap |
|---|---|---|---|
| Tier axis for promotion and decay of native state (NM3) | 4-Tier Memory Consolidation boxes; Group RA.0 (one tier axis), `src/mind_mem/memory_tiers.py` (`MemoryTier`) | Tier 0 to 3 shipped; strength decay, auto-promotion and tier-aware retrieval open; RA.0 shipped and ratcheted by `tests/test_tier_axis_collapse.py` | NM state uses the one `MemoryTier` ladder. NM adds no tier axis, no tier store and no tier boost. |
| Compressed text state (NM3) | Group H text recompaction, `src/mind_mem/recompaction.py`, `src/mind_mem/recompact_cli.py` | Iterative re-compression shipped | A compressed per-turn state is a derived artefact of the same kind: rebuilt from raw source blocks, never the source of truth. NM adds no second recompaction path. |
| Bounded active cache (NM3) | Group J client-side anticipation cache, `src/mind_mem/prefetch.py`, `src/mind_mem/tool_output/` | Anticipation-cache consumer and tool-output offload store shipped | The active cache follows the Group J rules: entries keyed on the governed-ledger head and a served-set record of each serve. NM adds no second cache rule. |
| Vector codec for state (NM2, NM3) | "Quantized prefix cache" box (`src/mind_mem/prefix_cache.py`, `src/mind_mem/turbo_quant.py`); "A trained codebook for the compressed vector index" (`src/mind_mem/v4/pq.py`) | Prefix cache box open (its earlier tick was retracted: the cache holds responses, not embeddings); codebook item Proposed; `v4.pq` off by default | One vector codec: the existing `v4.pq` hook, trained as the codebook item says. NM adds no new codec. |
| Evidence of each served state (NM2, NM5) | Group RE, `docs/specs/retrieval-receipt-contract.md`; served-set ledger, `src/mind_mem/served_ledger.py` | RE draft specification; served ledger shipped | Every native leg is attested through the existing served-set receipt. NM adds no receipt format. |
| Model loading, cold start and fallback (NM2) | `src/mind_mem/causal_lm_loader.py` (`load_causal_lm`); Group W (W.1 to W.3) | Loader shipped; Group W Proposed | NM2 loads models through `load_causal_lm` and follows Group W for cold start, fallback and leg attestation. |
| Benchmark harnesses and the pinned candidate list (NM1, NM4, NM5) | "Two more memory benchmarks and a fixed-candidate rerank test" (2026-11-26); `benchmarks/repro_verify.py` | Item Proposed and in progress on its own track; `repro_verify.py` shipped | NM reuses those harnesses, the pinned fixed-candidate list and the raw-row format that `repro_verify.py` recomputes. NM adds no benchmark registry. |
| Paired verdict (NM4) | "A 'not worse' verdict for paired benchmarks" (2026-11-23) | Proposed, in progress on its own track | NM4 uses that verdict for every arm. |
| Plain-retrieval arm (NM4) | "A plain-retrieval baseline beside every memory number" (2026-10-28) | Proposed, in progress on its own track | The plain-retrieval row stands beside every native number. |
| Utility per context token (NM5) | Group L, L1 "Recall utility per context token" | Open | NM5 reports L1's metric when L1 lands; it defines no second utility metric. |
| Native kernels (NM6) | Pure-MIND Core Port and its promotion rules | Long-horizon | A native kernel enters only by the port rules: byte-identical to the Python reference, CI compile-and-execute gate, Python fallback, default off. |
| Long-context mode | v4.0 "Long-context recall mode"; `v4.context_budget` | See section 1 | Absorbed by section 1. |

NM adds no new codec, receipt format, recency rule, benchmark registry or model-training
path.

## 3. Unmerged branch work

On 2026-12-20 every branch of this repository (160, fetched with full history) was
compared with `main` at `c194bdad` for Python files under `src/`, `bench/` and
`benchmarks/` that exist on the branch and not on `main` (120 files), and each such file
was read for the NM part it touches. Branches that carry the same commits under a second
name are covered by the row of their `mm/` name. The survey is a point in time: a branch
made later is not in it.

| Branch | File only on the branch | NM part | Disposition |
|---|---|---|---|
| the July 2026 recompaction research branch and its salvage copy | `fold_attestation.py` | Compressed text state (NM3): attestation of a Group H fold | Landed or re-gated by its owner on its own item. NM does not re-plan it and does not depend on it. |
| the July 2026 recompaction research branch and its salvage copy, `roadmap/retrieval-attribution` | `bench/recompaction_bench.py` | Compressed text state (NM3): the fact-retention score of recompaction | Lands on the Group H item if at all. NM reuses that score for its compressed state if it lands; NM adds no benchmark registry. |
| the July 2026 recompaction research branch and its salvage copy, `roadmap/retrieval-attribution`, `fix/recall-recursion-observability-safety`, `fix/security-scanning-181-189` | `tiered_memory.py`, `tier_recall.py`, `v4/tier_memory.py`, `v4/eviction.py`, `v4/consolidation_worker.py` | Tier axis | Deleted on `main` on purpose by RA.0. They stay deleted; NM uses `memory_tiers.MemoryTier`. |
| `chore/v3.9-retrain-prep`, `feat/v3.10-mcp-wrapping`, `feat/v3.10-on-main`, `feat/v3.9-http-transport`, `feat/v3.9.1-mcp-wrapping`, `fix/ghas-path-injection`, `fix/no-skipped-checks`, `release/v3.9.0` | `tiered_memory.py`, `tier_recall.py` | Tier axis | As the row above: deleted on `main` by RA.0, and they stay deleted. |
| `fix/evidence-executes-gate-20260909` | `served_outcome_join.py` | Evidence of each served state (NM2, NM5): the outcome side of the served/outcome join (RA.1) | Lands or is re-gated on RA.1. When it lands, NM joins outcomes through it; NM adds no join of its own. The other twelve files only on this branch touch no NM part. |
| `mm/wave-b-a` | `receipt_identity.py`, `receipt_occurrences.py`, `access_counters.py` | Evidence of each served state (NM2, NM5): RE.2 occurrence receipts and the RA.1 served and credited counters | Lands on RE.2 and RA.1. Native legs are attested through those receipts once they land; NM adds no receipt format and no counter. |
| `mm/l3899-sealed-index-wave-a`, `mm/l3899-graph-rows`, `roadmap/wave-a-20261217` | `mcp/tools/consolidation_tier.py` | Tier axis: a read-only tier filter over `MemoryTier` | Uses the one tier axis. NM needs nothing from it. |
| the same three branches | `model_gate_store.py`, `model_gate_override.py`, `model_promotion.py`, `model_promotion_ledger.py`, `model_shapes.py`, `model_weight_scan.py`, `mm_cli_audit_model.py` | Model loading (NM2): the load gate, weight promotion and checkpoint checks for local models | Land with their own rows. NM2 loads a local model only through `load_causal_lm` and the load gate as they stand on `main` when NM2 is built. |
| `mm/wave-b-c` | `recent_window.py` | Recency: an opt-in recent-window recall arm | Lands on its own row. NM adds no recency rule; its arms take recall as it stands. |
| `mm/wave-b-c` | `benchmarks/repro_membench.py`, `benchmarks/repro_personamem.py`, `benchmarks/repro_metrics_qa.py`, `benchmarks/memqa_harness.py`, `benchmarks/rerank_fixed.py`, `benchmarks/longmemeval_disclosure.py`, `benchmarks/locomo_judge_report.py` | Benchmark harnesses (NM1, NM4, NM5): MemBench, PersonaMem, the fixed-candidate rerank test and the LongMemEval and LoCoMo reports | Land on "Two more memory benchmarks and a fixed-candidate rerank test" and their own rows. NM runs its arms on these harnesses once they land; NM adds no benchmark registry. |
| `mm/wave-b-c` | `benchmarks/raw_rag_baseline.py`, `benchmarks/raw_rag_select.py`, `benchmarks/raw_rag_gate.py`, `benchmarks/raw_rag_tables.py` | Plain-retrieval arm (NM4): the Raw-RAG baseline, its selection step, its default gate and the table check | Land on "A plain-retrieval baseline beside every memory number". NM4's plain-retrieval row is this baseline; NM adds no second one. |
| `mm/wave-b-c` | `benchmarks/own_corpus_recall.py`, `benchmarks/bench_arms.py` | Compressed text state (NM3) and the recency arm: before/after recall on recompaction, and the wiring of the two opt-in A/B arms | Land on their own rows. NM reuses the before/after recall check for its compressed state. |
| `mm/l3899-sealed-index-wave-a`, `mm/l3899-graph-rows`, `roadmap/wave-a-20261217` | `bench/ab_margins.py` | Paired verdict (NM4): the frozen non-inferiority margin file of the "not worse" verdict | Lands on "A 'not worse' verdict for paired benchmarks". NM4 uses those margins for every arm and sets none of its own. |
| `mm/wave-b-a` | `benchmarks/receipt_matrix.py`, `benchmarks/receipt_matrix_check.py` | Evidence of each served state (NM2, NM5): the RE.4 receipt matrix and its budget check | Lands on RE.4. NM measures its receipts with this matrix once it lands. |
| `fix/delete-reaches-derived-blocks` | `derivation_closure.py`, `derivation_sources.py`, `derivation_corpora.py` | Deletion that reaches derived state (NM5.1): an erase reaches every block derived from what it erases | Lands on its own row. NM5.1 deletes through this closure once it lands and adds no deletion path of its own. |

The other files only on a branch touch no NM part.

## 4. Rights record

Each check below is separate. None is done by this document. NM1 does not start until
checks R1 to R3 are recorded and check R4 has an answer from its holder.

| Check | What it records | Holder | State |
|---|---|---|---|
| R1 — code licence | The licence of the reference method's published code, and whether reproduction may copy, adapt or only re-implement it | maintainers | open |
| R2 — weight licence | The licence of each model that NM1 to NM5 would load, and whether its use and any derived state may be shipped | maintainers | open |
| R3 — dataset licence | The licence of each dataset that NM5 names (LoCoMo, LongMemEval, MemBench, PersonaMem), and whether its data may be committed or only downloaded at run time with a recorded hash | maintainers | open |
| R4 — patent exposure | Whether the method is covered by a patent or a pending application that limits use or distribution | owner (a legal judgement) | open |

Where a licence does not allow a file in this repository, the harness downloads at run
time, checks the hash and commits no data. Where R4 limits use, NM stays research only.

## 5. Baseline plan

The plan fixes what NM1 to NM5 compare, before any of them runs.

- **One matched setup.** One supported local model, one dataset split, one machine, one
  pinned revision of each. Every arm runs on the same three. The machine, the model
  revision and the dataset hash are written in every result row.
- **Arms.** (1) plain retrieval (the baseline item of 2026-10-28); (2) external-only:
  today's governed hybrid recall with its default flags; (3) native-only; (4) hybrid:
  lexical, graph, vector and native together. Arms 1 and 2 run first and are the
  baseline; arms 3 and 4 run only after NM2 and NM3 exist.
- **Budgets.** Each native arm names its compression budget and its routing budget. A
  sweep covers at least the smallest and the largest budget that fit the machine.
- **Fallback and abstention.** Every arm keeps exact-source fallback and abstention. A
  native leg that errors falls back to ordinary recall and the result row says so.
- **Scores.** Retrieval quality and answer quality are two separate scores. Each arm is
  compared with arm 2 by the paired "not worse" verdict, and arm 1 stands beside it.
- **Costs.** Cold and warm latency, GPU-resident size, total store size, RSS, VRAM and
  disk, and utility per context token (Group L1) when it lands. All failures are
  counted, not dropped.
- **Rows.** Raw rows are committed in the format that `benchmarks/repro_verify.py`
  recomputes. A result that a third party cannot rerun from the repository and public
  inputs does not count.
- **Labels.** No benchmark label, gold answer or held-out question reaches a model or a
  prompt.
- **Scores in evidence.** A score that enters evidence is fixed-point, ties break on the
  lower chunk id, and no cross-provider bit-identity claim is made without proof.

## 6. Order

1. NM0 (this document).
2. R1 to R4 recorded.
3. NM2 provider contract and NM3 reference path, default off.
4. NM1 reference reproduction, if R1 to R3 allow it and a supported model fits the
   machine. If not, NM1 stays a ready harness with a `NOT_RUN` result line that names
   what is missing.
5. NM4 and NM5 on the harnesses above, only after NM1.
6. NM6 only by the port rules.

## 7. Findings for other items

- The v4.0 box "Long-context recall mode" claims a `mode="long_context"` value that does
  not exist in `src/` (section 1). Its correction belongs to that box, not to NM.
- `src/mind_mem/v4/__init__.py` names a `v4.long_context_recall` module that does not
  exist.
