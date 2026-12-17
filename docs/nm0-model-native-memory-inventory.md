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

Every branch of this repository was compared with `main` for source files that exist only
on the branch and touch an NM part.

| Branch | File only on the branch | NM part | Disposition |
|---|---|---|---|
| `autoresearch-recompact/jul10`, `salvage/autoresearch-recompact/jul10` | `src/mind_mem/fold_attestation.py` | Group H recompaction (attestation of a fold) | Landed or re-gated by its owner on its own item. NM does not re-plan it and does not depend on it. |
| the same two branches | `tiered_memory.py`, `tier_recall.py`, `v4/tier_memory.py`, `v4/eviction.py`, `v4/consolidation_worker.py` | Tier axis | Deleted on `main` on purpose by RA.0. They stay deleted; NM uses `memory_tiers.MemoryTier`. |

No other branch holds source that covers an NM part.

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
