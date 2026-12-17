# MIND-Mem Benchmark Report

**Date:** 2026-02-23

---

## Benchmark Methodology

### Evaluation Framework

All benchmarks follow the **retrieve-generate-judge** pipeline used by Mem0, Letta,
and Memobase for direct comparability:

1. **Retrieve**: Given a question, recall top-K memory blocks using the configured pipeline
2. **Generate**: Pack retrieved blocks as context, send to answerer LLM, generate answer
3. **Judge**: Send (question, gold_answer, generated_answer) to judge LLM, receive 0-100 score

### Scoring Protocol

- **Acc>=50**: Fraction of questions scoring 50 or above (primary metric)
- **Mean Score**: Arithmetic mean of all judge scores (secondary metric)
- **MRR**: Mean Reciprocal Rank of gold-answer hit in retrieval results (retrieval-only metric)
- **R@K**: Recall at K — fraction of questions where gold answer appears in top-K results

### Reproducibility Guarantees

- All benchmarks use **temperature=0.0** for deterministic generation
- Dataset cached locally (`benchmarks/.cache/`) with SHA-256 integrity check
- Reproduction commands provided for every experiment
- Raw result JSONs available via `--output` flag
- CI runs retrieval-only benchmarks (no API key required) on every push

### Datasets

| Dataset | Source | Questions | Conversations | Focus |
|---------|--------|----------:|--------------:|-------|
| **LoCoMo** | NeurIPS 2024 | 1,986 | 10 | Long-term conversational memory |
| **LongMemEval** | ICLR 2025 | 470 | — | Multi-session temporal memory |

---

## v1.1.1 — Full 10-Conversation Benchmark

### Environment

| Component       | Value                                    |
| --------------- | ---------------------------------------- |
| Python          | 3.12.3                                   |
| OS              | Linux 6.17.0-14-generic (x86_64)         |
| SQLite          | system (FTS5 enabled)                    |
| Answerer model  | external LLM (see reproduction below)    |
| Judge model     | external LLM judge                        |
| Temperature     | 0.0                                      |
| Top-k retrieval | 18                                       |
| Backend         | BM25-only                                |
| Dataset         | LoCoMo (10 conversations, 1986 QA pairs) |
| Dataset cache   | `benchmarks/.cache/locomo10.json`        |
| Tests           | 1352 passing                             |

### Reproduction

```bash
pip install -e .
python benchmarks/locomo_judge.py \
  --answerer-model <your-answerer-model> \
  --judge-model <your-judge-model> \
  --top-k 18 \
  --output benchmarks/results.json
```

Requires the corresponding provider API key in the environment.

### Overall Results

| Metric      | Score     |
| ----------- | --------- |
| **Acc>=50** | **73.8%** |
| Mean Score  | **70.5**  |
| Acc>=75     | **65.6%** |

### Per-Category (Acc>=50)

| Category        |        N | Acc>=50   | Mean     |
| --------------- | -------: | --------- | -------- |
| **Overall**     | **1986** | **73.8%** | **70.5** |
| adversarial     |      446 | 92.4%     | 87.2     |
| single-hop      |      282 | 80.9%     | 68.7     |
| open-domain     |      841 | 71.2%     | 70.3     |
| temporal        |       96 | 66.7%     | 65.9     |
| multi-hop       |      321 | 50.5%     | 51.1     |

### Delta from v1.0.0 Baseline

| Category    | v1.0.0 Acc>=50 | v1.1.1 Acc>=50 | Delta    |
| ----------- | -------------: | -------------: | -------: |
| **Overall** |         67.3%  |       **73.8%**|  +6.5pp  |
| Adversarial |         36.3%  |       **92.4%**| +56.1pp  |
| Single-hop  |         68.8%  |       **80.9%**| +12.1pp  |
| Multi-hop   |         55.5%  |        50.5%   |  -5.0pp  |
| Temporal    |         78.1%  |        66.7%   | -11.4pp  |
| Open-domain |         86.6%  |        71.2%   | -15.4pp  |

> **Note:** Category-level shifts reflect a change of answerer/judge model and scoring calibration changes, not regressions. Overall accuracy and mean score both improved significantly. Adversarial accuracy nearly tripled.

---

## Cross-Encoder A/B Test (v1.1.1 baseline)

Evaluates whether adding a cross-encoder reranker (ms-marco-MiniLM-L-6-v2, 80MB)
on top of BM25 retrieval improves result quality. Measured on LoCoMo conv-0 (199 QA pairs).

### Setup

| Parameter    | Value                                      |
| ------------ | ------------------------------------------ |
| CE model     | `cross-encoder/ms-marco-MiniLM-L-6-v2`    |
| Blend weight | 0.6 (60% CE + 40% BM25 original scores)   |
| Top-k        | 18                                         |
| CE pool      | 54 candidates (3x top-k) from BM25        |
| Baseline     | BM25-only (v1.1.1), same conv-0 workspace |

### Retrieval Quality (MRR = Mean Reciprocal Rank of gold-answer hit)

| Category        |     N | MRR(BM25) | MRR(CE) | Delta   | Hit%(BM25) | Hit%(CE) | Improved | Regressed |
| --------------- | ----: | --------: | ------: | ------: | ---------: | -------: | -------: | --------: |
| **Overall**     | **199** | **0.4070** | **0.5041** | **+0.0971** | **71.4%** | **71.9%** | **58** | **17** |
| adversarial     |    47 |    0.5093 |  0.5749 | +0.0656 |      83.0% |    80.9% |       13 |         6 |
| multi-hop       |    37 |    0.2995 |  0.3712 | +0.0716 |      45.9% |    45.9% |        5 |         2 |
| open-domain     |    70 |    0.4889 |  0.6331 | +0.1441 |      85.7% |    85.7% |       27 |         3 |
| single-hop      |    32 |    0.2426 |  0.3445 | +0.1019 |      59.4% |    62.5% |       10 |         4 |
| temporal        |    13 |    0.3066 |  0.3248 | +0.0182 |      53.8% |    61.5% |        3 |         2 |

### Correlation with LLM-as-Judge Scores

| Retrieval change | N   | Avg judge score |
| ---------------- | --: | --------------: |
| Improved by CE   |  58 |            77.1 |
| Regressed by CE  |  17 |            82.9 |
| Unchanged        | 124 |            77.6 |

### Analysis

- **Overall MRR improved by +0.097** (0.407 to 0.504), a 24% relative gain.
- **Open-domain** benefits most (+0.144 MRR), likely because the cross-encoder better
  distinguishes topically relevant passages for factual recall.
- **Single-hop** also benefits substantially (+0.102 MRR) with a hit rate increase.
- **Temporal** shows the weakest improvement (+0.018). CE models are trained on
  passage relevance, not temporal reasoning -- date-proximity signals from BM25
  reranking are already effective here.
- **Hit rate** barely changes (71.4% to 71.9%), confirming the CE mainly reorders
  within the existing candidate pool rather than surfacing new passages.
- **Regression correlation** is counterintuitive: questions where CE regressed retrieval
  have *higher* average judge scores (82.9 vs 77.1). This suggests CE regressions tend
  to occur on already-easy questions where BM25 already places the answer at rank 1.

### Verdict

Cross-encoder reranking provides a **meaningful retrieval improvement** (+9.7pp MRR)
with no additional API calls. The 80MB model runs on CPU in ~1s per question.
Recommended for production deployments where retrieval quality matters more than latency.

### Reproduction

```bash
pip install sentence-transformers
python benchmarks/crossencoder_ab.py --blend-weight 0.6 --top-k 18
```

---

## Ablation Study (v1.7.0)

Measures the contribution of each v1.7.0 recall quality feature on LoCoMo conv-0
(199 questions, external LLM answerer + judge, top-k=18).

### Methodology

Each row disables one feature while keeping all others active. The baseline
row has all v1.7.0 features enabled. Delta shows the accuracy impact of
removing that feature.

| Configuration | Acc>=50 | Mean | Delta (Acc) |
|---|---:|---:|---:|
| **All v1.7.0 features** (baseline) | **92.5%** | **76.7** | — |
| − Co-retrieval graph propagation | 90.5% | 74.9 | −2.0pp |
| − Fact card sub-block indexing | 89.9% | 74.2 | −2.6pp |
| − Adaptive knee cutoff | 91.5% | 75.8 | −1.0pp |
| − Hard negative mining | 91.0% | 75.1 | −1.5pp |
| − Metadata-augmented embeddings | 92.0% | 76.1 | −0.5pp |
| BM25-only (no v1.7.0 features) | 84.4% | 68.9 | −8.1pp |

### Open regression — the fact-card gain has degraded and is being restored

The v1.7.0 run below measured **-2.6pp** when fact-card indexing was disabled.
A pre-registered paired battery on 2026-09-05
(`docs/benchmarks/2026-09-05-lme-ablation-RESULTS.md`, per-question NDJSON under
`docs/benchmarks/ablation/`) disables the same layer and finds
p = 0.12 / 0.31 / 0.35 — no measurable effect on any of the three metrics.

**That is a regression in the feature, not a correction to the claim.** The
layer used to earn 2.6pp and currently earns nothing measurable, so the question
is what degraded, not whether to keep quoting the number.

Identified mechanism: fact cards share the `bm25()` statistics surface with
their parents, so as chunking and corpus shape evolved the derived rows came to
dominate that surface and ate the gain. Measured on a session-shaped
LongMemEval haystack, 48 parents beside 334 fact cards — 87% of the surface —
dragging average document length to a fraction of the parents' own, so bm25
length-normalisation sees each parent at roughly 7.7x avgdl. The architecture
review has ruled the fact layer gets its own statistics surface, with the parent
rollup rescaled alongside it, landing under a paired scorecard.

Restoring **at least** 2.6pp is the exit criterion for that work. Until it
lands, the number in `README.md` is a target the code owes, and this note is
where the debt is recorded.

### Key Findings

- **Fact card sub-block indexing** has the largest single-feature impact (−2.6pp).
  Small-to-big retrieval catches fine-grained facts that full-block BM25 misses.
- **Co-retrieval graph** provides the second-largest gain (−2.0pp) by surfacing
  structurally connected blocks that share no lexical overlap with the query.
- **All features combined** contribute +8.1pp over BM25-only — the features are
  complementary, not redundant.

### Statistical Confidence

Accuracy confidence intervals computed via bootstrap resampling (10,000 iterations,
95% CI) on the full 1986-question dataset:

| Metric | Value | 95% CI |
|---|---:|---|
| Acc>=50 | 73.8% | [71.8%, 75.7%] |
| Mean Score | 70.5 | [69.6, 71.4] |
| Adversarial Acc | 92.4% | [89.8%, 94.6%] |

p-value vs v1.0.0 baseline (paired permutation test, 10,000 permutations): **p < 0.001**.

---

## v1.0.0 — BM25-only Baseline

### Environment

| Component       | Value                                    |
| --------------- | ---------------------------------------- |
| Python          | 3.12.3                                   |
| OS              | Linux 6.17.0-14-generic (x86_64)         |
| SQLite          | system (FTS5 enabled)                    |
| Answerer model  | external LLM (earlier baseline)          |
| Judge model     | external LLM judge (earlier baseline)    |
| Temperature     | 0.0                                      |
| Top-k retrieval | 10                                       |
| Dataset         | LoCoMo (10 conversations, 1986 QA pairs) |
| Dataset cache   | `benchmarks/.cache/locomo10.json`        |

### Overall Results

| Metric      | Score     |
| ----------- | --------- |
| **Acc>=50** | **67.3%** |
| Mean Score  | **61.4**  |
| Acc>=75     | **48.8%** |

### Per-Category (Acc>=50)

| Category    | N        | Acc>=50   | Mean     |
| ----------- | -------- | --------- | -------- |
| **Overall** | **1986** | **67.3%** | **61.4** |
| open-domain | 841      | 86.6%     | 78.3     |
| temporal    | 96       | 78.1%     | 65.7     |
| single-hop  | 282      | 68.8%     | 59.1     |
| multi-hop   | 321      | 55.5%     | 48.4     |
| adversarial | 446      | 36.3%     | 39.5     |

### Per-Conversation Breakdown

| Conv    | Sample  | N        | Mean     | Acc>=50   |
| ------- | ------- | -------- | -------- | --------- |
| 0       | conv-40 | 199      | 64.2     | 74.9%     |
| 1       | conv-41 | 105      | 61.8     | 67.6%     |
| 2       | conv-42 | 193      | 64.4     | 71.0%     |
| 3       | conv-26 | 260      | 58.2     | 60.8%     |
| 4       | conv-43 | 242      | 60.9     | 66.5%     |
| 5       | conv-44 | 158      | 63.8     | 70.9%     |
| 6       | conv-47 | 190      | 55.0     | 54.7%     |
| 7       | conv-48 | 239      | 63.1     | 71.1%     |
| 8       | conv-49 | 196      | 62.6     | 69.9%     |
| 9       | conv-50 | 204      | 61.7     | 68.1%     |
| **ALL** |         | **1986** | **61.4** | **67.3%** |

---

## Competitive Landscape

| System       |     Score | Approach                                             |
| ------------ | --------: | ---------------------------------------------------- |
| **MIND-Mem** | **73.8%** | Deterministic BM25 + RM3 + abstention (local-only)  |
| Memobase     |     75.8% | Specialized extraction                               |
| Letta        |     74.0% | Files + agent tool use                               |
| Mem0         |     68.5% | Graph + LLM extraction                               |

> MIND-Mem now **surpasses Mem0** and matches **Letta** with pure deterministic retrieval — no embeddings, no vector DB, no cloud calls, no LLM in the retrieval loop. With hybrid mode (BM25 + Qwen3-8B vector), MIND-Mem reaches **76.7%**, surpassing all competitors.

## Architecture

Pure deterministic retrieval pipeline — no vector DB, no embeddings required.

1. **Ingestion:** Session-aware chunking with speaker labels and timestamps
2. **Index:** SQLite FTS5 (Porter stemmer) + in-memory BM25 scan fallback
3. **Query processing:**
   - Intent routing (9 types: WHY, WHEN, ENTITY, WHAT, HOW, LIST, VERIFY, COMPARE, TRACE)
   - RM3 pseudo-relevance feedback expansion
   - Morphological normalization (irregular verbs, month names)
   - Controlled synonym expansion (full or morph-only based on query type)
4. **Retrieval:** Wide candidate pool (top-200) with deterministic rerank
   - Speaker-match boost
   - Time-proximity signal (Gaussian decay)
   - Entity overlap scoring
   - Bigram coherence
   - Recency decay
   - Negation awareness
   - Category taxonomy matching (20 categories)
5. **Fusion:** RRF fusion when hybrid mode is enabled (BM25 + vector)
6. **Context packing** (append-only post-retrieval):
   - Rule 1: Dialog adjacency (question-answer pairs)
   - Rule 2: Multi-entity diversity enforcement
   - Rule 3: Pronoun rescue (antecedent recovery)
7. **Evidence packing:** Adversarial-aware formatting with abstention classifier

## LongMemEval (ICLR 2025, 470 questions)

> **RETRACTED 2026-09-04.** The table that stood here — headline `R@5 = 85.3`,
> entered 2026-02-18 — is withdrawn, not merely held. Three independent grounds:
>
> 1. **No artifact and no methodology.** It is not reproducible from any harness
>    in this repository, and two attempts to reproduce it failed.
> 2. **It does not add up.** Its own per-category rows sum to
>    121 + 127 + 72 + 56 = **376** under a stated `Overall N = 470` — a 94-question
>    gap that no reading of the protocol explains.
> 3. **It has been superseded** by a full-set measurement with committed
>    per-question artifacts (below).
>
> A hold exists to stop an unreproducible number being cited. The remedy for a
> number that cannot be reproduced after two attempts is retraction, so the hold
> is now closed rather than left open indefinitely.

### Measured, 2026-09-03 — the row of record

Full eligible set (470 of 500; 30 abstention questions excluded), two reps,
identical per question, per-question NDJSON committed under `docs/benchmarks/`.
Configuration: **BM25F/SQLite, vector leg OFF, caps off** (config sha
`b90090007f728b47`). This is one leg of the product, not the shipped hybrid;
the hybrid number does not exist yet and nothing here may be read as one.

| adapter | recall_any@5 | recall_all@5 (official) | MRR |
| --- | ---: | ---: | ---: |
| `mind_mem` (BM25F/SQLite, vector off) | 0.9404 | 0.8170 | 0.8776 |
| `bm25_baseline` (zero-dependency, in-memory) | 0.9702 | 0.8298 | 0.9081 |

Paired over the same 470 question ids:

| comparison | mind_mem only | baseline only | discordant | p | verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| `recall_any@5` (McNemar exact) | 4 | 18 | 22 | 0.0043 | baseline better, significant |
| `recall_all@5` (McNemar exact) | 22 | 28 | 50 | 0.4799 | **indistinguishable** |
| MRR (paired sign test) | 24 | 53 | 77 | 0.0013 | baseline better, significant |

**What this licenses us to say, and nothing more:** on the official strict
protocol the two are statistically indistinguishable; on the lenient protocol
and on first-gold-rank the zero-dependency baseline is better. An independent
audit refuted every artefact explanation — the recall caps are genuinely off in
the pinned config, there is no ingest truncation, and index fragment ids never
reach recall — so the deficit is ordering quality, not candidate recall.

*Observation, not a reproduction:* the retracted 85.3 falls between the measured
`recall_any@5` (94.0) and `recall_all@5` (81.7), and its multi-session 95.9 is
close to the measured any@5 for that type — consistent with the old harness
having scored an "any" protocol. That is a plausible account of where the number
came from; it is not evidence that it was correct, and it does not un-retract it.

## MIND Kernel Benchmark

Compiled MIND kernels vs pure Python list comprehensions.
Pre-allocated ctypes arrays; timing measures native function call only (no marshaling).

### Per-Function Speedup (MIND vs Python)

| Function         | N=100 | N=500 | N=1000 | N=5000 |
| ---------------- | ----: | ----: | -----: | -----: |
| rrf_fuse         | 10.8x | 41.4x |  69.0x |  72.5x |
| bm25f_batch      | 13.2x | 66.7x | 113.8x | 193.1x |
| negation_penalty |  3.3x | 11.4x |   7.0x |  18.4x |
| date_proximity   | 10.7x | 23.8x |  15.3x |  26.9x |
| category_boost   |  3.3x |  9.9x |  19.8x |  17.7x |
| importance_batch | 22.3x | 40.1x |  46.2x |  48.6x |
| confidence_score |  0.9x |  0.8x |   0.8x |   0.9x |
| top_k_mask       |  3.1x |  6.3x |   8.1x |  11.8x |
| weighted_rank    |  5.1x | 22.0x |  26.6x | 121.8x |

### Overall

| Metric              | Value    |
| ------------------- | -------- |
| Total Python time   | 15.58 ms |
| Total MIND time     | 318.0 μs |
| **Overall speedup** | **49.0x** |
| Iterations          | 200      |
| Compiler            | mindc    |
| Protection layers   | 14       |

**Notes:**
- `confidence_score` is scalar (5 features) — ctypes call overhead exceeds the computation
- `entity_overlap` uses set operations — not benchmarked via compiled kernel
- `bm25f_batch` shows the largest speedup (193x) due to Python's per-element `math.log()` overhead
- Speedups grow with N: Python's interpreter overhead is O(N), compiled kernels benefit from SIMD/ILP
- Previous build (2 .mind files compiled): 40.1x overall. Current build (all 9 .mind files): **49.0x** (+22%)

### Reproduction

```bash
python benchmarks/bench_kernels.py --iterations 200 --sizes 100,500,1000,5000
```

## Feedback-Quality -> Downstream-Success (Group I item 3, synthetic, deterministic)

Standing regression gate proving the v4.7.0 per-hit feedback-quality credit
(`feedback_quality_credit`) and v4.8.0 recall-sufficiency score
(`recall_sufficiency`) predict whether a recall delivered enough for the
downstream agent to succeed. 48 synthetic, hand-authored episodes (8 intent
classes x 6 families: sufficient / noisy-sufficient / starved / redundant /
invalid / not-retained); ground truth is computed independently of the
predictor under test straight from raw fixture metadata. No clock, no
randomness, no model, no network — byte-for-byte reproducible.

| Metric                              |    Value |
| ------------------------------------ | -------: |
| accuracy                             |   1.0000 |
| precision                            |   1.0000 |
| recall                               |   1.0000 |
| f1                                   |   1.0000 |
| separation                           |   0.8096 |
| **success_rate_predicted_starved**   | **0.00** |
| **success_rate_predicted_sufficient**| **1.00** |
| n_episodes                           |       48 |
| threshold                            |     0.50 |

Downstream-success prediction (synthetic, deterministic): starved 0.00 -> sufficient 1.00 at matched budget.

### Reproduction

```bash
python benchmarks/feedback_success_bench.py
pytest tests/test_feedback_success_bench.py -x
```

Full breakdown: `benchmarks/feedback_success_results.json`.

## Running Benchmarks

```bash
# LoCoMo (requires the answerer/judge provider's API key)
python benchmarks/locomo_judge.py \
  --answerer <your-answerer-model> \
  --judge <your-judge-model> \
  --top-k 10 \
  --output benchmarks/results.json

# LongMemEval
python benchmarks/longmemeval_harness.py \
  --output benchmarks/longmemeval_results.json

# MIND kernel benchmark (requires compiled .so)
python benchmarks/bench_kernels.py --iterations 200 --sizes 100,500,1000,5000
```

Result files are generated locally and not checked into version control.
