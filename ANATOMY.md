# ANATOMY.md — Project File Index

> **For coding agents.** Read this before opening files. Use descriptions and token
> estimates to decide whether you need the full file or the summary is enough.
> Re-generate with: `anatomy .`

**Project:** `mind-mem`
**Files:** 2002 | **Est. tokens:** ~5,657,437
**Generated:** 2026-12-22 00:53 UTC

## Token Budget Guide

| Size | Tokens | Read strategy |
|------|--------|---------------|
| tiny | <50 | Always safe to read |
| small | 50-200 | Read freely |
| medium | 200-500 | Read if relevant |
| large | 500-1500 | Use summary first, read specific sections |
| huge | >1500 | Avoid full read — use grep or read specific lines |

## Directory Overview

| Directory | Files | Est. tokens |
|-----------|-------|-------------|
| `./` | 39 | ~77,814 |
| `.agents/skills/mind-mem-development/` | 1 | ~456 |
| `.arch-mind/` | 7 | ~16,063 |
| `audits/` | 5 | ~23,699 |
| `benchmarks/` | 73 | ~198,070 |
| `benchmarks/public_release/` | 9 | ~24,766 |
| `benchmarks/repro/` | 1 | ~689 |
| `benchmarks/repro/niah/` | 4 | ~2,557 |
| `benchmarks/repro/niah-smoke/` | 5 | ~4,684 |
| `bin/` | 1 | ~587 |
| `deploy/` | 2 | ~772 |
| `deploy/docker/` | 1 | ~827 |
| `deploy/edge/` | 2 | ~1,149 |
| `deploy/grafana/` | 1 | ~1,145 |
| `docs/` | 99 | ~247,985 |
| `docs/adr/` | 2 | ~521 |
| `docs/advisories/` | 1 | ~834 |
| `docs/audit/` | 1 | ~4,979 |
| `docs/benchmarks/` | 27 | ~55,447 |
| `docs/benchmarks/ablation/` | 2 | ~12,181 |
| `docs/benchmarks/head-20260907/` | 8 | ~7,240 |
| `docs/benchmarks/memory-ab-420s-runs/` | 26 | ~84,421 |
| `docs/decisions/` | 1 | ~2,040 |
| `docs/design/` | 11 | ~18,674 |
| `docs/evidence/5.0.2-f1/` | 12 | ~188,585 |
| `docs/plans/` | 1 | ~6,120 |
| `docs/security-baselines/` | 1 | ~18,974 |
| `docs/specs/` | 3 | ~10,826 |
| `examples/` | 3 | ~1,203 |
| `.gemini/` | 1 | ~28 |
| `.githooks/` | 1 | ~98 |
| `.github/` | 9 | ~4,466 |
| `.github/ISSUE_TEMPLATE/` | 2 | ~179 |
| `.github/scripts/` | 1 | ~1,332 |
| `.github/workflows/` | 14 | ~25,413 |
| `hooks/` | 3 | ~1,150 |
| `hooks/openclaw/mind-mem/` | 2 | ~1,211 |
| `intelligence/` | 1 | ~113 |
| `intelligence/state/snapshots/` | 1 | ~114 |
| `lib/` | 1 | ~2,451 |
| `mind/` | 27 | ~9,640 |
| `.roo/` | 1 | ~22 |
| `scripts/` | 29 | ~91,722 |
| `sdk/go/` | 11 | ~9,920 |
| `sdk/go/testdata/contract/` | 6 | ~675 |
| `sdk/js/` | 6 | ~4,864 |
| `sdk/js/src/` | 5 | ~3,113 |
| `sdk/js/test/` | 2 | ~3,654 |
| `sdk/release/` | 3 | ~4,717 |
| `sdk/spec/` | 3 | ~7,001 |
| `sdk/spec/fixtures/` | 7 | ~926 |
| `security/` | 5 | ~24,696 |
| `skills/apply-proposal/` | 1 | ~345 |
| `skills/integrity-scan/` | 1 | ~376 |
| `skills/memory-recall/` | 1 | ~549 |
| `skills/mind-mem/` | 1 | ~1,765 |
| `skills/mind-mem/references/` | 6 | ~19,994 |
| `src/` | 1 | ~280 |
| `src/mind_mem/` | 311 | ~1,221,640 |
| `src/mind_mem/api/` | 5 | ~29,070 |
| `src/mind_mem/bench/` | 17 | ~49,071 |
| `src/mind_mem/compliance/` | 7 | ~15,436 |
| `src/mind_mem/importers/` | 10 | ~34,486 |
| `src/mind_mem/mcp/` | 3 | ~8,258 |
| `src/mind_mem/mcp/infra/` | 9 | ~22,047 |
| `src/mind_mem/mcp/tools/` | 28 | ~111,296 |
| `src/mind_mem/skill_opt/` | 11 | ~21,067 |
| `src/mind_mem/spec/` | 4 | ~6,845 |
| `src/mind_mem/storage/` | 2 | ~11,732 |
| `src/mind_mem/templates/` | 19 | ~1,041 |
| `src/mind_mem/tool_output/` | 3 | ~5,919 |
| `src/mind_mem/v4/` | 24 | ~96,738 |
| `src/mind_mem/viewer_static/` | 3 | ~865 |
| `tests/` | 945 | ~2,638,429 |
| `tests/fixtures/` | 9 | ~19,817 |
| `tests/fixtures/importers/` | 5 | ~1,218 |
| `tests/fixtures/importers/agent_memory/` | 4 | ~383 |
| `tests/fixtures/importers/agent_memory/memory/` | 1 | ~73 |
| `tests/fixtures/importers/vault/daily/` | 1 | ~31 |
| `tests/fixtures/importers/vault/notes/` | 2 | ~100 |
| `tests/fixtures/importers/vault/notes/incidents/` | 1 | ~75 |
| `tests/fixtures/importers/vault/.obsidian/` | 1 | ~7 |
| `tests/fixtures/importers/vault/templates/` | 1 | ~18 |
| `tests/fixtures/public_names_5_0_3/` | 3 | ~2,140 |
| `tests/fixtures/write_raw_registry/` | 4 | ~11,648 |
| `tests/integration/` | 2 | ~1,982 |
| `tests/red_team/` | 3 | ~806 |
| `tests/red_team/transcripts/` | 1 | ~0 |
| `tests/write_class/` | 8 | ~11,158 |
| `train/` | 37 | ~89,611 |
| `web/` | 6 | ~1,759 |
| `web/app/` | 2 | ~1,204 |
| `web/app/console/` | 1 | ~1,169 |
| `web/app/v1/[...path]/` | 1 | ~2,636 |
| `web/components/` | 4 | ~2,512 |
| `web/lib/` | 1 | ~855 |
| `web/vendor/minimatch-v3-compat/` | 2 | ~173 |

## Files

### `./`

- `AGENTS.md` (~30 tok, tiny) — mind-mem: agent instructions (auto-written)
- `AUDIT_FINDINGS.md` (~991 tok, large) — Comprehensive Architectural Audit: MIND-Mem (Commit 30d8b71)
- `conftest.py` (~1427 tok, large) — Shared pytest fixtures for mind-mem test suite."""
- `conftest_trace.py` (~466 tok, medium) — Opt-in pytest plugin: find which test/product code leaks live sqlite3 handles.
- `CONTRIBUTING.md` (~753 tok, large) — Contributing to MIND-Mem
- `.cursorrules` (~23 tok, tiny) — # mind-mem
- `demo-setup.sh` (~323 tok, medium) — Pre-seed a demo workspace for VHS recording
- `demo.tape` (~93 tok, small) — # mind-mem demo — terminal recording for README
- `Dockerfile` (~550 tok, large) — FROM python:3.12-slim
- `.dockerignore` (~37 tok, tiny) — .git
- `.editorconfig` (~107 tok, small) — # EditorConfig — https://editorconfig.org
- `EVIDENCE.md` (~2303 tok, huge) — Evidence Matrix
- `generate_mind7b_training.py` (~5567 tok, huge) — Generate training data for Mind7B — a purpose-trained 7B model for mind-mem.
- `.gitattributes` (~252 tok, medium) — # Auto-detect text files and normalize line endings
- `.gitignore` (~434 tok, medium) — *.pyc
- `.gitleaks.toml` (~314 tok, medium) — title = "mind-mem gitleaks config"
- `install-bootstrap.sh` (~1820 tok, huge) — mind-mem one-command bootstrap installer
- `install.sh` (~6115 tok, huge) — mind-mem installer — installs the package + wires MCP config for AI clients
- `INVENTORY.md` (~373 tok, medium) — Public benchmark inventory
- `LICENSE` (~2695 tok, huge)
- `Makefile` (~1097 tok, large) — .PHONY: test lint bench install dev clean smoke help regen-bash-literals
- `mcp_server.py` (~683 tok, large) — Source-checkout entrypoint for the packaged Mind-Mem MCP server.
- `mindci.toml` (~198 tok, small) — [pipeline]
- `mind-mem.example.json` (~203 tok, medium) — Keys: recall, prompts, categories, extraction, limits
- `.pre-commit-config.yaml` (~366 tok, medium) — repos:
- `PROJECT.md` (~4445 tok, huge) — MIND-Mem — Persistent AI Memory System
- `pyproject.toml` (~4074 tok, huge) — [project]
- `.python-version` (~2 tok, tiny) — 3.12
- `requirements-optional.in` (~137 tok, small) — # Direct roots for the reproducible optional embedding/reranking lock.
- `requirements-optional.txt` (~25419 tok, huge) — # mind-mem optional ML stack — universal, marker-aware SHA256 lock.
- `.run-ledger.jsonl` (~148 tok, small) — {"ended_at": "2026-05-11T03:10:20+00:00", "eval_summary": "127/131 (109 main + 1
- `SECURITY_AUDIT_2026-04.md` (~2404 tok, huge) — Security Audit — MIND-Mem v3.1.9 (April 2026)
- `SECURITY.md` (~3265 tok, huge) — Security Policy
- `setup.py` (~397 tok, medium) — Conditional setup hook for the optional Cython accelerator.
- `SPEC.md` (~6430 tok, huge) — Mind Mem Formal Specification v1.5.1
- `train_mind7b_runpod.py` (~1659 tok, huge)
- `.trivyignore` (~137 tok, small) — # Trivy ignore file — intentionally empty.
- `uninstall.sh` (~2059 tok, huge) — mind-mem uninstaller — removes the mind-mem MCP server entry from client configs.
- `.windsurfrules` (~18 tok, tiny) — # mind-mem
### `.agents/skills/mind-mem-development/`

- `SKILL.md` (~456 tok, medium) — MIND-Mem Development
### `.arch-mind/`

- `baseline_2026-08-29.json` (~159 tok, small) — Keys: _aggregated_for_phase_a, _comment, _languages, _repo_root, edges
- `fixture.json` (~3657 tok, huge) — Keys: _aggregated_for_phase_a, _comment, _languages, _redundancy, _repo_root
- `last_summary.json` (~3657 tok, huge) — Keys: _aggregated_for_phase_a, _comment, _languages, _redundancy, _repo_root
- `rescan.py` (~2916 tok, huge) — # Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
- `rules.mind` (~1931 tok, huge) — mind-mem architectural-governance rules
- `scan.json` (~3657 tok, huge) — Keys: _aggregated_for_phase_a, _comment, _languages, _redundancy, _repo_root
- `scan_v3813.json` (~86 tok, small) — Keys: _fixture, acyclicity_q16, depth_q16, equality_q16, evidence_chain_density
### `audits/`

- `2026-05-18-tool-assisted-audit.md` (~1236 tok, large) — Tool-assisted audit — mind-mem (2026-05-18)
- `v3.11.0-integration-consensus-2026-05-08.json` (~4803 tok, huge) — Keys: audit_id, generated_at_utc, models_queried, models_parsed, fleet
- `v3.11-v3.12-corpus-final-audit-2026-05-09.json` (~6643 tok, huge) — Keys: audit_id, commit, audited_at, models_run, models_succeeded
- `v3.12-corpus-final-audit-2026-05-09.json` (~3741 tok, huge) — Keys: audit_id, generated_at_utc, models_queried, models_parsed, fleet
- `v4.0.1-multi-source-2026-05-12.md` (~7276 tok, huge) — mind-mem v4.0.1 — Multi-Source Audit (cross-model review + arch-mind + specialist reviews)
### `benchmarks/`

- `ablation_mask.py` (~3414 tok, huge) — # Copyright 2026 STARGA, Inc.
- `bench_kernels.py` (~4224 tok, huge) — Benchmark: MIND kernels vs pure Python scoring.
- `cache_effectiveness.py` (~2717 tok, huge) — Cache-effectiveness benchmark — Redis L2 vs LRU-only vs no-cache.
- `cache_effectiveness_v3.2.1.json` (~227 tok, medium) — Keys: n_blocks, n_queries, pool_size, repeat_pct, runs
- `CACHE.md` (~1028 tok, large) — Recall Cache Effectiveness Benchmark
- `_capfix_probe.py` (~1032 tok, large) — Isolation probe: quantify the recall.dedup type_cap=3 ceiling.
- `_ch_minilm.py` (~2042 tok, huge) — LongMemEval-S — per-turn chunking + hybrid (BM25F+mxbai RRF) + 4b expansion.
- `_ch_minilm_spawn.py` (~6904 tok, huge) — LongMemEval-S — mind-mem FULL POTENTIAL harness (same-equipment, best-vs-best).
- `compare_runs.py` (~3022 tok, huge) — Compare two benchmark runs -- unpaired for LoCoMo, paired for ranking.
- `crossencoder_ab.py` (~3214 tok, huge) — Cross-Encoder A/B Test — retrieval-level comparison.
- `embed_augmentation_ab.py` (~1419 tok, large) — M1 — does `_augment_for_embedding` help or hurt? Measure it.
- `expansion_reentrancy_identity.py` (~2677 tok, huge) — # Copyright 2026 STARGA, Inc.
- `f1_evidence_report.py` (~2271 tok, huge) — # Copyright 2026 STARGA, Inc.
- `f1_score_contract_probe.py` (~2954 tok, huge) — # Copyright 2026 STARGA, Inc.
- `f1_session_scorecard_probe.py` (~2982 tok, huge) — # Copyright 2026 STARGA, Inc.
- `feedback_success_bench.py` (~4449 tok, huge) — Feedback-quality -> downstream-success bench (Group I item 3).
- `feedback_success_results.json` (~230 tok, medium) — Keys: accuracy, f1, mean_sufficiency_failure, mean_sufficiency_success, n_episodes
- `generate_dispatcher_examples.py` (~2346 tok, huge) — Generate synthetic training examples for the v3.2.x 7-dispatcher MCP surface.
- `generate_retrieval_examples.py` (~1686 tok, huge) — Generate training examples for v3.3.0 retrieval shapes.
- `grid_search.py` (~2849 tok, huge) — BM25F Field Weight Grid Search for mind-mem Recall Engine.
- `hard_timeout.py` (~2768 tok, huge) — Per-unit timeouts that actually preempt, for long benchmark runs.
- `__init__.py` (~0 tok, tiny)
- `integrity_benchmark.py` (~2833 tok, huge) — # Copyright 2026 STARGA, Inc.
- `lme_ablation_report.py` (~1300 tok, large) — # Copyright 2026 STARGA, Inc.
- `local_stack_audit.py` (~1822 tok, huge) — Single-shot audit of the local mind-mem stack before a bench run.
- `locomo_harness.py` (~4319 tok, huge) — LoCoMo Benchmark Harness for mind-mem Recall Engine.
- `locomo_judge.py` (~17366 tok, huge) — LoCoMo LLM-as-Judge Evaluation for Mind-Mem.
- `locomo_suite.py` (~4797 tok, huge) — # Relocated out of the wheel in 5.0.0: this is a benchmark entry-point
- `locomo_v3.3.0_benchmark_config.json` (~450 tok, medium) — Keys: _comment, version, recall, cache, cross_encoder
- `longmemeval_apples.py` (~1674 tok, huge) — LongMemEval-S apples-to-apples harness (mind-mem hybrid BM25+vector).
- `longmemeval_chunk_bm25_4b.py` (~1615 tok, huge) — Per-turn chunking + BM25 + mind-mem:4b multi-query expansion.
- `longmemeval_chunked_hybrid.py` (~2065 tok, huge) — LongMemEval-S — per-turn chunking + hybrid (BM25F+mxbai RRF) + 4b expansion.
- `longmemeval_chunked_minilm.py` (~6564 tok, huge) — LongMemEval-S — mind-mem FULL POTENTIAL harness (same-equipment, best-vs-best).
- `longmemeval_chunked.py` (~1232 tok, large) — LongMemEval-S — per-turn passage chunking (architectural gap closure).
- `longmemeval_clean.py` (~1411 tok, large) — LongMemEval-S — clean reproducible mind-mem retrieval benchmark.
- `LONGMEMEVAL_FINDINGS_2026-05-19.md` (~2123 tok, huge) — LongMemEval-S Benchmark Audit — Findings (2026-05-19)
- `longmemeval_fullpotential.py` (~6291 tok, huge) — LongMemEval-S — mind-mem FULL POTENTIAL harness (same-equipment, best-vs-best).
- `longmemeval_full_run.py` (~4953 tok, huge) — Full-corpus LongMemEval-S driver: subprocess-isolated, resumable.
- `longmemeval_harness.py` (~2973 tok, huge) — LongMemEval Benchmark Harness for mind-mem recall engine.
- `longmemeval_hybrid4b.py` (~1819 tok, huge) — LongMemEval-S — mind-mem hybrid (BM25F+mxbai RRF) + 4b query expansion.
- `longmemeval_real_harness.py` (~1656 tok, huge) — LongMemEval-S harness — real product pipeline (Phase A: own best honest number).
- `make_public_integrity_workspace.py` (~1084 tok, large) — # Copyright 2026 STARGA, Inc.
- `memory_ab_analysis.py` (~3472 tok, huge) — Reduce repeated memory-A/B runs to one paired number, plus the counter-metric.
- `memory_ab_bench.py` (~342 tok, medium) — With-memory versus without-memory, on this repository's own history.
- `memory_ab_placebo.py` (~1754 tok, huge) — The placebo arm: same shape, same length, same framing — wrong corpus.
- `memory_ab_stratum.py` (~1285 tok, large) — Run a memory A/B stratum one task at a time, resumably.
- `niah_full_results.txt` (~5134 tok, huge) — ============================= test session starts ==============================
- `NIAH.md` (~2025 tok, huge) — Needle In A Haystack (NIAH) Benchmark
- `niah_v3.2.1_redis_results.txt` (~111 tok, small) — ============================= test session starts ==============================
- `niah_v3.2.1_results.txt` (~203 tok, medium) — ============================= test session starts ==============================
- `paired_scorecard.py` (~5476 tok, huge) — # Copyright 2026 STARGA, Inc.
### `benchmarks/public_release/`

- `adjudications.jsonl` (~13319 tok, huge) — {"id": "locomo-0-135", "answer": "In October 2023, Melanie got hurt and had to t
- `expected_scores.json` (~1885 tok, huge) — Keys: locomo, lme, niah
- `HELDOUT_SPLIT_20261029.json` (~1071 tok, large) — Keys: salt, rule, locomo_heldout_conversations, locomo_dev_conversations, locomo_heldout_questions
- `judge_prompts.json` (~765 tok, large) — Keys: JUDGE_SYSTEM_PROMPT, JUDGE_USER_TEMPLATE, ADVERSARIAL_JUDGE_SYSTEM_PROMPT, ADVERSARIAL_JUDGE_USER_TEMPLATE, LME_JUDGE
- `locomo.LICENSE.txt` (~4837 tok, huge) — Attribution-NonCommercial 4.0 International
- `longmemeval.LICENSE` (~266 tok, medium) — MIT License
- `manifest.json` (~716 tok, large) — Keys: schema_version, status, answer_configuration, source_revision, source_canonical_prompts_sha256
- `protocol.json` (~627 tok, large) — Keys: schema_version, status, seed, max_input_tokens, max_new_tokens
- `README.md` (~1280 tok, large) — Reproducible historical benchmark kit
### `benchmarks/`

- `ranking_identity.py` (~2910 tok, huge) — # Copyright 2026 STARGA, Inc.
- `README_benchmark_mode.md` (~1099 tok, large) — Full-capability benchmark mode (v3.3.0)
- `recompaction_bench.py` (~6760 tok, huge) — # Relocated out of the wheel in 5.0.0: this is a benchmark entry-point
- `release_archive.py` (~452 tok, medium) — Join measured answers to rendered prompts by exact identity and content hash.
- `release_frozen_facts.py` (~3838 tok, huge) — Historical rendering arithmetic, retained only for archive reconstruction."""
- `release_inputs.py` (~1283 tok, large) — Reconstruct licensed inputs from pinned downloads and text-free source references.
- `release_judge.py` (~900 tok, large) — Frozen scoring protocol and explicit HTTP transport, separate from answering.
- `release_runtime.py` (~2985 tok, huge) — Dataset adapters feeding the Python serving path without evaluation labels.
- `release_scoring.py` (~2869 tok, huge) — Offline evidence verification and aggregate scoring for frozen answer records.
- `REPORT.md` (~5281 tok, huge) — MIND-Mem Benchmark Report
- `repro_manifest.py` (~2599 tok, huge) — Write a repro package: raw rows, recomputed metrics, and a manifest that pins
- `repro_metrics.py` (~2213 tok, huge) — Recompute every headline metric from RAW per-unit rows, and nothing else.
### `benchmarks/repro/niah/`

- `dataset.json` (~792 tok, large) — Keys: content_sha256, depth_percentages, generated_by, generator_sha256, haystack_sizes
- `environment.json` (~95 tok, small) — Keys: captured_utc, cpu_count, machine, mind_mem_version, packages
- `manifest.json` (~1429 tok, large) — Keys: artifacts, benchmark, commands, headline, headline_claim
- `metrics.json` (~241 tok, medium) — Keys: benchmark, breakdown, determinism, headline, integrity
### `benchmarks/`

- `repro_niah.py` (~3976 tok, huge) — Reproducible NIAH benchmark harness -- emits an independently-verifiable package.
### `benchmarks/repro/niah-smoke/`

- `dataset.json` (~792 tok, large) — Keys: content_sha256, depth_percentages, generated_by, generator_sha256, haystack_sizes
- `environment.json` (~95 tok, small) — Keys: captured_utc, cpu_count, machine, mind_mem_version, packages
- `manifest.json` (~1438 tok, large) — Keys: artifacts, benchmark, commands, headline, headline_claim
- `metrics.json` (~234 tok, medium) — Keys: benchmark, breakdown, determinism, headline, integrity
- `raw.ndjson` (~2125 tok, huge) — {"depth_pct":100,"expected_keywords":["42.7","Z-Prime"],"found":true,"haystack_s
### `benchmarks/repro/`

- `README.md` (~689 tok, large) — Repro packages
### `benchmarks/`

- `repro_release.py` (~2665 tok, huge) — Public benchmark entry point: verify saved evidence or run a pinned evaluation.
- `repro_verify.py` (~4302 tok, huge) — Verify that a published number can be recomputed from its committed evidence.
- `runpod_kickoff.sh` (~1779 tok, huge) — mind-mem-4b v2 — Runpod one-shot kickoff.
- `STATUS.md` (~3163 tok, huge) — Benchmark Status
- `strat_probe.py` (~936 tok, large) — Stratified LongMemEval probe.
- `tier_weight_search.py` (~1615 tok, huge) — Grid-search per-tier weights against LoCoMo judge scores (v3.3.0 T4 #10).
- `train_config_a100.yaml` (~347 tok, medium) — base_model: star-ga/mind-mem-4b
- `train_config.yaml` (~208 tok, medium) — base_model: star-ga/mind-mem-4b
- `train_mind_mem_4b.py` (~3286 tok, huge) — mind-mem-4b v2 training script — Runpod H200 full-fine-tune.
### `bin/`

- `mm-run` (~587 tok, large) — #!/usr/bin/env bash
### `deploy/`

- `docker-compose.yml` (~690 tok, large) — name: mind-mem
### `deploy/docker/`

- `Dockerfile` (~827 tok, large) — # Stage 1: build — install all deps and produce a pruned site-packages
### `deploy/edge/`

- `pyoxidizer.bzl` (~605 tok, large) — # mind-mem-edge — PyOxidizer build spec (v4.0 prep).
- `README.md` (~544 tok, large) — mind-mem-edge — single-binary distribution (v4.0 prep)
### `deploy/grafana/`

- `mind-mem-dashboard.json` (~1145 tok, large) — Keys: __inputs, __requires, annotations, description, editable
### `deploy/`

- `Makefile` (~82 tok, small) — .PHONY: up down logs shell status build pull
### `docs/`

- `acl-behaviour-changes.md` (~4977 tok, huge) — ACL behaviour changes for namespace-bound callers
### `docs/adr/`

- `001-zero-dependencies.md` (~316 tok, medium) — ADR-001: Zero External Dependencies in Core
- `002-bm25f-scoring.md` (~205 tok, medium) — ADR-002: BM25F as Primary Scoring Algorithm
### `docs/advisories/`

- `2026-09-05-recall-reentrant-fanout-dos.md` (~834 tok, large) — Advisory (DRAFT — not published): unbounded thread fan-out in auto-enabled recall
### `docs/`

- `agent-comm.md` (~1275 tok, large) — Agent-to-agent messaging (`mm send` / `mm inbox`)
- `AGENTIC-MEMORY-SOTA.md` (~1675 tok, huge) — mind-mem → SOTA Agentic Memory (v4.5.0+ design brief)
- `agent-memory-protocol.md` (~700 tok, large) — Agent Memory Protocol — canonical system-prompt snippet
- `api-reference.md` (~7760 tok, huge) — API Reference
- `append-only-audit-logs.md` (~1626 tok, huge) — Append-Only Audit Logs — Operator Runbook
- `architecture.md` (~3508 tok, huge) — Architecture
### `docs/audit/`

- `GROUP-R-AUDIT-2026-08-28.md` (~4979 tok, huge) — Group R — Independent Architecture Audit
### `docs/`

- `audit_response.md` (~955 tok, large) — MIND-Mem — response to the 2026-05-02 ecosystem audit
### `docs/benchmarks/`

- `2026-07-30-longmemeval-s-bm25_baseline.md` (~646 tok, large) — LongMemEval-S scorecard — `bm25_baseline` (2026-07-30)
- `2026-07-30-longmemeval-s-bm25_baseline.ndjson` (~3322 tok, huge) — {"adapter": "bm25_baseline", "first_gold_rank": 1, "hit": true, "latency_ms": 2.
- `2026-07-30-longmemeval-s-mind_mem.md` (~643 tok, large) — LongMemEval-S scorecard — `mind_mem` (2026-07-30)
- `2026-07-30-longmemeval-s-mind_mem.ndjson` (~3078 tok, huge) — {"adapter": "mind_mem", "first_gold_rank": 1, "hit": true, "latency_ms": 303.282
- `2026-07-31-locomo-baseline-bm25_baseline.md` (~663 tok, large) — LoCoMo recall scorecard — `bm25_baseline` (2026-07-31)
- `2026-07-31-locomo-baseline-mind_mem.md` (~643 tok, large) — LoCoMo recall scorecard — `mind_mem` (2026-07-31)
- `2026-09-03-longmemeval-s-full-bm25_baseline-rep1.md` (~838 tok, large) — LongMemEval-S scorecard — `bm25_baseline` (2026-09-03)
- `2026-09-03-longmemeval-s-full-bm25_baseline-rep2.md` (~839 tok, large) — LongMemEval-S scorecard — `bm25_baseline` (2026-09-03)
- `2026-09-03-longmemeval-s-full-mind_mem-rep1.md` (~817 tok, large) — LongMemEval-S scorecard — `mind_mem` (2026-09-03)
- `2026-09-03-longmemeval-s-full-mind_mem-rep2.md` (~817 tok, large) — LongMemEval-S scorecard — `mind_mem` (2026-09-03)
- `2026-09-04-lme-ablation-PREREGISTRATION.md` (~1113 tok, large) — F5 — SQLite ranking-stack ablation on LongMemEval-S: pre-registration
- `2026-09-04-memory-ab-420s-INTERIM.json` (~1695 tok, huge) — Keys: schema_version, inputs, harness, prompt_lengths, reduction
- `2026-09-05-lme-ablation-ADDENDUM-facts.md` (~850 tok, large) — F5 addendum — the FACT sub-block layer, added post-hoc, pre-committed
- `2026-09-05-lme-ablation-RESULTS.md` (~3526 tok, huge) — F5 results — ablating the SQLite ranking stack on LongMemEval-S
- `2026-09-06-dialogue-diversity-cap0.ndjson` (~3862 tok, huge) — {"all": true, "any": true, "distinct": 2, "n_gold": 2, "qid": "6a1eabeb", "qtype
- `2026-09-06-dialogue-diversity-cap1.ndjson` (~3666 tok, huge) — {"all": true, "any": true, "distinct": 5, "n_gold": 2, "qid": "6a1eabeb", "qtype
- `2026-09-06-dialogue-diversity-cap2.ndjson` (~3774 tok, huge) — {"all": true, "any": true, "distinct": 3, "n_gold": 2, "qid": "6a1eabeb", "qtype
- `2026-09-06-stemming-union-cap1.ndjson` (~3682 tok, huge) — {"all": true, "any": true, "distinct": 5, "n_gold": 2, "qid": "6a1eabeb", "qtype
- `2026-09-07-external-chroma.md` (~1090 tok, large) — An external system under the same contract — and what it actually shows
- `2026-09-07-hybrid-vector-on.md` (~1051 tok, large) — Vector-on hybrid on the full set — `all@5` beats the floor, and 36 runs did not get a dense leg
- `2026-09-07-longmemeval-s-HEAD.md` (~1088 tok, large) — LongMemEval-S on HEAD — the 09-03 deficit is gone
- `2026-09-07-no-expansion-gate.md` (~941 tok, large) — `no_expansion` on the full set — the ordering gap closes, at no recall cost
- `2026-09-08-class-a-public-integrity.md` (~701 tok, large) — Class A integrity — public synthetic-workspace evidence
### `docs/benchmarks/ablation/`

- `paired-scorecards.json` (~10689 tok, huge) — Keys: control_path, floor_by_type, floor_headline, floor_path, k
- `paired-scorecards-posthoc.json` (~1492 tok, large) — Keys: no_facts, no_facts_plain
### `docs/benchmarks/head-20260907/`

- `hybrid-config.json` (~71 tok, small) — Keys: recall
- `integrity-scorecard.json` (~324 tok, medium) — Keys: dimensions, workspace
- `lme-chroma.md` (~1357 tok, large) — LongMemEval-S scorecard — `chroma_baseline` (2026-09-07)
- `lme-floor-head.md` (~1039 tok, large) — LongMemEval-S scorecard — `bm25_baseline` (2026-09-07)
- `lme-hybrid-vecon.md` (~998 tok, large) — LongMemEval-S scorecard — `mind_mem` (2026-09-07)
- `lme-mind_mem-head.md` (~1016 tok, large) — LongMemEval-S scorecard — `mind_mem` (2026-09-07)
- `lme-no_expansion.md` (~1015 tok, large) — LongMemEval-S scorecard — `mind_mem` (2026-09-07)
- `report.json` (~1420 tok, large) — Keys: control_path, control_path_status, floor_by_type, floor_headline, floor_path
### `docs/benchmarks/`

- `local-receipt-pilot-20260914.json` (~10921 tok, huge) — Keys: protocol_sha256, runner_sha256, before, started_utc, python
- `local-receipt-pilot-20260914.md` (~1358 tok, large) — Local retrieval-receipt pilot — 2026-09-14
### `docs/`

- `benchmarks.md` (~3052 tok, huge) — Benchmarks
### `docs/benchmarks/memory-ab-420s-runs/`

- `MANIFEST.json` (~2906 tok, huge) — Keys: count, executable_binding, originals, receipts, what
- `README.md` (~464 tok, medium) — A/B run receipts — path-sanitized public copies
- `single_file__mm-00bb4eeb3eb0__rep1.json` (~3248 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-1ddc953ce424__rep1.json` (~3535 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-27c60f9b55ad__rep1.json` (~3450 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-28203bdf502e__rep1.json` (~3231 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-39b49f88e7ab__rep1.json` (~3583 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-3b811e71490d__rep1.json` (~2890 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-5d66147a3d1d__rep1.json` (~3159 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-605384718d16__rep1.json` (~2980 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-66b03be1ef24__rep1.json` (~3653 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-7571daeac51c__rep1.json` (~2758 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-78c09fbe2c2f__rep1.json` (~2843 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-8009be3fbd79__rep1.json` (~3202 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-81142206d8ac__rep1.json` (~2950 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-8ac223858f56__rep1.json` (~3262 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-9956b7aba6cf__rep1.json` (~3172 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-a63d572ddb0d__rep1.json` (~3314 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-d048b5565cd9__rep1.json` (~3726 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-d59f9832a452__rep1.json` (~3598 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-db4e90b3bf73__rep1.json` (~3117 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-e79c2b1f94b3__rep1.json` (~5667 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-e94acc7bb86c__rep1.json` (~3568 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-e98c1449bce7__rep1.json` (~3547 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-f64409645dfa__rep1.json` (~3226 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
- `single_file__mm-fa0b654ca566__rep1.json` (~3372 tok, huge) — Keys: schema_version, harness, budget, agent, task_set
### `docs/benchmarks/`

- `SOTA-GATE.md` (~1862 tok, huge) — The SOTA gate — what is required, and what is measured
- `SOTA-NORTH-STAR.md` (~1961 tok, huge) — 100% across every dimension — what that means per dimension, measured
### `docs/`

- `block-format.md` (~431 tok, medium) — Block Format
- `block-type-taxonomy-roadmap.md` (~908 tok, large) — Block-Type Taxonomy Enhancement — Roadmap Note
- `changelog-format.md` (~217 tok, medium) — Changelog Format Guide
- `ci-workflows.md` (~986 tok, large) — CI Workflows
- `claude-desktop-setup.md` (~807 tok, large) — Claude Desktop Setup Guide
- `client-integrations.md` (~15022 tok, huge) — Client Integrations
- `cli-reference.md` (~9163 tok, huge) — CLI Reference
- `companion-tools.md` (~1224 tok, large) — Companion Tools
- `comparison.md` (~599 tok, large) — Comparison with Alternatives
- `competitive-analysis-persistent-memory-2026.md` (~5464 tok, huge) — Comprehensive Competitive Analysis: Persistent Memory Systems for AI Coding Agents (2025–2026)
- `computed-abstention.md` (~2322 tok, huge) — Computed abstention
- `configuration.md` (~18834 tok, huge) — Configuration Reference
- `content-lifecycle.md` (~1035 tok, large) — Content-category lifetimes
### `docs/decisions/`

- `author-identity.md` (~2040 tok, huge) — Commit author identity: policy and guard
### `docs/design/`

- `eval-set-ground-truth.md` (~1740 tok, huge) — Design: the ground-truth eval set — the shared blocker for L1 and M7
- `m1-embedded-field-vocabulary.md` (~2123 tok, huge) — Design: M1 — the embedded field must speak the query's vocabulary
- `m2-m3-namespace-retrieval-properties.md` (~2685 tok, huge) — Design: M2/M3 — namespace retrieval properties, asserted and tuned
- `m4-closed-set-slots-implementation.md` (~720 tok, large) — M4 closed-set slots: implemented candidate write contract
- `m4-closed-set-slots.md` (~2234 tok, huge) — Design: M4 — closed-set slots, structural contradiction prevention
- `m5-enforcement-in-code-audit.md` (~2215 tok, huge) — Design: M5 — enforcement in code, not in the prompt
- `m6-negative-results.md` (~2165 tok, huge) — Design: M6 — negative results as a first-class recorded outcome
- `ra4-entity-equivalence.md` (~737 tok, large) — RA.4 entity equivalence (published in 5.0.3)
- `recall-harness.md` (~1639 tok, huge) — Design: the recall harness — deterministic working memory for search agents
- `v3-mcp-surface-reduction.md` (~1080 tok, large) — v3.0 Design: MCP Tool Surface Reduction
- `v3-multi-tenancy.md` (~1336 tok, large) — v3.0 Design: Multi-Tenancy Foundation
### `docs/`

- `development.md` (~352 tok, medium) — Development Guide
- `docker-deployment.md` (~594 tok, large) — Docker Deployment
### `docs/evidence/5.0.2-f1/`

- `score-contract-after-5.0.2.json` (~21977 tok, huge) — Keys: cases, provenance
- `score-contract-before-6cd37e5.json` (~25044 tok, huge) — Keys: cases, provenance
- `score-contract-report.json` (~1400 tok, large) — Keys: after, before, cases, default_path, monotonicity_after
- `session-scorecard-after-5.0.2-sn000.ndjson` (~23048 tok, huge) — {"first_gold_rank": 1, "n_gold": 3, "n_served": 10, "question_id": "Q0000", "rec
- `session-scorecard-after-5.0.2-sn060.ndjson` (~23056 tok, huge) — {"first_gold_rank": 1, "n_gold": 3, "n_served": 10, "question_id": "Q0000", "rec
- `session-scorecard-after-5.0.2-sn085.ndjson` (~22953 tok, huge) — {"first_gold_rank": 1, "n_gold": 3, "n_served": 10, "question_id": "Q0000", "rec
- `session-scorecard-before-6cd37e5-sn000.ndjson` (~23054 tok, huge) — {"first_gold_rank": 1, "n_gold": 3, "n_served": 10, "question_id": "Q0000", "rec
- `session-scorecard-before-6cd37e5-sn060.ndjson` (~23067 tok, huge) — {"first_gold_rank": 1, "n_gold": 3, "n_served": 10, "question_id": "Q0000", "rec
- `session-scorecard-before-6cd37e5-sn085.ndjson` (~22965 tok, huge) — {"first_gold_rank": 1, "n_gold": 3, "n_served": 10, "question_id": "Q0000", "rec
- `session-scorecard-sn000.json` (~678 tok, large) — Keys: baseline_label, baseline_path, candidate_label, candidate_path, comparisons
- `session-scorecard-sn060.json` (~669 tok, large) — Keys: baseline_label, baseline_path, candidate_label, candidate_path, comparisons
- `session-scorecard-sn085.json` (~674 tok, large) — Keys: baseline_label, baseline_path, candidate_label, candidate_path, comparisons
### `docs/`

- `faq.md` (~381 tok, medium) — FAQ
- `federation-setup.md` (~2406 tok, huge) — mind-mem federation & multi-machine setup
- `getting-started.md` (~493 tok, medium) — Getting Started
- `glossary.md` (~263 tok, medium) — Glossary
- `governance.md` (~3577 tok, huge) — MIND-Mem — governance implementation and boundaries
- `GOVERNED_WRITES.md` (~2664 tok, huge) — Governed writes
- `guardrails.md` (~1920 tok, huge) — GUARDRAIL blocks
- `hf-mind-mem-4b-v2-README.md` (~2438 tok, huge) — mind-mem-4b v2 (2026-04-21)
- `HYPEREDGE_DESIGN_2026-06-17.md` (~1344 tok, large) — Hyperedge + temporal-anchor design
- `install-guide.md` (~2881 tok, huge) — Installation guide — every step + every option
- `integrations.md` (~2529 tok, huge) — Integrations
- `local-viewer.md` (~665 tok, large) — Local memory viewer
- `locomo-v3.4-conv0-results.md` (~475 tok, medium) — LoCoMo v3.4.0 conv-0 results (2026-04-22)
- `maintenance-namespaces.md` (~1623 tok, huge) — `maintenance/` namespaces
- `mcp-integration.md` (~1772 tok, huge) — MCP Integration Guide
- `mcp-tool-examples.md` (~902 tok, large) — MCP Tool Examples
- `MHS_DEVICE_MEMORY.md` (~522 tok, large) — MHS / Device Memory Boundary
- `mic-map.md` (~1686 tok, huge) — MIC/MAP — MIND IR Graph Serialization
- `migration-guide.md` (~421 tok, medium) — Migration Guide
- `migration.md` (~2798 tok, huge) — Migration Guide: mem-os to MIND-Mem
- `MIND_CONFIG_VS_MIND_LANG.md` (~722 tok, large) — Pipeline configuration and MIND language sources
- `mind-kernels.md` (~398 tok, medium) — MIND Kernels
- `mind-mem-4b-setup.md` (~3199 tok, huge) — Setting up the mind-mem-4b model
- `mind-mem-4b-training-runbook.md` (~3653 tok, huge) — mind-mem-4b training runbook (post-v3.10.2 lessons)
- `mind-mem-4b-v2-training-recipe.md` (~2636 tok, huge) — mind-mem 4B full fine-tune — Qwen3.8-4B preparation plan
- `odc-retrieval.md` (~834 tok, large) — Observer-Dependent Cognition in MIND-Mem
- `performance-tuning.md` (~3162 tok, huge) — Performance Tuning
### `docs/plans/`

- `RESTORE-44-WIRING-PLAN.md` (~6120 tok, huge) — Restore-44 Wiring Plan — from restored to reachable-and-working
### `docs/`

- `postgres-parity-audit-2026-06-14.md` (~5466 tok, huge) — mind-mem — Postgres/SQLite backend parity audit (2026-06-14)
- `POST-V4.4.0-ROADMAP-PLAN.md` (~1906 tok, huge) — mind-mem — Post-v4.4.0 Roadmap Plan (reference)
- `protection.md` (~1443 tok, large) — MIND-Mem Library Protection
- `quality-gate.md` (~1267 tok, large) — Quality Gate — Operator Runbook
- `quickstart.md` (~644 tok, large) — MIND-Mem Quickstart
- `recompaction.md` (~3115 tok, huge) — Iterative Re-Compression Engine (Recompaction)
- `red-team-audit.md` (~1164 tok, large) — Behavioral Audit — Operator Runbook
- `RESEARCH_ECOSYSTEM_OFFLINE_RECEIPTS_20261029.md` (~277 tok, medium) — Governed memory consumption of offline research receipts
- `rest-api.md` (~1713 tok, huge) — MIND-Mem REST API
- `review-architecture-v3.2.0.md` (~1919 tok, huge) — Architecture Review — MIND-Mem v3.2.0 (Release Candidate)
- `review-database-v3.2.0.md` (~3171 tok, huge) — Database Review — PostgresBlockStore v3.2.0
- `review-docs-v3.2.0.md` (~1957 tok, huge) — Documentation Review — MIND-Mem v3.2.0
- `review.md` (~1647 tok, huge) — `mm review` — batch approval for the HITL queue
- `review-tests-v3.2.0.md` (~1300 tok, large) — Test Review — MIND-Mem v3.2.0
- `ROADMAP-KERNEL-LIBRARY-2026-12-01.md` (~1824 tok, huge) — Native kernel library: float policy, measurement, identity and lifecycle (2026-12-01)
- `roadmap.md` (~14494 tok, huge) — Roadmap
- `ROADMAP-RETRIEVAL-ACCOUNTABILITY.md` (~2838 tok, huge) — Group R — Retrieval Accountability (memory as rent, not storage)
- `roadmap-v4.md` (~11264 tok, huge) — mind-mem v4.0 — Design Rationale
- `scoring.md` (~517 tok, large) — Scoring System
- `SECURITY_AUDIT_SELF_2026_04.md` (~2270 tok, huge) — MIND-Mem v3.2.0 — Self-Audit Plan (Post-Release Deliverable)
- `security-audit-sow.md` (~3351 tok, huge) — MIND-Mem — External Security Audit Statement of Work (SoW)
### `docs/security-baselines/`

- `bandit-v3.2.0-baseline.json` (~18974 tok, huge) — Keys: errors, generated_at, metrics, results
### `docs/`

- `security-model.md` (~931 tok, large) — Security Model
- `setup.md` (~2308 tok, huge) — Setup
- `SOTA_GAP_RULING_2026-09-03.md` (~8072 tok, huge) — mind-mem SOTA gap ruling, 2026-09-03
### `docs/specs/`

- `retrieval-receipt-canonical-vectors.json` (~1558 tok, huge) — Keys: profile, canonicalization, receipt_golden, rules
- `retrieval-receipt-contract.md` (~8698 tok, huge) — Retrieval receipt contract
- `retrieval-receipt-local-v1.json` (~570 tok, large) — Keys: $schema, $id, title, type, additionalProperties
### `docs/`

- `status.md` (~2163 tok, huge) — MIND-Mem — implementation status (alignment companion)
- `storage-backends.md` (~1826 tok, huge) — Storage Backends
- `storage-migration.md` (~2391 tok, huge) — Storage Backend Migration Guide
- `supply-chain-security.md` (~1096 tok, large) — Supply-Chain Security
- `task-frames.md` (~2945 tok, huge) — Task Frames & the Dead-End Registry
- `testing-guide.md` (~389 tok, medium) — Testing Guide
- `tool-output-architecture.md` (~2067 tok, huge) — Tool-output offload — architecture
- `trajectory-memory.md` (~1346 tok, large) — Trajectory memory
- `troubleshooting.md` (~811 tok, large) — Troubleshooting
- `usage.md` (~2932 tok, huge) — Usage
- `v3.11.0-implementation-plan.md` (~1609 tok, huge) — v3.11.0 Implementation Plan — synthesis from cross-model review
- `v3.11.0-mind-mem-4b-retrain-plan.md` (~1529 tok, huge) — mind-mem-4b v3.11.0 Retrain Plan
- `v3.1.9-self-audit.md` (~1391 tok, large) — Self-audit after v3.1.9
- `v3.2.0-atomicity-scope-plan.md` (~1678 tok, huge) — v3.2.0 — Atomicity scope plan (§2.2)
- `v3.2.0-blockstore-routing-plan.md` (~2113 tok, huge) — v3.2.0 — Apply engine → BlockStore routing plan
- `v3.2.0-mcp-decomposition-plan.md` (~2575 tok, huge) — v3.2.0 — MCP server decomposition plan
- `v3.2.0-release-notes.md` (~1883 tok, huge) — MIND-Mem v3.2.0 — Production Deployment Release
- `v3.2.1-release-notes.md` (~1302 tok, large) — MIND-Mem v3.2.1 release notes
- `v3.3.0-release-notes.md` (~1129 tok, large) — MIND-Mem v3.3.0 release notes
- `v3.4.0-release-notes.md` (~1189 tok, large) — MIND-Mem v3.4.0 release notes
- `v3.4.0-roadmap-llm-consensus.md` (~1269 tok, large) — v3.4.0 roadmap — path to 90+ on LoCoMo
- `v4-audit-2026-05-10.md` (~979 tok, large) — v4 architecture audit — 2026-05-10
- `v4-release.md` (~6313 tok, huge) — v4.0.0 Release Notes
- `workspace-structure.md` (~352 tok, medium) — Workspace Structure
### `examples/`

- `basic_usage.py` (~399 tok, medium) — Basic mind-mem usage example.
- `mic_map_quickstart.py` (~732 tok, large) — MIC/MAP quickstart — emit, parse, round-trip, stream.
- `README.md` (~72 tok, small) — MIND-Mem Examples
### `.gemini/`

- `settings.json` (~28 tok, tiny) — Keys: system_instruction
### `.githooks/`

- `pre-commit` (~98 tok, small) — #!/usr/bin/env bash
### `.github/`

- `CODEOWNERS` (~25 tok, tiny) — # Default owners
- `copilot-instructions.md` (~71 tok, small) — mind-mem: GitHub Copilot workspace instructions
- `dependabot.yml` (~289 tok, medium) — version: 2
- `FUNDING.yml` (~4 tok, tiny) — github: star-ga
### `.github/ISSUE_TEMPLATE/`

- `bug_report.md` (~78 tok, small) — Description
- `feature_request.md` (~101 tok, small) — Description
### `.github/`

- `labels.yml` (~216 tok, medium)
- `mlc_config.json` (~55 tok, small) — Keys: ignorePatterns, timeout, retryOn429, aliveStatusCodes
- `pilot-issues.md` (~3595 tok, huge) — Pilot Week Issues (Feb 19-25)
- `pull_request_template.md` (~87 tok, small) — Summary
### `.github/scripts/`

- `pr_review.py` (~1332 tok, large) — PR review + public-leak check for this repository (comment only; never pushes or merges)."""
### `.github/`

- `SECURITY_CONTACTS.md` (~124 tok, small) — Security Contacts
### `.github/workflows/`

- `audit-pinned.yml` (~412 tok, medium) — name: Audit Pinned Models
- `benchmark.yml` (~761 tok, large) — name: Benchmark
- `ci.yml` (~10345 tok, huge) — name: CI
- `codeql.yml` (~265 tok, medium) — name: CodeQL
- `dependency-review.yml` (~156 tok, small) — name: Dependency Review
- `docs.yml` (~261 tok, medium) — name: Docs
- `label-sync.yml` (~111 tok, small) — name: Label Sync
- `pr-review.yml` (~1152 tok, large) — name: pr-review
- `public-text-gates.yml` (~335 tok, medium) — name: Public-text gates
- `red-team.yml` (~385 tok, medium) — name: Red Team Audit
- `release.yml` (~6919 tok, huge) — name: Release
- `security.yml` (~3584 tok, huge) — name: Supply-Chain Security
- `stale.yml` (~242 tok, medium) — name: Stale Issues
- `web.yml` (~485 tok, medium) — name: Web Console
### `hooks/`

- `hooks.json` (~79 tok, small) — Keys: hooks
### `hooks/openclaw/mind-mem/`

- `handler.js` (~941 tok, large) — Resolve MIND_MEM_WORKSPACE from hook config env, process env, or default
- `HOOK.md` (~270 tok, medium) — Mind Mem
### `hooks/`

- `session-end.sh` (~556 tok, large) — mind-mem Stop hook — runs auto-capture if enabled
- `session-start.sh` (~515 tok, large) — mind-mem SessionStart hook — prints health summary for context injection
### `intelligence/`

- `BRIEFINGS.md` (~113 tok, small) — Intelligence Briefings
### `intelligence/state/snapshots/`

- `S-2026-04-13.json` (~114 tok, small) — Keys: date, generated_at, decisions, tasks, projects
### `lib/`

- `kernels.c` (~2451 tok, huge)
### `mind/`

- `abstention.mind` (~215 tok, medium) — Confidence gating: decide whether to abstain from answering
- `adversarial.mind` (~156 tok, small)
- `answer.mind` (~1294 tok, large)
- `bm25.mind` (~480 tok, medium) — BM25F scoring kernel with field boosts and length normalization
- `category.mind` (~395 tok, medium) — Category distillation scoring kernel
- `cognitive.mind` (~436 tok, medium)
- `cross_encoder.mind` (~174 tok, small)
- `ensemble.mind` (~237 tok, medium)
- `evidence.mind` (~232 tok, medium)
- `governance.mind` (~1543 tok, huge)
- `graph.mind` (~235 tok, medium)
- `hybrid.mind` (~169 tok, small)
- `importance.mind` (~246 tok, medium) — A-MEM: auto-maintained importance scores for memory blocks
- `intent.mind` (~149 tok, small)
- `prefetch.mind` (~256 tok, medium) — Prefetch context scoring kernel
- `query_plan.mind` (~266 tok, medium)
- `ranking.mind` (~227 tok, medium) — Evidence ranking: combine multiple scoring signals for final ranking
- `README.md` (~853 tok, large) — MIND kernels and pipeline configuration
- `recall.mind` (~207 tok, medium)
- `reranker.mind` (~412 tok, medium) — Deterministic reranking features (no model needed)
- `rerank.mind` (~146 tok, small)
- `rm3.mind` (~189 tok, small)
- `rrf.mind` (~197 tok, small) — RRF: fuse ranked lists from multiple retrievers
- `session.mind` (~155 tok, small)
- `temporal.mind` (~113 tok, small)
- `trajectory.mind` (~440 tok, medium)
- `truth.mind` (~218 tok, medium)
### `.roo/`

- `system-prompt.md` (~22 tok, tiny) — mind-mem
### `scripts/`

- `alignment_authorities.py` (~9117 tok, huge) — Where each counted doc claim gets its TRUE value from.
- `anatomy-hook.sh` (~237 tok, medium) — anatomy-hook.sh — Git pre-commit hook to refresh ANATOMY.md
- `anatomy.sh` (~2278 tok, huge) — anatomy — Generate ANATOMY.md for any repo
- `arch_gate.sh` (~400 tok, medium) — arch_gate.sh - architectural-governance gate (arch-mind). Re-scans the tree
- `bandit_gate.py` (~3203 tok, huge) — # Copyright 2026 STARGA, Inc.
- `build_integrity_manifest.py` (~681 tok, large) — Bake ``_integrity_manifest.json`` into the package before wheel build.
- `build_release_sbom.py` (~5125 tok, huge) — Generate and validate the release SBOM for the built wheel.
- `check_author_identity.sh` (~2096 tok, huge) — check_author_identity.sh — enforce the allowed author and committer identity pairs.
- `check_built_integrity.py` (~3938 tok, huge) — Fail-closed verification of the integrity manifest in release archives.
- `check_ci_green.py` (~5240 tok, huge) — Release gate: CI must have concluded success for the EXACT commit being released.
- `check_claims.sh` (~385 tok, medium) — Cross-repo docs-claim regression gate (mind-mem side).
- `check_code_scanning_alerts.py` (~5185 tok, huge) — Release gate: zero open code-scanning alerts, AND proof the scanner actually ran.
- `check_docs_alignment.py` (~17302 tok, huge) — Recompute every counted doc claim from its authority and fail on drift.
- `check_index_absence.py` (~2246 tok, huge) — Release gate: the version being released must not exist on the index in ANY state.
- `check_reachable_modules.py` (~4754 tok, huge) — # Copyright 2026 STARGA, Inc.
- `check_roadmap_ticks.py` (~4548 tok, huge) — # Copyright 2026 STARGA, Inc.
- `check_tool_surface.py` (~4152 tok, huge) — Reachability, applied to the MCP tool surface.
- `count_mcp_tools.py` (~6317 tok, huge) — Count registered MCP tools and assert the count matches PROJECT.md.
- `docs-alignment-hook.sh` (~455 tok, medium) — docs-alignment-hook.sh — Git pre-commit step to refresh derived doc counts.
- `gen_skill_cli_reference.py` (~3037 tok, huge) — # Copyright 2026 STARGA, Inc.
- `pre-commit-hook.sh` (~556 tok, large) — Author guard (chained first: a wrong-identity commit must never be created).
- `pre-push-hook.sh` (~472 tok, medium) — pre-push-hook.sh — the last LOCAL gate before an identity becomes public.
- `public_text_allow.py` (~1625 tok, huge) — # Copyright 2026 STARGA, Inc.
- `public_text_gates.py` (~2726 tok, huge) — # Copyright 2026 STARGA, Inc.
- `public_text_rules.py` (~2124 tok, huge) — # Copyright 2026 STARGA, Inc.
- `reachability_baseline.txt` (~366 tok, medium) — api.grpc_server  # waiting: a named client integration that requires gRPC (strea
- `regen_bash_literals.py` (~424 tok, medium) — Regenerate src/mind_mem/_task_status_literals.sh from enums.py.
- `require_named_controls.py` (~1275 tok, large) — # Copyright 2026 STARGA, Inc.
- `roadmap_public_text.py` (~1458 tok, large) — # Copyright 2026 STARGA, Inc.
### `sdk/go/`

- `client.go` (~1255 tok, large) — Option is a functional option for NewClient.
- `client_test.go` (~3805 tok, huge) — Helpers
- `doc.go` (~334 tok, medium) — Package mindmem is the official Go SDK for the mind-mem REST API.
- `errors.go` (~640 tok, large) — APIError is returned for any non-2xx response from the mind-mem server.
- `.gitignore` (~5 tok, tiny) — *.test
- `go.mod` (~198 tok, small) — // The /v5 suffix is required, not cosmetic. This is a subdirectory module in
- `methods.go` (~632 tok, large) — recallRequest is the JSON body POST /v1/recall accepts. Field names and the
- `README.md` (~733 tok, large) — MIND-Mem Go SDK
- `response_contract_test.go` (~889 tok, large) — Copyright 2026 STARGA, Inc.
- `routes.go` (~667 tok, large) — Route is one REST operation this client knows how to call, expressed in the
### `sdk/go/testdata/contract/`

- `block.json` (~97 tok, small) — Keys: _schema_version, block_id, found, block
- `contradictions.json` (~29 tok, tiny) — Keys: _schema_version, status, contradictions, message
- `health.json` (~43 tok, tiny) — Keys: _schema_version, status, schema_version, api_version, workspace
- `health_public.json` (~26 tok, tiny) — Keys: _schema_version, status, schema_version, api_version
- `recall.json` (~416 tok, medium) — Keys: _schema_version, backend, query, query_id, count
- `scan.json` (~64 tok, small) — Keys: _schema_version, backend, checks
### `sdk/go/`

- `types.go` (~762 tok, large) — Copyright 2026 STARGA, Inc.
### `sdk/js/`

- `.gitignore` (~7 tok, tiny) — node_modules/
- `package.json` (~292 tok, medium) — Keys: name, private, version, description, license
- `package-lock.json` (~3332 tok, huge) — Keys: name, version, lockfileVersion, requires, packages
- `README.md` (~911 tok, large) — @star-ga/mind-mem-client
### `sdk/js/src/`

- `client.ts` (~1476 tok, large) — Normalise: strip trailing slash so path joining is consistent.
- `errors.ts` (~438 tok, medium) — Restore prototype chain (required when extending built-ins in TS)
- `index.ts` (~140 tok, small)
- `routes.ts` (~607 tok, large)
- `types.ts` (~452 tok, medium) — Copyright 2026 STARGA, Inc.
### `sdk/js/test/`

- `client.test.ts` (~2987 tok, huge) — Minimal fetch mock helpers
- `response-contract.test.ts` (~667 tok, large) — Copyright 2026 STARGA, Inc.
### `sdk/js/`

- `tsconfig.json` (~139 tok, small) — Keys: compilerOptions, include, exclude
- `tsconfig.test.json` (~183 tok, small) — Keys: //, extends, compilerOptions, include, exclude
### `sdk/release/`

- `pack_js.py` (~2256 tok, huge) — # Copyright 2026 STARGA, Inc.
- `README.md` (~759 tok, large) — SDK release path
- `version.py` (~1702 tok, huge) — # Copyright 2026 STARGA, Inc.
### `sdk/spec/`

- `asyncapi.json` (~835 tok, large) — Keys: asyncapi, channels, components, defaultContentType, info
### `sdk/spec/fixtures/`

- `block.json` (~97 tok, small) — Keys: _schema_version, block_id, found, block
- `contradictions.json` (~29 tok, tiny) — Keys: _schema_version, status, contradictions, message
- `health.json` (~43 tok, tiny) — Keys: _schema_version, status, schema_version, api_version, workspace
- `health_public.json` (~26 tok, tiny) — Keys: _schema_version, status, schema_version, api_version
- `README.md` (~251 tok, medium) — REST response contract fixtures
- `recall.json` (~416 tok, medium) — Keys: _schema_version, backend, query, query_id, count
- `scan.json` (~64 tok, small) — Keys: _schema_version, backend, checks
### `sdk/spec/`

- `openapi.json` (~5198 tok, huge) — Keys: components, info, openapi, paths
- `README.md` (~968 tok, large) — API specifications
### `security/`

- `api-security-2026-04-28.md` (~5929 tok, huge) — MIND-Mem v3.1.8 — API / MCP Surface Security Audit
- `api-security-review-2026-04-28.md` (~3564 tok, huge) — MIND-Mem API Security Review — 2026-04-28
- `code-scanning-triage-2026-09-04.md` (~6862 tok, huge) — Code-scanning triage — historical findings and follow-up
- `threat-model-2026-04-28.md` (~1517 tok, huge) — MIND-Mem Threat Model — 2026-04-28
- `threat-model-online-trainer.md` (~6824 tok, huge) — MIND-Mem Threat Model — `online_trainer.py` (T-009) — 2026-08-31
### `skills/apply-proposal/`

- `SKILL.md` (~345 tok, medium) — /apply — Apply Proposals
### `skills/integrity-scan/`

- `SKILL.md` (~376 tok, medium) — /scan — Memory Integrity Scan
### `skills/memory-recall/`

- `SKILL.md` (~549 tok, large) — /recall — Memory Search
### `skills/mind-mem/references/`

- `cli.md` (~14327 tok, huge) — `mm` command reference
- `configuration.md` (~1375 tok, large) — Configuration
- `faq.md` (~884 tok, large) — FAQ
- `install.md` (~1365 tok, large) — Installing mind-mem
- `mcp-vs-cli.md` (~765 tok, large) — MCP server or CLI?
- `troubleshooting.md` (~1278 tok, large) — Troubleshooting
### `skills/mind-mem/`

- `SKILL.md` (~1765 tok, huge) — mind-mem — CLI user manual
### `src/`

- `mcp_server.py` (~280 tok, medium) — Wheel-level compatibility module for `mind_mem.mcp_server`.
### `src/mind_mem/`

- `abstention_classifier.py` (~3316 tok, huge) — Deterministic adversarial abstention classifier for Mind-Mem.
- `abstention_eval.py` (~2621 tok, huge) — # Copyright 2026 STARGA, Inc.
- `abstention_store.py` (~4001 tok, huge) — # Copyright 2026 STARGA, Inc.
- `accountability_dashboard.py` (~6670 tok, huge) — # Copyright 2026 STARGA, Inc.
- `accountability_views.py` (~10307 tok, huge) — # Copyright 2026 STARGA, Inc.
- `acl_file.py` (~2346 tok, huge) — # Copyright 2026 STARGA, Inc.
- `admissibility.py` (~6855 tok, huge) — What recall is allowed to serve — the servability allow-list.
- `admission.py` (~13181 tok, huge) — # Copyright 2026 STARGA, Inc.
- `agent_bridge.py` (~5340 tok, huge) — # Copyright 2026 STARGA, Inc.
- `agent_messaging.py` (~2909 tok, huge) — # Copyright 2026 STARGA, Inc.
- `alerting.py` (~2738 tok, huge) — # Copyright 2026 STARGA, Inc.
- `alert_urls.py` (~1873 tok, huge) — # Copyright 2026 STARGA, Inc.
- `anchoring.py` (~4297 tok, huge) — # Copyright 2026 STARGA, Inc.
- `answer_facts.py` (~3637 tok, huge) — Deterministic facts computed from the evidence before the answerer sees it.
- `answer_quality.py` (~3055 tok, huge) — Answer-quality layer: verification + self-consistency + per-category spec.
### `src/mind_mem/api/`

- `api_keys.py` (~2717 tok, huge) — Per-agent API key store for the mind-mem REST API.
- `auth.py` (~4581 tok, huge) — OIDC/SSO authentication for the mind-mem REST API.
- `grpc_server.py` (~4235 tok, huge) — gRPC wire protocol for mind-mem (v4.0 prep).
- `__init__.py` (~20 tok, tiny)
- `rest.py` (~17517 tok, huge) — REST API layer for mind-mem (v3.2.0, v3.2.1 hardening).
### `src/mind_mem/`

- `append_only.py` (~3657 tok, huge) — # Copyright 2026 STARGA, Inc.
- `apply_created.py` (~634 tok, large) — # Copyright 2026 STARGA, Inc.
- `apply_create.py` (~891 tok, large) — # Copyright 2026 STARGA, Inc.
- `apply_restore_record.py` (~394 tok, medium) — # Copyright 2026 STARGA, Inc.
- `apply_state.py` (~656 tok, large) — # Copyright 2026 STARGA, Inc.
- `apply_undo.py` (~4360 tok, huge) — # Copyright 2026 STARGA, Inc.
- `apply_writes.py` (~1682 tok, huge) — # Copyright 2026 STARGA, Inc.
- `approval_identity.py` (~3944 tok, huge) — Separation of duties: the approver is not the proposer.
- `audit_chain.py` (~6665 tok, huge) — mind-mem field-level audit sidecar — tamper-evident append-only ledger.
- `audit_context.py` (~4198 tok, huge) — Request-scoped audit attribution for mind-mem's network transports.
- `audit_pinned.py` (~3194 tok, huge) — Pinned-model audit pipeline — release-CI gate for ``mind-mem.json``.
- `auto_resolver.py` (~3194 tok, huge) — mind-mem Automatic Contradiction Resolution Suggestions.
- `axis_recall.py` (~5249 tok, huge) — # Copyright 2026 STARGA, Inc.
- `backup_restore.py` (~5228 tok, huge) — mind-mem Backup & Restore CLI. Zero external deps.
- `baseline_snapshot.py` (~4176 tok, huge) — Baseline snapshot for intent drift detection.
### `src/mind_mem/bench/`

- `ab_agent.py` (~2139 tok, huge) — Agent adapters: the one component the harness does not own.
- `ab_arms.py` (~3998 tok, huge) — The two arms, and the invariants that make "memory is the only variable" true.
- `ab_cli.py` (~3334 tok, huge) — ``mind-mem-bench-ab`` -- run the with-memory versus without-memory comparison.
- `ab_grade.py` (~1294 tok, large) — Machine-checked grading. A task passes iff its named tests pass.
- `ab_harness.py` (~3755 tok, huge) — Drive both arms over a task set and produce one number with its uncertainty.
- `ab_report.py` (~2631 tok, huge) — Pool several A/B run artifacts into one delta, with its uncertainty.
- `ab_seed.py` (~2521 tok, huge) — Seed the memory arm from material that existed BEFORE the task's commit.
- `ab_stats.py` (~1524 tok, huge) — The delta, with its uncertainty attached.
- `ab_task.py` (~1210 tok, large) — The unit of the with-memory versus without-memory comparison.
- `eval_adapter.py` (~1250 tok, large) — Pluggable retrieval-eval adapter contract + pipeline self-assertion.
- `eval_adapters.py` (~8254 tok, huge) — Concrete retrieval-eval adapters.
- `eval_scorer.py` (~1122 tok, large) — Dual-protocol retrieval scoring for the eval harness.
- `__init__.py` (~696 tok, large) — mind-mem benchmark harnesses — scalar metrics over the live corpus.
- `longmemeval_suite.py` (~4270 tok, huge) — LongMemEval-S consolidation harness — one loop, any adapter, self-asserting.
- `repo_task_cli.py` (~3637 tok, huge) — Generate ``benchmarks/tasks/real_repo_tasks.json`` -- the A/B task set.
- `repo_task_mining.py` (~3145 tok, huge) — Mine this repository's own git history for machine-checkable agent tasks.
- `repo_task_validation.py` (~4291 tok, huge) — Execute a mined commit to prove it is a real red->green task.
### `src/mind_mem/`

- `block_cas.py` (~3566 tok, huge) — # Copyright 2026 STARGA, Inc.
- `block_create.py` (~4615 tok, huge) — # Copyright 2026 STARGA, Inc.
- `block_lineage.py` (~6190 tok, huge) — Typed block-lineage edges + bounded BFS reader (v3.11.0+, Pattern 3).
- `block_line_probe.py` (~874 tok, large) — Does the block parser read a line of a field value as structure? Asked of the parser itself.
- `block_lookup.py` (~957 tok, large) — # Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
- `block_maturity.py` (~3317 tok, huge) — Block maturity metric — consolidation gate (Group H, v4.0.x).
- `block_metadata.py` (~5685 tok, huge) — mind-mem A-MEM — auto-evolving block metadata.
- `block_parser.py` (~8762 tok, huge) — Mind Mem Block Parser v1.0 — Self-hosted, zero external dependencies.
- `block_provenance.py` (~2729 tok, huge) — Provenance-rich blocks — optional actor/session/tool/source metadata.
- `block_store_encrypted.py` (~5828 tok, huge) — # Copyright 2026 STARGA, Inc.
- `block_store_postgres.py` (~22255 tok, huge) — PostgresBlockStore — PostgreSQL-backed BlockStore for mind-mem v3.2.0.
- `block_store_postgres_replica.py` (~3607 tok, huge) — v3.2.0 — read-replica routing for PostgresBlockStore.
- `block_store.py` (~16794 tok, huge) — BlockStore abstraction — decouples block access from storage format.
- `bootstrap_corpus.py` (~4071 tok, huge) — mind-mem Bootstrap Corpus — one-time backfill from existing knowledge sources.
- `boundary_witness.py` (~3878 tok, huge) — # Copyright 2026 STARGA, Inc.
- `calibration.py` (~8306 tok, huge) — Calibration feedback loop — track retrieval quality and adjust block ranking.
- `capture_block.py` (~1475 tok, large) — # Copyright 2026 STARGA, Inc.
- `capture.py` (~6244 tok, huge) — mind-mem Auto-Capture Engine with Structured Extraction. Zero external deps.
- `category_distiller.py` (~6359 tok, huge) — mind-mem Category Distiller — auto-generates thematic summary files from memory blocks.
- `causal_confidence.py` (~1199 tok, large) — Confidence along causal-dependency chains, for ``traverse_graph``.
- `causal_graph.py` (~4692 tok, huge) — mind-mem Temporal Causal Graph — directed dependency tracking with staleness.
- `causal_lm_loader.py` (~552 tok, large) — Load causal language models with the narrow Qwen3.5 config workaround.
- `chain_of_note.py` (~1498 tok, large) — Chain-of-note evidence packing (v3.4.0).
- `change_stream.py` (~3164 tok, huge) — # Copyright 2026 STARGA, Inc.
- `chat_citations.py` (~2480 tok, huge) — Citation extraction + validation for the conversational chat layer.
- `chat_cli.py` (~1135 tok, large) — ``mind-mem-chat`` — ask a workspace a question, get cited answers.
- `chat_generators.py` (~2047 tok, huge) — Pluggable answer generators for the conversational chat layer.
- `chat_memory.py` (~10925 tok, huge) — Conversational chat layer — grounded answers with ``[[block_id]]`` citations.
- `check_version.py` (~1189 tok, large) — Version consistency checker for mind-mem.
- `client_config_io.py` (~1116 tok, large) — # Copyright 2026 STARGA, Inc.
- `client_mcp.py` (~2905 tok, huge) — # Copyright 2026 STARGA, Inc.
- `client_paths.py` (~291 tok, medium) — # Copyright 2026 STARGA, Inc.
- `client_registry_data.py` (~6077 tok, huge) — # Copyright 2026 STARGA, Inc.
- `client_registry.py` (~347 tok, medium) — # Copyright 2026 STARGA, Inc.
- `client_registry_schema.py` (~2342 tok, huge) — # Copyright 2026 STARGA, Inc.
- `client_restore.py` (~1500 tok, huge) — # Copyright 2026 STARGA, Inc.
- `client_writers.py` (~5542 tok, huge) — # Copyright 2026 STARGA, Inc.
- `closed_slots.py` (~6490 tok, huge) — Closed, versioned fact slots on the governed Markdown store.
- `codepoint_sanitize.py` (~2007 tok, huge) — Invisible-Unicode codepoint sanitization for block ingestion (security).
- `coding_schemas.py` (~2127 tok, huge) — mind-mem Coding-Native Memory Schemas.
- `cognitive_forget.py` (~3179 tok, huge) — # Copyright 2026 STARGA, Inc.
- `compaction.py` (~6554 tok, huge) — mind-mem Compaction & GC Engine. Zero external deps.
- `compiled_truth.py` (~8420 tok, huge) — mind-mem Compiled Truth — synthesized entity pages with append-only evidence.
### `src/mind_mem/compliance/`

- `audit.py` (~995 tok, large) — # Copyright 2026 STARGA, Inc.
- `detectors.py` (~4248 tok, huge) — # Copyright 2026 STARGA, Inc.
- `export.py` (~3347 tok, huge) — # Copyright 2026 STARGA, Inc.
- `__init__.py` (~1055 tok, large) — # Copyright 2026 STARGA, Inc.
- `prewrite.py` (~1547 tok, huge) — # Copyright 2026 STARGA, Inc.
- `provenance_policy.py` (~1878 tok, huge) — # Copyright 2026 STARGA, Inc.
- `redaction.py` (~2366 tok, huge) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/`

- `compressors.py` (~2253 tok, huge) — Real `Compressor` implementations for mind_mem.recompaction. Zero new deps.
- `conflict_resolver.py` (~5810 tok, huge) — mind-mem Automated Conflict Resolution Pipeline. Zero external deps.
- `connection_manager.py` (~3185 tok, huge) — SQLite connection manager with read/write separation and WAL mode.
- `_conn_lease.py` (~599 tok, large) — In-flight protection for cached ConnectionManagers.
- `consensus_vote.py` (~2067 tok, huge) — Quorum-based consensus voting on contradictions (v3.3.0).
- `consolidation_maturity_gate.py` (~2590 tok, huge) — # Copyright 2026 STARGA, Inc.
- `content_lifecycle.py` (~3292 tok, huge) — # Copyright 2026 STARGA, Inc.
- `context_core.py` (~4313 tok, huge) — # Copyright 2026 STARGA, Inc.
- `contradiction_detector.py` (~7341 tok, huge) — mind-mem Contradiction Detector — Surface conflicts at the governance gate.
- `contradiction_summary.py` (~585 tok, large) — Summaries of a statement-level contradiction scan, for the ``scan`` tool.
- `core_export.py` (~8336 tok, huge) — # Copyright 2026 STARGA, Inc.
- `corpus_registry.py` (~5767 tok, huge) — Central corpus path registry for mind-mem.
- `corroboration.py` (~2189 tok, huge) — # Copyright 2026 STARGA, Inc.
- `cron_runner.py` (~3668 tok, huge) — mind-mem Cron Runner — single entry point for all periodic jobs. Zero external deps.
- `cross_encoder_reranker.py` (~1613 tok, huge) — mind-mem Optional Cross-Encoder Reranker.
- `cross_ledger.py` (~7869 tok, huge) — # Copyright 2026 STARGA, Inc.
- `daemon.py` (~3623 tok, huge) — Background daemon — `mm daemon` (v3.9.0 candidate).
- `data_marking.py` (~1133 tok, large) — # Copyright 2026 STARGA, Inc.
- `dead_ends.py` (~3969 tok, huge) — # Copyright 2026 STARGA, Inc.
- `dedup.py` (~4593 tok, huge) — mind-mem 4-layer deduplication filter for search results.
- `deleted_journal_pg.py` (~952 tok, large) — # Copyright 2026 STARGA, Inc.
- `dream_cycle.py` (~15532 tok, huge) — mind-mem Dream Cycle — autonomous memory enrichment. Zero external deps.
- `drift_detector.py` (~5752 tok, huge) — mind-mem Semantic Belief Drift Detection.
- `edge_grounded_answer.py` (~6356 tok, huge) — # Copyright 2026 STARGA, Inc.
- `edge_proposal_claim.py` (~881 tok, large) — # Copyright 2026 STARGA, Inc.
- `encryption.py` (~8464 tok, huge) — mind-mem Encryption at Rest — optional authenticated encryption for blocks.
- `entity_ingest.py` (~3332 tok, huge) — mind-mem Entity Ingestion — regex-based entity extraction. Zero external deps.
- `entity_merge_claim.py` (~1202 tok, large) — # Copyright 2026 STARGA, Inc.
- `entity_prefetch.py` (~3078 tok, huge) — Entity-graph prefetch for recall (v3.3.0 Tier 3 #8).
- `enums.py` (~3698 tok, huge) — Centralised enum definitions for mind-mem.
- `error_codes.py` (~1918 tok, huge) — mind-mem Error Codes — structured error classification.
- `event_fanout.py` (~4869 tok, huge) — Governance event fan-out (v4.0 prep).
- `evidence_bundle.py` (~2205 tok, huge) — Structured evidence bundle for answerer co-design (v3.3.0 Tier 3 #7).
- `evidence_objects.py` (~15297 tok, huge) — # Copyright 2026 STARGA, Inc.
- `evidence_packer.py` (~3313 tok, huge) — Deterministic evidence packer for Mind-Mem.
- `evidence_recovery.py` (~10620 tok, huge) — # Copyright 2026 STARGA, Inc.
- `extraction_feedback.py` (~1990 tok, huge) — mind-mem Extraction Quality Feedback Tracker.
- `extractor.py` (~7670 tok, huge) — mind-mem Entity & Fact Extractor (Regex NER-lite). Zero external deps.
- `fact_slots.py` (~19820 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_fault_points.py` (~452 tok, medium) — # Copyright 2026 STARGA, Inc.
- `feature_gate.py` (~2240 tok, huge) — Shared config-resolver for retrieval features (architect audit item #6).
- `federation_connect.py` (~3549 tok, huge) — # Copyright 2026 STARGA, Inc.
- `field_audit.py` (~3103 tok, huge) — mind-mem Per-Field Mutation Audit — tracks individual field changes.
- `frame_fields.py` (~2143 tok, huge) — # Copyright 2026 STARGA, Inc.
- `governance_bench.py` (~1855 tok, huge) — mind-mem Governance Benchmark Suite.
- `governance_gate.py` (~23279 tok, huge) — # Copyright 2026 STARGA, Inc.
- `governance_raft.py` (~2474 tok, huge) — Raft-style consensus wrapper for governance writes (v4.0 prep).
- `granularity_align.py` (~6304 tok, huge) — Granularity / abstraction alignment — named merge operation (Group H, v4.0.x).
- `graph_ingest.py` (~7351 tok, huge) — Corpus → typed knowledge-graph ingestion (HITL-gated).
- `graph_recall.py` (~4634 tok, huge) — Multi-hop graph traversal for recall (v3.3.0 Tier 1 #2).
- `graph_schema.py` (~2094 tok, huge) — # Copyright 2026 STARGA, Inc.
- `guardrail_patterns.py` (~1463 tok, large) — # Copyright 2026 STARGA, Inc.
- `guardrails.py` (~6254 tok, huge) — # Copyright 2026 STARGA, Inc.
- `guardrail_surface.py` (~1704 tok, huge) — # Copyright 2026 STARGA, Inc.
- `hash_chain_v2.py` (~11024 tok, huge) — # Copyright 2026 STARGA, Inc.
- `hook_installer.py` (~5612 tok, huge) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/importers/`

- `engine.py` (~9877 tok, huge) — # Copyright 2026 STARGA, Inc.
- `fs_source.py` (~2995 tok, huge) — # Copyright 2026 STARGA, Inc.
- `__init__.py` (~1998 tok, huge) — # Copyright 2026 STARGA, Inc.
- `note_parsers.py` (~3770 tok, huge) — # Copyright 2026 STARGA, Inc.
- `okf_source.py` (~1885 tok, huge) — # Copyright 2026 STARGA, Inc.
- `parsers.py` (~4018 tok, huge) — # Copyright 2026 STARGA, Inc.
- `qdrant_source.py` (~2324 tok, huge) — # Copyright 2026 STARGA, Inc.
- `quarantine.py` (~5590 tok, huge) — # Copyright 2026 STARGA, Inc.
- `records.py` (~1082 tok, large) — # Copyright 2026 STARGA, Inc.
- `_shared.py` (~947 tok, large) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/`

- `inbox_archive.py` (~529 tok, large) — # Copyright 2026 STARGA, Inc.
- `inbox.py` (~8735 tok, huge) — Inbox folder ingestion — `mm inbox-watch` (v3.9.0 candidate).
- `inbox_write.py` (~859 tok, large) — # Copyright 2026 STARGA, Inc.
- `ingestion_pipeline.py` (~8071 tok, huge) — # Copyright 2026 STARGA, Inc.
- `ingest_landing.py` (~431 tok, medium) — # Copyright 2026 STARGA, Inc.
- `__init__.py` (~1030 tok, large) — # Mind Mem — Memory + Immune System for AI agents
- `init_workspace.py` (~6584 tok, huge) — mind-mem workspace initializer. Zero external deps (Postgres optional).
- `intel_ids.py` (~486 tok, medium) — # Copyright 2026 STARGA, Inc.
- `intel_scan.py` (~14807 tok, huge) — Mind Mem Intelligence Scanner v2.0 — Self-hosted, zero external dependencies.
- `intent_router.py` (~3143 tok, huge) — mind-mem Intent Router — 9-type adaptive query intent classification.
- `interaction_signals.py` (~4437 tok, huge) — # Copyright 2026 STARGA, Inc.
- `iterative_recall.py` (~2856 tok, huge) — Iterative chain-of-retrieval for multi-hop evidence (v3.4.0).
- `kalman_belief.py` (~4672 tok, huge) — # Copyright 2026 STARGA, Inc.
- `kg_fusion.py` (~2131 tok, huge) — Typed knowledge-graph fusion into recall (opt-in, default OFF).
- `knowledge_graph.py` (~22545 tok, huge) — # Copyright 2026 STARGA, Inc.
- `ledger_anchor.py` (~1944 tok, huge) — # Copyright 2026 STARGA, Inc.
- `lifecycle_evidence.py` (~4750 tok, huge) — # Copyright 2026 STARGA, Inc.
- `lineage_kinds.py` (~892 tok, large) — Every explicit lineage kind of a block pair, kept apart from the one-row ``co_retrieval`` edge.
- `lineage_staleness.py` (~2108 tok, huge) — Lineage→staleness propagation (v3.12.0, Theme C).
- `lint_autofix.py` (~2148 tok, huge) — # Copyright 2026 STARGA, Inc.
- `lint.py` (~3856 tok, huge) — # Copyright 2026 STARGA, Inc.
- `llm_extractor.py` (~10385 tok, huge) — mind-mem LLM Entity & Fact Extractor (Optional, config-gated).
- `llm_noise_profile.py` (~5228 tok, huge) — # Copyright 2026 STARGA, Inc.
- `maintenance_migrate.py` (~2836 tok, huge) — v3.2.0 §2.2 — one-shot migration helper for ``maintenance/`` subdivision.
- `maturity_breadth_scan.py` (~3027 tok, huge) — # Copyright 2026 STARGA, Inc.
- `mcp_entry.py` (~495 tok, medium) — Thin entry point for the ``mind-mem-mcp`` console script.
### `src/mind_mem/mcp/infra/`

- `acl.py` (~10321 tok, huge) — Per-tool ACL — scope enforcement for the MCP surface.
- `anon_http.py` (~708 tok, large) — # Copyright 2026 STARGA, Inc.
- `config.py` (~1315 tok, large) — ``mind-mem.json`` config loading + configurable limits.
- `constants.py` (~98 tok, small) — MCP-surface-wide constants shared by the infra submodules.
- `http_auth.py` (~2293 tok, huge) — HTTP bearer-token authentication helpers for the MCP surface.
- `__init__.py` (~838 tok, large) — MCP infrastructure compatibility exports, resolved only when requested.
- `observability.py` (~2979 tok, huge) — Observability + DB-busy helpers for the MCP surface.
- `rate_limit.py` (~1147 tok, large) — Per-client sliding-window rate limiter for the MCP surface.
- `workspace.py` (~2348 tok, huge) — Workspace resolution + path-safety helpers.
### `src/mind_mem/mcp/`

- `__init__.py` (~215 tok, medium) — v3.2.0 §1.2 decomposition namespace — subpackage for MCP server modules.
- `resources.py` (~4316 tok, huge) — MCP ``@mcp.resource`` declarations.
### `src/mind_mem/`

- `mcp_server.py` (~2381 tok, huge) — Mind-Mem MCP Server — public facade (v3.2.0 §1.2 PR-final shim).
### `src/mind_mem/mcp/`

- `server.py` (~3727 tok, huge) — FastMCP instance + ``main()`` entry point for the Mind-Mem MCP server.
### `src/mind_mem/mcp/tools/`

- `agent.py` (~3264 tok, huge) — Agent-bridge + vault MCP tools.
- `arch_mind.py` (~3475 tok, huge) — arch-mind MCP tools — wraps the ``arch-mind`` binary as 7 MCP tools.
- `audit.py` (~4853 tok, huge) — Audit MCP tools — Merkle proofs, hash chain + evidence chain verification.
- `benchmark.py` (~2858 tok, huge) — Benchmark + category-summary MCP tools.
- `calibration.py` (~3271 tok, huge) — Calibration MCP tools — feedback (quality) + outcome attribution (utility).
- `chat.py` (~1130 tok, large) — Chat surface — grounded question answering over the workspace.
- `consolidation.py` (~8665 tok, huge) — Memory-consolidation MCP tools.
- `core.py` (~3203 tok, huge) — Context-core MCP tools — ``.mmcore`` bundle lifecycle.
- `encryption.py` (~2670 tok, huge) — At-rest encryption MCP tools — ``encrypt_file`` / ``decrypt_file``.
- `frames.py` (~2195 tok, huge) — # Copyright 2026 STARGA, Inc.
- `governance.py` (~17496 tok, huge) — Governance MCP tools — propose / apply / rollback / scan / contradictions / memory_evolution.
- `graph.py` (~10073 tok, huge) — Knowledge-graph + causal-graph MCP tools.
- `guardrails.py` (~1988 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_helpers.py` (~1919 tok, huge) — Shared tool-internal helpers — workspace paths + lazy-init singletons.
- `__init__.py` (~146 tok, small) — Per-domain ``@mcp.tool`` modules (v3.2.0 §1.2 PR-3+).
- `kernels.py` (~2153 tok, huge) — MIND kernel + compiled-truth MCP tools.
- `lineage.py` (~968 tok, large) — MCP wrapping for the v3.11.0 typed block-lineage graph (Pattern 3).
- `lint.py` (~1611 tok, huge) — # Copyright 2026 STARGA, Inc.
- `memory_ops.py` (~19224 tok, huge) — Memory operations MCP tools — index / lifecycle / health / export.
- `mic_map.py` (~2436 tok, huge) — MIC/MAP serialization MCP tools — wraps ``mind_mem.mic_map``.
- `model.py` (~4291 tok, huge) — Model audit / signing MCP tools — wraps ``mind_mem.model_audit``,
- `ontology.py` (~969 tok, large) — Ontology MCP tools — ``ontology_load`` + ``ontology_validate``.
- `pipeline.py` (~1128 tok, large) — MCP wrapping for pipeline-hash inspection + dirty-block re-extraction.
- `public.py` (~5863 tok, huge) — # mypy: disable-error-code="no-any-return"
- `quality.py` (~1102 tok, large) — MCP wrapping for the v3.11.0 deterministic quality gate.
- `signal.py` (~926 tok, large) — Interaction-signal MCP tools — ``observe_signal`` + ``signal_stats``.
- `trajectory.py` (~1576 tok, huge) — Trajectory-memory MCP tool — case-based recall over past task outcomes.
- `walkthrough_persona.py` (~1843 tok, huge) — MCP wrapping for v3.9 walkthrough + persona projection.
### `src/mind_mem/`

- `memory_index.py` (~2925 tok, huge) — Auto-generated hierarchical index — ``index.md`` + ``log.md`` (Group C).
- `memory_mesh.py` (~1903 tok, huge) — # Copyright 2026 STARGA, Inc.
- `memory_tiers.py` (~6653 tok, huge) — # Copyright 2026 STARGA, Inc.
- `merkle_tree.py` (~3673 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_mic_map_accel.pyx` (~1136 tok, large) — # cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
- `mic_map.py` (~8384 tok, huge) — MIC/MAP — STARGA-native serialization for MIND IR graphs.
- `migrate_copy.py` (~730 tok, large) — # Copyright 2026 STARGA, Inc.
- `mind_ffi.py` (~7785 tok, huge) — mind-mem FFI bridge — loads an optional native scoring library.
- `mind_filelock.py` (~10088 tok, huge) — mind-mem file locking — cross-platform advisory locks. Zero external deps.
- `mind_kernels.py` (~3107 tok, huge) — # Copyright 2026 STARGA, Inc.
- `mm_cli_receipts.py` (~408 tok, medium) — # Copyright 2026 STARGA, Inc.
- `model_audit.py` (~4920 tok, huge) — Model checkpoint audit — scan for remote-code hooks, unsafe pickle, tokenizer injection.
- `model_gate.py` (~7436 tok, huge) — Load-gate registry for ``mm audit-model`` checkpoints.
- `model_provenance.py` (~2127 tok, huge) — Provenance allowlist check for ``mm audit-model`` checkpoints.
- `model_signing.py` (~2998 tok, huge) — Ed25519 manifest signing for ``mm audit-model`` checkpoints.
- `module_spawn.py` (~771 tok, large) — The command and environment of a child interpreter that runs a module.
- `mrs.py` (~5273 tok, huge) — # Copyright 2026 STARGA, Inc.
- `multi_modal.py` (~3184 tok, huge) — # Copyright 2026 STARGA, Inc.
- `namespace_retrieval.py` (~5478 tok, huge) — Configuration and enforcement for namespace retrieval properties.
- `namespaces.py` (~5141 tok, huge) — mind-mem Multi-Agent Namespace & ACL Engine. Zero external deps.
- `novel_term_gate.py` (~1729 tok, huge) — # Copyright 2026 STARGA, Inc.
- `observability.py` (~3828 tok, huge) — mind-mem Observability Module. Zero external deps.
- `observation_axis.py` (~3925 tok, huge) — # Copyright 2026 STARGA, Inc.
- `observation_compress.py` (~1401 tok, large) — Observation Compression Layer for Mind-Mem.
- `ollama_host.py` (~1022 tok, large) — Single source of truth for the ollama base URL.
- `online_trainer.py` (~6082 tok, huge) — # Copyright 2026 STARGA, Inc.
- `ontology.py` (~3933 tok, huge) — # Copyright 2026 STARGA, Inc.
- `opencode_config.py` (~1873 tok, huge) — # Copyright 2026 STARGA, Inc.
- `outcome_actors.py` (~1321 tok, large) — Outcome signals that count distinct reporters for corroboration.
- `outcome_attribution.py` (~4497 tok, huge) — Outcome attribution — did the recalled memory actually *help*?
- `outcome_store.py` (~4761 tok, huge) — Outcome-attribution persistence over the calibration store.
- `path_redact.py` (~887 tok, large) — # Copyright 2026 STARGA, Inc.
- `payload_admission.py` (~3614 tok, huge) — # Copyright 2026 STARGA, Inc.
- `personas.py` (~1256 tok, large) — Persona-aware recall projection (v3.9.0 candidate).
- `pipeline_hash.py` (~3777 tok, huge) — Hash-of-code pipeline invalidation (v3.9.0 candidate).
- `prefetch.py` (~7501 tok, huge) — # Copyright 2026 STARGA, Inc.
- `prefix_cache.py` (~3043 tok, huge) — # Copyright 2026 STARGA, Inc.
- `preimage.py` (~1547 tok, huge) — # Copyright 2026 STARGA, Inc.
- `project_key.py` (~3203 tok, huge) — # Copyright 2026 STARGA, Inc.
- `project_profile.py` (~1681 tok, huge) — # Copyright 2026 STARGA, Inc.
- `proposal_sink.py` (~2620 tok, huge) — The one writer of a staged governance proposal's proposer stamp.
- `proposal_status.py` (~1309 tok, large) — # Copyright 2026 STARGA, Inc.
- `protection.py` (~2372 tok, huge) — Runtime protection layer for mind-mem (v3.3.0+).
- `provenance_class.py` (~2682 tok, huge) — Provenance class — the FIFTH deterministic component of the validity gate.
- `py.typed` (~0 tok, tiny)
- `q1616.py` (~562 tok, large) — # Copyright 2026 STARGA, Inc.
- `quality_gate.py` (~2691 tok, huge) — Deterministic block quality gate (v3.11.0, Pattern 2).
- `query_expansion.py` (~5349 tok, huge) — Multi-query expansion for improved recall.
- `query_planner.py` (~2869 tok, huge) — Query decomposition for multi-hop questions (v3.3.0 Tier 1 #1).
- `read_authz.py` (~3445 tok, huge) — # Copyright 2026 STARGA, Inc.
- `read_own_write.py` (~433 tok, medium) — # Copyright 2026 STARGA, Inc.
- `recall_abstention.py` (~4573 tok, huge) — # Copyright 2026 STARGA, Inc.
- `recall_attestation.py` (~13053 tok, huge) — Per-run recall attestation — runtime evidence of *how* an answer was produced.
- `recall_cache.py` (~6879 tok, huge) — v3.2.0 — distributed recall result cache (Redis + in-process LRU fallback).
- `_recall_constants.py` (~3628 tok, huge) — Recall engine constants — search fields, BM25 params, regex patterns, limits."""
- `_recall_context.py` (~2609 tok, huge) — Recall engine context packing — post-retrieval augmentation rules."""
- `_recall_detection.py` (~6949 tok, huge) — Recall engine detection — query type classification, text extraction, block utilities."""
- `recall_digests.py` (~2101 tok, huge) — Canonical digests the recall attestation commits to.
- `_recall_expansion.py` (~3248 tok, huge) — Recall engine query expansion — domain synonyms, month normalization, RM3."""
- `_recall_explain.py` (~2233 tok, huge) — Score decomposition record for explainable recall (v3.11.0, Pattern 1).
- `recall.py` (~7756 tok, huge) — mind-mem Recall Engine (BM25 + TF-IDF + Graph + Stemming). Zero external deps.
- `_recall_reranking.py` (~4280 tok, huge) — Recall engine reranking — deterministic feature-based re-scoring of BM25 hits."""
- `_recall_scoring.py` (~4992 tok, huge) — Recall engine scoring — BM25F helper, date scores, graph boosting, negation, date proximity, categories.
- `recall_smart_chunk.py` (~2826 tok, huge) — Config seam wiring :mod:`smart_chunker` into the BM25 chunk-boost path.
- `recall_supersede.py` (~2789 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_recall_temporal.py` (~2214 tok, huge) — Recall engine temporal filtering — resolve relative time references and filter blocks."""
- `_recall_tokenization.py` (~784 tok, large) — Recall engine tokenization — Porter stemmer and tokenizer."""
- `recall_vector.py` (~24411 tok, huge) — mind-mem Vector Recall Backend (Semantic Search with Embeddings).
- `_recall_workspace.py` (~1990 tok, huge) — # Copyright 2026 STARGA, Inc.
- `recompact_cli.py` (~4070 tok, huge) — Safe CLI orchestration for proposal-only memory recompaction.
- `recompaction.py` (~2489 tok, huge) — mind-mem Iterative Re-Compression ("sleep") Engine. Zero external deps.
- `record_diff.py` (~985 tok, large) — # Copyright 2026 STARGA, Inc.
- `record_gaps.py` (~994 tok, large) — # Copyright 2026 STARGA, Inc.
- `record_integrity.py` (~2018 tok, huge) — # Copyright 2026 STARGA, Inc.
- `record_restore.py` (~720 tok, large) — # Copyright 2026 STARGA, Inc.
- `record_undo.py` (~4071 tok, huge) — # Copyright 2026 STARGA, Inc.
- `relation_review.py` (~449 tok, medium) — Review aids for staged relation signals (``mm graph-backfill``).
- `replay_check.py` (~4323 tok, huge) — # Copyright 2026 STARGA, Inc.
- `request_context.py` (~2388 tok, huge) — One immutable policy context per request, consumed by the engine itself.
- `rerank_ensemble.py` (~4393 tok, huge) — Reranker ensemble via Borda count (v3.3.0 Tier 4 #9).
- `resume_brief.py` (~2720 tok, huge) — # Copyright 2026 STARGA, Inc.
- `retention_class.py` (~1840 tok, huge) — # Copyright 2026 STARGA, Inc.
- `retrieval_graph.py` (~8344 tok, huge) — Retrieval logger + co-retrieval graph for usage-based score propagation.
- `retrieval_receipts.py` (~6274 tok, huge) — # Copyright 2026 STARGA, Inc.
- `retrieval_trace.py` (~1252 tok, large) — Per-feature retrieval attribution (v3.3.0 architect audit item #7).
- `review_batch.py` (~3147 tok, huge) — # Copyright 2026 STARGA, Inc.
- `review_cli.py` (~2207 tok, huge) — # Copyright 2026 STARGA, Inc.
- `review_evidence.py` (~1722 tok, huge) — # Copyright 2026 STARGA, Inc.
- `review_metrics.py` (~1169 tok, large) — # Copyright 2026 STARGA, Inc.
- `review_preview.py` (~4537 tok, huge) — # Copyright 2026 STARGA, Inc.
- `review_queue.py` (~2612 tok, huge) — # Copyright 2026 STARGA, Inc.
- `review_render.py` (~1836 tok, huge) — # Copyright 2026 STARGA, Inc.
- `review_session.py` (~1739 tok, huge) — # Copyright 2026 STARGA, Inc.
- `rollback_finish.py` (~1450 tok, large) — # Copyright 2026 STARGA, Inc.
- `rollback_rows.py` (~3007 tok, huge) — # Copyright 2026 STARGA, Inc.
- `rollback_window.py` (~1062 tok, large) — # Copyright 2026 STARGA, Inc.
- `schema_version.py` (~2523 tok, huge) — Mind-Mem Schema Version Migration. Zero external deps.
- `scopes.py` (~283 tok, medium) — # Copyright 2026 STARGA, Inc.
- `scoring_instant.py` (~1643 tok, huge) — The recency seam — one UTC date, resolved once, threaded everywhere.
- `self_update.py` (~5244 tok, huge) — # Copyright 2026 STARGA, Inc.
- `semantic_capability.py` (~219 tok, medium) — Explicit capability boundary for semantic answer verification.
- `served_ledger.py` (~13315 tok, huge) — # Copyright 2026 STARGA, Inc.
- `session_boost.py` (~1511 tok, huge) — Session-boundary preservation for recall (v3.3.0 Tier 2 #5).
- `session_expansion.py` (~2104 tok, huge) — Session expansion: answer from whole conversation sessions instead of isolated turns.
- `session_summarizer.py` (~4075 tok, huge) — mind-mem Session Summarizer. Zero external deps.
- `skill_bundle.py` (~1083 tok, large) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/skill_opt/`

- `adapters.py` (~2790 tok, huge) — # Copyright 2026 STARGA, Inc.
- `analyzer.py` (~2231 tok, huge) — # Copyright 2026 STARGA, Inc.
- `config.py` (~1671 tok, huge) — # Copyright 2026 STARGA, Inc.
- `fleet_bridge.py` (~2254 tok, huge) — # Copyright 2026 STARGA, Inc.
- `history.py` (~2570 tok, huge) — # Copyright 2026 STARGA, Inc.
- `__init__.py` (~89 tok, small) — # Copyright 2026 STARGA, Inc.
- `mutator.py` (~907 tok, large) — # Copyright 2026 STARGA, Inc.
- `scorer.py` (~1404 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_runner.py` (~2429 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_types.py` (~1612 tok, huge) — # Copyright 2026 STARGA, Inc.
- `validator.py` (~3110 tok, huge) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/`

- `slot_proposal.py` (~511 tok, large) — Render a staged closed-slot proposal (``closed_slots.stage_slot_update``).
- `smart_chunker.py` (~7592 tok, huge) — mind-mem Smart Chunker — Semantic-boundary document chunking.
- `smoke_test.sh` (~694 tok, large) — mind-mem Smoke Test — end-to-end verification
- `snapshot_orphans.py` (~1598 tok, huge) — # Copyright 2026 STARGA, Inc.
- `spec_binding.py` (~4028 tok, huge) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/spec/`

- `export_asyncapi.py` (~3887 tok, huge) — # Copyright 2026 STARGA, Inc.
- `export_openapi.py` (~2227 tok, huge) — # Copyright 2026 STARGA, Inc.
