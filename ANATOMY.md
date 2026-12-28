# ANATOMY.md — Project File Index

> **For coding agents.** Read this before opening files. Use descriptions and token
> estimates to decide whether you need the full file or the summary is enough.
> Re-generate with: `anatomy .`

**Project:** `w508-cut`
**Files:** 2837 | **Est. tokens:** ~6,867,784
**Generated:** 2026-12-28 13:59 UTC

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
| `./` | 45 | ~59,130 |
| `.agents/skills/mind-mem-development/` | 1 | ~456 |
| `.arch-mind/` | 7 | ~16,033 |
| `audits/` | 5 | ~23,699 |
| `benchmarks/` | 73 | ~198,145 |
| `benchmarks/public_release/` | 9 | ~24,766 |
| `benchmarks/repro/` | 1 | ~689 |
| `benchmarks/repro/niah/` | 4 | ~2,557 |
| `benchmarks/repro/niah-smoke/` | 5 | ~4,684 |
| `bin/` | 1 | ~587 |
| `changelog/` | 141 | ~99,165 |
| `changelog/unreleased/` | 1 | ~45 |
| `changelog/v5.0.0/` | 2 | ~11,620 |
| `changelog/v5.0.2/` | 3 | ~12,851 |
| `changelog/v5.0.4/` | 4 | ~25,784 |
| `changelog/v5.0.7/` | 2 | ~12,198 |
| `deploy/` | 2 | ~802 |
| `deploy/docker/` | 1 | ~857 |
| `deploy/edge/` | 2 | ~1,149 |
| `deploy/grafana/` | 1 | ~1,145 |
| `docs/` | 99 | ~237,463 |
| `docs/adr/` | 2 | ~521 |
| `docs/advisories/` | 1 | ~834 |
| `docs/audit/` | 1 | ~4,979 |
| `docs/benchmarks/` | 27 | ~55,447 |
| `docs/benchmarks/ablation/` | 2 | ~12,181 |
| `docs/benchmarks/head-20260907/` | 8 | ~7,240 |
| `docs/benchmarks/memory-ab-420s-runs/` | 26 | ~84,421 |
| `docs/cli/` | 6 | ~8,470 |
| `docs/configuration/` | 9 | ~26,807 |
| `docs/decisions/` | 1 | ~2,040 |
| `docs/design/` | 11 | ~18,674 |
| `docs/evidence/5.0.2-f1/` | 12 | ~188,585 |
| `docs/plans/` | 1 | ~6,120 |
| `docs/security-baselines/` | 1 | ~18,974 |
| `docs/specs/` | 3 | ~10,826 |
| `examples/` | 3 | ~1,203 |
| `.gemini/` | 1 | ~28 |
| `.githooks/` | 1 | ~98 |
| `.github/` | 9 | ~4,533 |
| `.github/actions/test-model/` | 1 | ~252 |
| `.github/ISSUE_TEMPLATE/` | 2 | ~179 |
| `.github/pr-review/` | 2 | ~1,352 |
| `.github/scripts/` | 1 | ~1,332 |
| `.github/workflows/` | 14 | ~26,245 |
| `hooks/` | 3 | ~1,516 |
| `hooks/openclaw/mind-mem/` | 2 | ~1,189 |
| `intelligence/` | 1 | ~113 |
| `intelligence/state/snapshots/` | 1 | ~114 |
| `lib/` | 1 | ~2,451 |
| `mind/` | 27 | ~9,657 |
| `.roo/` | 1 | ~22 |
| `scripts/` | 41 | ~113,228 |
| `sdk/go/` | 14 | ~12,331 |
| `sdk/go/testdata/contract/` | 6 | ~675 |
| `sdk/js/` | 6 | ~5,137 |
| `sdk/js/src/` | 5 | ~3,237 |
| `sdk/js/test/` | 3 | ~4,422 |
| `sdk/release/` | 3 | ~4,717 |
| `sdk/spec/` | 3 | ~7,100 |
| `sdk/spec/fixtures/` | 7 | ~926 |
| `security/` | 5 | ~24,696 |
| `skills/apply-proposal/` | 1 | ~345 |
| `skills/integrity-scan/` | 1 | ~376 |
| `skills/memory-recall/` | 1 | ~549 |
| `skills/mind-mem/` | 1 | ~1,765 |
| `skills/mind-mem/references/` | 6 | ~10,458 |
| `skills/mind-mem/references/cli/` | 67 | ~18,091 |
| `src/` | 1 | ~280 |
| `src/mind_mem/` | 431 | ~1,447,794 |
| `src/mind_mem/api/` | 7 | ~32,933 |
| `src/mind_mem/bench/` | 17 | ~49,632 |
| `src/mind_mem/compliance/` | 10 | ~22,231 |
| `src/mind_mem/importers/` | 11 | ~37,730 |
| `src/mind_mem/mcp/` | 3 | ~9,114 |
| `src/mind_mem/mcp/infra/` | 15 | ~29,880 |
| `src/mind_mem/mcp/tools/` | 28 | ~113,271 |
| `src/mind_mem/skill_opt/` | 12 | ~21,731 |
| `src/mind_mem/slh_dsa/` | 3 | ~4,110 |
| `src/mind_mem/spec/` | 4 | ~6,877 |
| `src/mind_mem/storage/` | 4 | ~17,977 |
| `src/mind_mem/templates/` | 19 | ~1,081 |
| `src/mind_mem/tool_output/` | 3 | ~6,337 |
| `src/mind_mem/v4/` | 24 | ~97,883 |
| `src/mind_mem/viewer_static/` | 3 | ~865 |
| `tests/` | 1374 | ~3,367,848 |
| `tests/fixtures/` | 10 | ~26,068 |
| `tests/fixtures/importers/` | 5 | ~1,218 |
| `tests/fixtures/importers/agent_memory/` | 4 | ~383 |
| `tests/fixtures/importers/agent_memory/memory/` | 1 | ~73 |
| `tests/fixtures/importers/vault/daily/` | 1 | ~31 |
| `tests/fixtures/importers/vault/notes/` | 2 | ~100 |
| `tests/fixtures/importers/vault/notes/incidents/` | 1 | ~75 |
| `tests/fixtures/importers/vault/.obsidian/` | 1 | ~7 |
| `tests/fixtures/importers/vault/templates/` | 1 | ~18 |
| `tests/fixtures/public_names_5_0_3/` | 3 | ~2,140 |
| `tests/fixtures/write_raw_registry/` | 5 | ~14,660 |
| `tests/integration/` | 2 | ~1,982 |
| `tests/red_team/` | 3 | ~806 |
| `tests/red_team/transcripts/` | 1 | ~0 |
| `tests/write_class/` | 8 | ~11,314 |
| `train/` | 38 | ~90,336 |
| `web/` | 6 | ~1,785 |
| `web/app/` | 2 | ~1,294 |
| `web/app/console/` | 1 | ~1,169 |
| `web/app/session/` | 1 | ~279 |
| `web/app/v1/[...path]/` | 1 | ~1,902 |
| `web/components/` | 5 | ~2,815 |
| `web/lib/` | 2 | ~1,781 |
| `web/scripts/` | 1 | ~257 |
| `web/tests/` | 1 | ~1,263 |
| `web/vendor/minimatch-v3-compat/` | 2 | ~173 |

## Files

### `./`

- `AGENTS.md` (~30 tok, tiny) — mind-mem: agent instructions (auto-written)
- `AUDIT_FINDINGS.md` (~991 tok, large) — Comprehensive Architectural Audit: MIND-Mem (Commit 30d8b71)
- `CHANGELOG.md` (~2969 tok, huge) — Changelog
- `conftest.py` (~1684 tok, huge) — Shared pytest fixtures for mind-mem test suite."""
- `conftest_trace.py` (~466 tok, medium) — Opt-in pytest plugin: find which test/product code leaks live sqlite3 handles.
- `CONTRIBUTING.md` (~753 tok, large) — Contributing to MIND-Mem
- `.cursorrules` (~23 tok, tiny) — # mind-mem
- `demo-setup.sh` (~323 tok, medium) — Pre-seed a demo workspace for VHS recording
- `demo.tape` (~93 tok, small) — # mind-mem demo — terminal recording for README
- `Dockerfile` (~580 tok, large) — FROM python:3.12-slim
- `.dockerignore` (~37 tok, tiny) — .git
- `.editorconfig` (~107 tok, small) — # EditorConfig — https://editorconfig.org
- `EVIDENCE.md` (~2303 tok, huge) — Evidence Matrix
- `generate_mind7b_training.py` (~5567 tok, huge) — Generate training data for Mind7B — a purpose-trained 7B model for mind-mem.
- `.gitattributes` (~252 tok, medium) — # Auto-detect text files and normalize line endings
- `.gitignore` (~455 tok, medium) — *.pyc
- `.gitleaksignore` (~309 tok, medium) — # Places of the history that hold a made-up value, a function name or public ben
- `.gitleaks.toml` (~155 tok, small) — title = "mind-mem secret scan"
- `install-bootstrap.sh` (~1762 tok, huge) — mind-mem one-command bootstrap installer
- `install.sh` (~4624 tok, huge) — mind-mem installer — installs the package + wires MCP config for AI clients
- `INVENTORY.md` (~373 tok, medium) — Public benchmark inventory
- `LICENSE` (~2695 tok, huge)
- `Makefile` (~1097 tok, large) — .PHONY: test lint bench install dev clean smoke help regen-bash-literals
- `mcp_server.py` (~683 tok, large) — Source-checkout entrypoint for the packaged Mind-Mem MCP server.
- `mindci.toml` (~198 tok, small) — [pipeline]
- `mind-mem.example.json` (~203 tok, medium) — Keys: recall, prompts, categories, extraction, limits
- `.pre-commit-config.yaml` (~366 tok, medium) — repos:
- `PROJECT.md` (~4445 tok, huge) — MIND-Mem — Persistent AI Memory System
- `pyproject.toml` (~4202 tok, huge) — [project]
- `.python-version` (~2 tok, tiny) — 3.12
- `requirements-build.in` (~66 tok, small) — # Direct roots for requirements-build.txt, the hash-pinned build tools of the re
- `requirements-build.txt` (~316 tok, medium) — # Build tools of the release and SBOM jobs, installed with `pip install --requir
- `requirements-optional.in` (~137 tok, small) — # Direct roots for the reproducible optional embedding/reranking lock.
- `requirements-red-team.in` (~72 tok, small) — # Direct roots for requirements-red-team.txt, the hash-pinned tools of the red-t
- `requirements-sast.in` (~37 tok, tiny) — # Direct root for requirements-sast.txt, the hash-pinned scanner of the security
- `requirements-sast.txt` (~2350 tok, huge) — # This file was autogenerated by uv via the following command:
- `.run-ledger.jsonl` (~148 tok, small) — {"ended_at": "2026-05-11T03:10:20+00:00", "eval_summary": "127/131 (109 main + 1
- `SECURITY_AUDIT_2026-04.md` (~2404 tok, huge) — Security Audit — MIND-Mem v3.1.9 (April 2026)
- `SECURITY.md` (~4646 tok, huge) — Security Policy
- `setup.py` (~397 tok, medium) — Conditional setup hook for the optional Cython accelerator.
- `SPEC.md` (~6515 tok, huge) — Mind Mem Formal Specification v1.5.1
- `train_mind7b_runpod.py` (~1483 tok, large)
- `.trivyignore` (~137 tok, small) — # Trivy ignore file — intentionally empty.
- `uninstall.sh` (~2657 tok, huge) — mind-mem uninstaller — removes what the installer wrote to client configs.
- `.windsurfrules` (~18 tok, tiny) — # mind-mem
### `.agents/skills/mind-mem-development/`

- `SKILL.md` (~456 tok, medium) — MIND-Mem Development
### `.arch-mind/`

- `baseline_2026-08-29.json` (~159 tok, small) — Keys: _aggregated_for_phase_a, _comment, _languages, _repo_root, edges
- `fixture.json` (~3647 tok, huge) — Keys: _aggregated_for_phase_a, _comment, _languages, _redundancy, _repo_root
- `last_summary.json` (~3647 tok, huge) — Keys: _aggregated_for_phase_a, _comment, _languages, _redundancy, _repo_root
- `rescan.py` (~2916 tok, huge) — # Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
- `rules.mind` (~1931 tok, huge) — mind-mem architectural-governance rules
- `scan.json` (~3647 tok, huge) — Keys: _aggregated_for_phase_a, _comment, _languages, _redundancy, _repo_root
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
- `README_benchmark_mode.md` (~1110 tok, large) — Full-capability benchmark mode (v3.3.0)
- `recompaction_bench.py` (~6797 tok, huge) — # Relocated out of the wheel in 5.0.0: this is a benchmark entry-point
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
- `runpod_kickoff.sh` (~1764 tok, huge) — mind-mem-4b v2 — Runpod one-shot kickoff.
- `STATUS.md` (~3205 tok, huge) — Benchmark Status
- `strat_probe.py` (~936 tok, large) — Stratified LongMemEval probe.
- `tier_weight_search.py` (~1615 tok, huge) — Grid-search per-tier weights against LoCoMo judge scores (v3.3.0 T4 #10).
- `train_config_a100.yaml` (~347 tok, medium) — base_model: star-ga/mind-mem-4b
- `train_config.yaml` (~208 tok, medium) — base_model: star-ga/mind-mem-4b
- `train_mind_mem_4b.py` (~3286 tok, huge) — mind-mem-4b v2 training script — Runpod H200 full-fine-tune.
### `bin/`

- `mm-run` (~587 tok, large) — #!/usr/bin/env bash
### `changelog/`

- `pre-fork.md` (~1014 tok, large) — Pre-fork History (inherited from mem-os)
### `changelog/unreleased/`

- `README.md` (~45 tok, tiny) — Unreleased changes
### `changelog/`

- `v1.0.2.md` (~721 tok, large) — 1.0.2 (2026-02-18)
- `v1.0.3.md` (~262 tok, medium) — 1.0.3 (2026-02-19)
- `v1.0.4.md` (~128 tok, small) — 1.0.4 (2026-02-19)
- `v1.0.5.md` (~1242 tok, large) — 1.0.5 (2026-02-19)
- `v1.0.6.md` (~430 tok, medium) — 1.0.6 (2026-02-21)
- `v1.0.7.md` (~307 tok, medium) — 1.0.7 (2026-02-21)
- `v1.1.0.md` (~180 tok, small) — 1.1.0 (2026-02-22)
- `v1.1.1.md` (~242 tok, medium) — 1.1.1 (2026-02-22)
- `v1.1.2.md` (~208 tok, medium) — 1.1.2 (2026-02-22)
- `v1.2.0.md` (~341 tok, medium) — 1.2.0 (2026-02-22)
- `v1.3.0.md` (~373 tok, medium) — 1.3.0 (2026-02-22)
- `v1.4.0.md` (~438 tok, medium) — 1.4.0 (2026-02-22)
- `v1.4.1.md` (~173 tok, small) — 1.4.1 (2026-02-22)
- `v1.5.0.md` (~363 tok, medium) — 1.5.0 (2026-02-22)
- `v1.5.1.md` (~245 tok, medium) — 1.5.1 (2026-02-22)
- `v1.6.0.md` (~440 tok, medium) — 1.6.0 (2026-02-22)
- `v1.7.0.md` (~574 tok, large) — 1.7.0 (2026-02-23)
- `v1.7.1.md` (~245 tok, medium) — 1.7.1 (2026-02-25)
- `v1.7.2.md` (~260 tok, medium) — 1.7.2 (2026-02-27)
- `v1.7.3.md` (~372 tok, medium) — 1.7.3 (2026-02-27)
- `v1.8.0.md` (~406 tok, medium) — 1.8.0 (2026-02-27)
- `v1.8.1.md` (~291 tok, medium) — 1.8.1 (2026-02-27)
- `v1.8.2.md` (~196 tok, small) — 1.8.2 (2026-03-04)
- `v1.9.0.md` (~436 tok, medium) — 1.9.0 (2026-03-05)
- `v1.9.1.md` (~325 tok, medium) — 1.9.1 (2026-03-06)
- `v2.0.0a1.md` (~232 tok, medium) — 2.0.0a1 (2026-04-05)
- `v2.0.0a2.md` (~997 tok, large) — 2.0.0a2 (2026-04-13)
- `v2.0.0a3.md` (~575 tok, large) — 2.0.0a3 (2026-04-13)
- `v2.0.0b1.md` (~844 tok, large) — 2.0.0b1 (2026-04-13)
- `v2.0.0.md` (~399 tok, medium) — 2.0.0 (2026-04-13)
- `v2.0.0rc1.md` (~966 tok, large) — 2.0.0rc1 (2026-04-13)
- `v2.10.0.md` (~828 tok, large) — 2.10.0 (2026-04-13)
- `v2.1.0.md` (~642 tok, large) — 2.1.0 (2026-04-13)
- `v2.2.0.md` (~649 tok, large) — 2.2.0 (2026-04-13)
- `v2.3.0.md` (~667 tok, large) — 2.3.0 (2026-04-13)
- `v2.4.0.md` (~422 tok, medium) — 2.4.0 (2026-04-13)
- `v2.5.0.md` (~534 tok, large) — 2.5.0 (2026-04-13)
- `v2.6.0.md` (~565 tok, large) — 2.6.0 (2026-04-13)
- `v2.7.0.md` (~537 tok, large) — 2.7.0 (2026-04-13)
- `v2.8.0.md` (~737 tok, large) — 2.8.0 (2026-04-13)
- `v2.8.1.md` (~259 tok, medium) — 2.8.1 (2026-04-13)
- `v2.8.2.md` (~102 tok, small) — 2.8.2 (2026-04-13)
- `v2.9.0.md` (~1613 tok, huge) — 2.9.0 (2026-04-13)
- `v3.0.0.md` (~791 tok, large) — 3.0.0 (2026-04-13)
- `v3.10.0.md` (~561 tok, large) — v3.10.0 — `mind-mem-4b` perfect (6/6 eval) + corpus/eval audit pipeline
- `v3.10.1.md` (~221 tok, medium) — v3.10.1 — Vibe (Mistral CLI) MCP auto-wire
- `v3.10.2.md` (~443 tok, medium) — v3.10.2 — Canonical Memory Protocol injected on `mm install-all`
- `v3.10.3.md` (~377 tok, medium) — v3.10.3 — `mm install-model` + GGUF on HuggingFace
- `v3.10.4.md` (~362 tok, medium) — v3.10.4 — `mm install-model` security hardening (GHAS alerts #165-171)
- `v3.10.5.md` (~178 tok, small) — v3.10.5 — fix `# noqa` → `# nosec` for Bandit/GHAS
- `v3.10.6.md` (~529 tok, large) — v3.10.6 — `mm install-model` hardening (security audit findings)
- `v3.10.7.md` (~358 tok, medium) — v3.10.7 — `mm doctor` for backend-drift diagnosis + repair
- `v3.10.8.md` (~173 tok, small) — v3.10.8 — `mm doctor` SQL injection hardening (GHAS B608 #177-178)
- `v3.1.0.md` (~609 tok, large) — 3.1.0 (2026-04-14)
- `v3.11.0.md` (~329 tok, medium) — v3.11.0 — Quality Gates, Typed Lineage, Recall Explainability
- `v3.11.1.md` (~237 tok, medium) — v3.11.1 — B101 hardening + ACL whitelist backfill
- `v3.1.1.md` (~689 tok, large) — 3.1.1 (2026-04-15)
- `v3.12.0.md` (~625 tok, large) — v3.12.0 — Strict quality gate, lineage staleness wiring, red-team CI
- `v3.12.1.md` (~444 tok, medium) — v3.12.1 — mind-mem-4b v3.12.0-fullft (95/95 patched eval)
- `v3.1.2.md` (~394 tok, medium) — 3.1.2 (2026-04-18)
- `v3.1.3.md` (~301 tok, medium) — 3.1.3 (2026-04-18)
- `v3.1.4.md` (~401 tok, medium) — 3.1.4 (2026-04-18)
- `v3.1.5.md` (~231 tok, medium) — 3.1.5 (2026-04-18)
- `v3.1.6.md` (~340 tok, medium) — 3.1.6 (2026-04-18)
- `v3.1.7.md` (~427 tok, medium) — 3.1.7 (2026-04-18)
- `v3.1.8.md` (~708 tok, large) — 3.1.8 (2026-04-18)
- `v3.1.9.md` (~311 tok, medium) — 3.1.9 (2026-04-18)
- `v3.2.0.md` (~1771 tok, huge) — 3.2.0 (2026-04-20)
- `v3.2.1.md` (~1161 tok, large) — 3.2.1 (2026-04-20)
- `v3.3.0.md` (~1884 tok, huge) — 3.3.0 (2026-04-21)
- `v3.4.0.md` (~1015 tok, large) — 3.4.0 (2026-04-22)
- `v3.4.1.md` (~389 tok, medium) — 3.4.1 (2026-04-22)
- `v3.4.2.md` (~301 tok, medium) — 3.4.2 (2026-04-22)
- `v3.6.0.md` (~922 tok, large) — 3.6.0 (2026-04-22)
- `v3.6.1.md` (~477 tok, medium) — 3.6.1 (2026-04-22)
- `v3.6.2.md` (~299 tok, medium) — 3.6.2 (2026-04-22)
- `v3.6.3.md` (~173 tok, small) — 3.6.3 (2026-04-22)
- `v3.6.4.md` (~174 tok, small) — 3.6.4 (2026-04-22)
- `v3.6.5.md` (~257 tok, medium) — 3.6.5 (2026-04-22)
- `v3.6.9.md` (~503 tok, large) — 3.6.9 (2026-04-22)
- `v3.7.0.md` (~1529 tok, huge) — 3.7.0 (2026-05-01)
- `v3.8.0.md` (~1126 tok, large) — 3.8.0 (2026-05-02)
- `v3.8.10.md` (~1239 tok, large) — 3.8.10 (2026-05-02)
- `v3.8.11.md` (~806 tok, large) — 3.8.11 (2026-05-02)
- `v3.8.12.md` (~587 tok, large) — 3.8.12 (2026-05-03)
- `v3.8.13.md` (~673 tok, large) — 3.8.13 (2026-05-03)
- `v3.8.14.md` (~707 tok, large) — 3.8.14 (2026-05-03)
- `v3.8.1.md` (~898 tok, large) — 3.8.1 (2026-05-02)
- `v3.8.2.md` (~704 tok, large) — 3.8.2 (2026-05-02)
- `v3.8.3.md` (~666 tok, large) — 3.8.3 (2026-05-02)
- `v3.8.4.md` (~776 tok, large) — 3.8.4 (2026-05-02)
- `v3.8.5.md` (~703 tok, large) — 3.8.5 (2026-05-02)
- `v3.8.6.md` (~698 tok, large) — 3.8.6 (2026-05-02)
- `v3.8.7.md` (~709 tok, large) — 3.8.7 (2026-05-02)
- `v3.8.8.md` (~870 tok, large) — 3.8.8 (2026-05-02)
- `v3.8.9.md` (~859 tok, large) — 3.8.9 (2026-05-02)
- `v3.9.0.md` (~2932 tok, huge) — v3.9.0 — MCP wrapping for v3.9 walkthrough/persona + hash-of-code loop closure
- `v3.9.1.md` (~357 tok, medium) — v3.9.1 — Doc alignment + retrain tooling for the v3.9 surface
- `v4.0.0.md` (~1294 tok, large) — v4.0.0 — Cognitive kernel, knowledge graph, resilience suite, observability
- `v4.0.10.md` (~508 tok, large) — v4.0.10 — Correctness & robustness fixes
- `v4.0.11.md` (~492 tok, medium) — v4.0.11 — security: resolve code-scanning alerts #181–#189
- `v4.0.12.md` (~401 tok, medium) — v4.0.12 — build_index perf fix (#530) + Windows CI green
- `v4.0.13.md` (~1199 tok, large) — v4.0.13 — code-scanning alerts #191/#192 + windowed extract_facts + DX polish
- `v4.0.14.md` (~969 tok, large) — v4.0.14 — ROADMAP honesty pass + audit headers + federation peer allowlist
- `v4.0.15.md` (~1515 tok, huge) — v4.0.15 — the model project backend + token rotation + time-bounded recall + companion-tools + N-08/T-007
- `v4.0.16.md` (~1280 tok, large) — v4.0.16 — Postgres correctness + governance concurrency + recall-ranking fixes
- `v4.0.17.md` (~548 tok, large) — v4.0.17 — Security hardening (crypto labeling, file perms, signing/parser/gRPC)
- `v4.0.18.md` (~263 tok, medium) — v4.0.18 — Postgres backend parity (out-of-the-box on any backend)
- `v4.0.1.md` (~481 tok, medium) — v4.0.1 — Federation wire transport
- `v4.0.2.md` (~1462 tok, large) — v4.0.2 — Security + correctness audit (46 findings)
- `v4.0.3.md` (~395 tok, medium) — v4.0.3 — PG-backed recall pipeline fix
- `v4.0.4.md` (~125 tok, small) — v4.0.4 — PyPI README logo fix (docs-only)
- `v4.0.5.md` (~339 tok, medium) — v4.0.5 — Docs/badges aligned + release workflow idempotent
- `v4.0.6.md` (~372 tok, medium) — v4.0.6 — PyPI badge alignment + CI green (no code changes)
- `v4.0.7.md` (~336 tok, medium) — v4.0.7 — Fix test_failure_increments_failure_counter (test-only)
- `v4.0.8.md` (~955 tok, large) — v4.0.8 — Close 4 open issues (#526–#529) + CI stress markers
- `v4.0.9.md` (~827 tok, large) — v4.0.9 — Predicate.register() runtime API + CI matrix fully green
- `v4.10.0.md` (~4604 tok, huge) — [4.10.0] - 2026-08-27
- `v4.1.0.md` (~258 tok, medium) — v4.1.0 — recall workspace resolution + agent-to-agent comm
- `v4.1.1.md` (~80 tok, small) — v4.1.1 — docs/badges/PyPI alignment
- `v4.1.2.md` (~75 tok, small) — v4.1.2 — log best-effort index-rebuild failure (no silent swallow)
- `v4.2.0.md` (~449 tok, medium) — v4.2.0 — tool-output offload store (keep giant command logs out of agent context)
- `v4.2.1.md` (~322 tok, medium) — v4.2.1 — fix a Postgres connection-pool thread leak in the MCP server
- `v4.2.2.md` (~202 tok, medium) — v4.2.2 — release hygiene: version-string consistency + mypy typecheck
- `v4.2.3.md` (~904 tok, large) — v4.2.3 — Postgres hybrid recall actually engages the pgvector leg (+ honest labels)
- `v4.2.4.md` (~657 tok, large) — v4.2.4 — Roadmap batch: codepoint sanitization, provenance-rich blocks, controlled vocabularies, auto-index
- `v4.3.0.md` (~1187 tok, large) — v4.3.0 — Knowledge-graph wiring: corpus→KG extraction (HITL), opt-in KG-fusion recall, capability-scoped edge writes
- `v4.3.1.md` (~603 tok, large) — v4.3.1 — Honor `OLLAMA_HOST` / configurable ollama endpoint so central-ollama fleet deployments work
- `v4.4.0.md` (~1014 tok, large) — v4.4.0 — Recall attestation + LoCoMo benchmark + typed knowledge-graph edges
- `v4.5.0.md` (~1212 tok, large) — v4.5.0 — hybrid-recall noise fix + OKF v0.2 interop + OpenClaw hook repair
- `v4.6.0.md` (~521 tok, large) — v4.6.0 — recall validity gate (flag-gated four-criteria demotion)
- `v4.7.0.md` (~449 tok, medium) — v4.7.0 — per-hit feedback-quality credit (Group I)
- `v4.8.0.md` (~436 tok, medium) — v4.8.0 — recall-sufficiency score (Group I)
- `v4.9.0.md` (~374 tok, medium) — v4.9.0 — self-update (`mm self-update` + opt-in auto-update)
- `v4.9.1.md` (~346 tok, medium) — v4.9.1 — feedback→success bench (completes Group I recall-quality)
### `changelog/v5.0.0/`

- `part-1.md` (~5712 tok, huge) — [5.0.0] - 2026-09-01
- `part-2.md` (~5908 tok, huge) — Changed
### `changelog/`

- `v5.0.1.md` (~3688 tok, huge) — [5.0.1] - 2026-09-01
### `changelog/v5.0.2/`

- `part-1.md` (~5903 tok, huge) — [5.0.2] - 2026-09-13
- `part-2.md` (~5907 tok, huge) — Known limitations — named here, scheduled for 5.1
- `part-3.md` (~1041 tok, large) — Fixed — the scope that mints ACTIVE had seven openers and no bound
### `changelog/`

- `v5.0.3.md` (~2489 tok, huge) — [5.0.3] - 2026-09-14
### `changelog/v5.0.4/`

- `part-1.md` (~6999 tok, huge) — [5.0.4] - 2026-12-23
- `part-2.md` (~7149 tok, huge) — Changed
- `part-3.md` (~7938 tok, huge)
- `part-4.md` (~3698 tok, huge) — Benchmarks
### `changelog/`

- `v5.0.5.md` (~2250 tok, huge) — [5.0.5] - 2026-12-24
- `v5.0.6.md` (~2105 tok, huge) — [5.0.6] - 2026-12-25
### `changelog/v5.0.7/`

- `part-1.md` (~5035 tok, huge) — [5.0.7] - 2026-12-27
- `part-2.md` (~7163 tok, huge) — Fixed
### `changelog/`

- `v5.0.8.md` (~3195 tok, huge) — [5.0.8] - 2026-12-28
### `deploy/`

- `docker-compose.yml` (~720 tok, large) — name: mind-mem
### `deploy/docker/`

- `Dockerfile` (~857 tok, large) — # Stage 1: build — install all deps and produce a pruned site-packages
### `deploy/edge/`

- `pyoxidizer.bzl` (~605 tok, large) — # mind-mem-edge — PyOxidizer build spec (v4.0 prep).
- `README.md` (~544 tok, large) — mind-mem-edge — single-binary distribution (v4.0 prep)
### `deploy/grafana/`

- `mind-mem-dashboard.json` (~1145 tok, large) — Keys: __inputs, __requires, annotations, description, editable
### `deploy/`

- `Makefile` (~82 tok, small) — .PHONY: up down logs shell status build pull
### `docs/`

- `acl-behaviour-changes.md` (~5059 tok, huge) — ACL behaviour changes for namespace-bound callers
### `docs/adr/`

- `001-zero-dependencies.md` (~316 tok, medium) — ADR-001: Zero External Dependencies in Core
- `002-bm25f-scoring.md` (~205 tok, medium) — ADR-002: BM25F as Primary Scoring Algorithm
### `docs/advisories/`

- `2026-09-05-recall-reentrant-fanout-dos.md` (~834 tok, large) — Advisory (DRAFT — not published): unbounded thread fan-out in auto-enabled recall
### `docs/`

- `agent-comm.md` (~1275 tok, large) — Agent-to-agent messaging (`mm send` / `mm inbox`)
- `AGENTIC-MEMORY-SOTA.md` (~1675 tok, huge) — mind-mem → SOTA Agentic Memory (v4.5.0+ design brief)
- `agent-memory-protocol.md` (~700 tok, large) — Agent Memory Protocol — canonical system-prompt snippet
- `api-reference.md` (~8226 tok, huge) — API Reference
- `append-only-audit-logs.md` (~1686 tok, huge) — Append-Only Audit Logs — Operator Runbook
- `architecture.md` (~3573 tok, huge) — Architecture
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

- `block-format.md` (~491 tok, medium) — Block Format
- `block-type-taxonomy-roadmap.md` (~908 tok, large) — Block-Type Taxonomy Enhancement — Roadmap Note
- `changelog-format.md` (~416 tok, medium) — Changelog Format Guide
- `ci-workflows.md` (~990 tok, large) — CI Workflows
- `claude-desktop-setup.md` (~807 tok, large) — Claude Desktop Setup Guide
### `docs/cli/`

- `bootstrap.md` (~555 tok, large) — `mind-mem-bootstrap` — one-shot corpus backfill (5.0.1)
- `core.md` (~3077 tok, huge) — Core commands
- `debug.md` (~1116 tok, large) — Debug visualization commands (v3.2.0)
### `docs/`

- `client-integrations.md` (~15235 tok, huge) — Client Integrations
### `docs/cli/`

- `receipts.md` (~254 tok, medium) — Local retrieval receipts
### `docs/`

- `cli-reference.md` (~3794 tok, huge) — CLI Reference
### `docs/cli/`

- `signing.md` (~799 tok, large) — Model checkpoint signing
- `subcommands.md` (~2669 tok, huge) — Evidence-chain subcommands (5.0.2)
### `docs/`

- `companion-tools.md` (~1224 tok, large) — Companion Tools
- `comparison.md` (~596 tok, large) — Comparison with Alternatives
- `competitive-analysis-persistent-memory-2026.md` (~5464 tok, huge) — Comprehensive Competitive Analysis: Persistent Memory Systems for AI Coding Agents (2025–2026)
- `computed-abstention.md` (~2322 tok, huge) — Computed abstention
### `docs/configuration/`

- `abstention-reliability-webhook.md` (~2993 tok, huge) — Computed abstention (`recall.abstention`)
- `auth-and-block-store.md` (~1805 tok, huge) — Auth Settings (v3.2.0)
- `cache-and-data-policy.md` (~4067 tok, huge) — Distributed Recall Cache (v3.2.0+)
- `examples.md` (~436 tok, medium) — Example Configurations
- `extraction-and-ingest.md` (~2995 tok, huge) — Extraction (LLM Backend)
- `general-and-recall.md` (~4259 tok, huge) — General Settings
- `ingest-ledger-observability.md` (~2708 tok, huge) — Multimodal Inbox Drops (`v4.multi_modal`)
### `docs/`

- `configuration.md` (~3289 tok, huge) — Configuration Reference
### `docs/configuration/`

- `other-flags.md` (~1319 tok, large) — Other v4 flags
- `storage-backend.md` (~6225 tok, huge) — Block Store (Storage Backend)
### `docs/`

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
- `docker-deployment.md` (~758 tok, large) — Docker Deployment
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
- `federation-setup.md` (~2528 tok, huge) — mind-mem federation & multi-machine setup
- `getting-started.md` (~493 tok, medium) — Getting Started
- `glossary.md` (~263 tok, medium) — Glossary
- `governance.md` (~4216 tok, huge) — MIND-Mem — governance implementation and boundaries
- `GOVERNED_WRITES.md` (~6866 tok, huge) — Governed writes
- `guardrails.md` (~1920 tok, huge) — GUARDRAIL blocks
- `hf-mind-mem-4b-v2-README.md` (~2435 tok, huge) — mind-mem-4b v2 (2026-04-21)
- `HYPEREDGE_DESIGN_2026-06-17.md` (~1344 tok, large) — Hyperedge + temporal-anchor design
- `install-guide.md` (~2975 tok, huge) — Installation guide — every step + every option
- `integrations.md` (~2529 tok, huge) — Integrations
- `local-viewer.md` (~665 tok, large) — Local memory viewer
- `locomo-v3.4-conv0-results.md` (~475 tok, medium) — LoCoMo v3.4.0 conv-0 results (2026-04-22)
- `maintenance-namespaces.md` (~1623 tok, huge) — `maintenance/` namespaces
- `mcp-integration.md` (~1808 tok, huge) — MCP Integration Guide
- `mcp-tool-examples.md` (~1230 tok, large) — MCP Tool Examples
- `MHS_DEVICE_MEMORY.md` (~522 tok, large) — MHS / Device Memory Boundary
- `mic-map.md` (~1686 tok, huge) — MIC/MAP — MIND IR Graph Serialization
- `migration-guide.md` (~421 tok, medium) — Migration Guide
- `migration.md` (~2798 tok, huge) — Migration Guide: mem-os to MIND-Mem
- `MIND_CONFIG_VS_MIND_LANG.md` (~722 tok, large) — Pipeline configuration and MIND language sources
- `mind-kernels.md` (~398 tok, medium) — MIND Kernels
- `mind-mem-4b-setup.md` (~3289 tok, huge) — Setting up the mind-mem-4b model
- `mind-mem-4b-training-runbook.md` (~3743 tok, huge) — mind-mem-4b training runbook (post-v3.10.2 lessons)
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
- `red-team-audit.md` (~1219 tok, large) — Behavioral Audit — Operator Runbook
- `RESEARCH_ECOSYSTEM_OFFLINE_RECEIPTS_20261029.md` (~277 tok, medium) — Governed memory consumption of offline research receipts
- `rest-api.md` (~2371 tok, huge) — MIND-Mem REST API
- `review-architecture-v3.2.0.md` (~1919 tok, huge) — Architecture Review — MIND-Mem v3.2.0 (Release Candidate)
- `review-database-v3.2.0.md` (~3171 tok, huge) — Database Review — PostgresBlockStore v3.2.0
- `review-docs-v3.2.0.md` (~1957 tok, huge) — Documentation Review — MIND-Mem v3.2.0
- `review.md` (~1692 tok, huge) — `mm review` — batch approval for the HITL queue
- `review-tests-v3.2.0.md` (~1300 tok, large) — Test Review — MIND-Mem v3.2.0
- `ROADMAP-KERNEL-LIBRARY-2026-12-01.md` (~1824 tok, huge) — Native kernel library: float policy, measurement, identity and lifecycle (2026-12-01)
- `roadmap.md` (~14497 tok, huge) — Roadmap
- `ROADMAP-RETRIEVAL-ACCOUNTABILITY.md` (~2838 tok, huge) — Group R — Retrieval Accountability (memory as rent, not storage)
- `roadmap-v4.md` (~11264 tok, huge) — mind-mem v4.0 — Design Rationale
- `scoring.md` (~517 tok, large) — Scoring System
- `SECURITY_AUDIT_SELF_2026_04.md` (~2270 tok, huge) — MIND-Mem v3.2.0 — Self-Audit Plan (Post-Release Deliverable)
- `security-audit-sow.md` (~3351 tok, huge) — MIND-Mem — External Security Audit Statement of Work (SoW)
### `docs/security-baselines/`

- `bandit-v3.2.0-baseline.json` (~18974 tok, huge) — Keys: errors, generated_at, metrics, results
### `docs/`

- `security-model.md` (~1204 tok, large) — Security Model
- `setup.md` (~3513 tok, huge) — Setup
- `SOTA_GAP_RULING_2026-09-03.md` (~8072 tok, huge) — mind-mem SOTA gap ruling, 2026-09-03
### `docs/specs/`

- `retrieval-receipt-canonical-vectors.json` (~1558 tok, huge) — Keys: profile, canonicalization, receipt_golden, rules
- `retrieval-receipt-contract.md` (~8698 tok, huge) — Retrieval receipt contract
- `retrieval-receipt-local-v1.json` (~570 tok, large) — Keys: $schema, $id, title, type, additionalProperties
### `docs/`

- `status.md` (~2218 tok, huge) — MIND-Mem — implementation status (alignment companion)
- `storage-backends.md` (~2283 tok, huge) — Storage Backends
- `storage-migration.md` (~2391 tok, huge) — Storage Backend Migration Guide
- `supply-chain-security.md` (~1375 tok, large) — Supply-Chain Security
- `task-frames.md` (~2945 tok, huge) — Task Frames & the Dead-End Registry
- `testing-guide.md` (~389 tok, medium) — Testing Guide
- `tool-output-architecture.md` (~2067 tok, huge) — Tool-output offload — architecture
- `trajectory-memory.md` (~1346 tok, large) — Trajectory memory
- `troubleshooting.md` (~811 tok, large) — Troubleshooting
- `usage.md` (~3383 tok, huge) — Usage
- `v3.11.0-implementation-plan.md` (~1609 tok, huge) — v3.11.0 Implementation Plan — synthesis from cross-model review
- `v3.11.0-mind-mem-4b-retrain-plan.md` (~1529 tok, huge) — mind-mem-4b v3.11.0 Retrain Plan
- `v3.1.9-self-audit.md` (~1391 tok, large) — Self-audit after v3.1.9
- `v3.2.0-atomicity-scope-plan.md` (~1678 tok, huge) — v3.2.0 — Atomicity scope plan (§2.2)
- `v3.2.0-blockstore-routing-plan.md` (~2113 tok, huge) — v3.2.0 — Apply engine → BlockStore routing plan
- `v3.2.0-mcp-decomposition-plan.md` (~2575 tok, huge) — v3.2.0 — MCP server decomposition plan
- `v3.2.0-release-notes.md` (~1886 tok, huge) — MIND-Mem v3.2.0 — Production Deployment Release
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
### `.github/actions/test-model/`

- `action.yml` (~252 tok, medium) — name: Pinned test embedding model
### `.github/`

- `CODEOWNERS` (~25 tok, tiny) — # Default owners
- `copilot-instructions.md` (~71 tok, small) — mind-mem: GitHub Copilot workspace instructions
- `dependabot.yml` (~342 tok, medium) — version: 2
- `FUNDING.yml` (~4 tok, tiny) — github: star-ga
### `.github/ISSUE_TEMPLATE/`

- `bug_report.md` (~78 tok, small) — Description
- `feature_request.md` (~101 tok, small) — Description
### `.github/`

- `labels.yml` (~216 tok, medium)
- `mlc_config.json` (~55 tok, small) — Keys: ignorePatterns, timeout, retryOn429, aliveStatusCodes
- `pilot-issues.md` (~3595 tok, huge) — Pilot Week Issues (Feb 19-25)
### `.github/pr-review/`

- `package.json` (~30 tok, tiny) — Keys: name, private, dependencies
- `package-lock.json` (~1322 tok, large) — Keys: name, lockfileVersion, requires, packages
### `.github/`

- `pull_request_template.md` (~101 tok, small) — Summary
### `.github/scripts/`

- `pr_review.py` (~1332 tok, large) — PR review + public-leak check for this repository (comment only; never pushes or merges)."""
### `.github/`

- `SECURITY_CONTACTS.md` (~124 tok, small) — Security Contacts
### `.github/workflows/`

- `audit-pinned.yml` (~498 tok, medium) — name: Audit Pinned Models
- `benchmark.yml` (~769 tok, large) — name: Benchmark
- `ci.yml` (~10352 tok, huge) — name: CI
- `codeql.yml` (~265 tok, medium) — name: CodeQL
- `dependency-review.yml` (~156 tok, small) — name: Dependency Review
- `docs.yml` (~273 tok, medium) — name: Docs
- `label-sync.yml` (~111 tok, small) — name: Label Sync
- `pr-review.yml` (~1318 tok, large) — name: pr-review
- `public-text-gates.yml` (~335 tok, medium) — name: Public-text gates
- `red-team.yml` (~480 tok, medium) — name: Red Team Audit
- `release.yml` (~7286 tok, huge) — name: Release
- `security.yml` (~3665 tok, huge) — name: Supply-Chain Security
- `stale.yml` (~242 tok, medium) — name: Stale Issues
- `web.yml` (~495 tok, medium) — name: Web Console
### `hooks/`

- `hooks.json` (~79 tok, small) — Keys: hooks
### `hooks/openclaw/mind-mem/`

- `handler.js` (~835 tok, large) — The workspace of the hook config, else of the process. A relative one would be the folder the gateway runs in: none.
- `HOOK.md` (~354 tok, medium) — Mind Mem
### `hooks/`

- `session-end.sh` (~702 tok, large) — mind-mem Stop hook — runs auto-capture if enabled
- `session-start.sh` (~735 tok, large) — mind-mem SessionStart hook — prints health summary for context injection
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
- `README.md` (~870 tok, large) — MIND kernels and pipeline configuration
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

- `alignment_authorities.py` (~9236 tok, huge) — Where each counted doc claim gets its TRUE value from.
- `anatomy-hook.sh` (~237 tok, medium) — anatomy-hook.sh — Git pre-commit hook to refresh ANATOMY.md
- `anatomy.sh` (~2278 tok, huge) — anatomy — Generate ANATOMY.md for any repo
- `arch_gate.sh` (~400 tok, medium) — arch_gate.sh - architectural-governance gate (arch-mind). Re-scans the tree
- `bandit_gate.py` (~3203 tok, huge) — # Copyright 2026 STARGA, Inc.
- `build_integrity_manifest.py` (~681 tok, large) — Bake ``_integrity_manifest.json`` into the package before wheel build.
- `build_release_sbom.py` (~5125 tok, huge) — Generate and validate the release SBOM for the built wheel.
- `built_members.py` (~2884 tok, huge) — # Copyright 2026 STARGA, Inc.
- `changelog_index.py` (~1205 tok, large) — # Copyright 2026 STARGA, Inc.
- `changelog_layout.py` (~2069 tok, huge) — # Copyright 2026 STARGA, Inc.
- `changelog_split.py` (~1980 tok, huge) — # Copyright 2026 STARGA, Inc.
- `check_author_identity.sh` (~2096 tok, huge) — check_author_identity.sh — enforce the allowed author and committer identity pairs.
- `check_built_integrity.py` (~4382 tok, huge) — Fail-closed verification of the integrity manifest in release archives.
- `check_ci_green.py` (~5240 tok, huge) — Release gate: CI must have concluded success for the EXACT commit being released.
- `check_claims.sh` (~385 tok, medium) — Cross-repo docs-claim regression gate (mind-mem side).
- `check_code_scanning_alerts.py` (~5185 tok, huge) — Release gate: zero open code-scanning alerts, AND proof the scanner actually ran.
- `check_docs_alignment.py` (~17994 tok, huge) — Recompute every counted doc claim from its authority and fail on drift.
- `check_index_absence.py` (~2246 tok, huge) — Release gate: the version being released must not exist on the index in ANY state.
- `check_reachable_modules.py` (~4876 tok, huge) — # Copyright 2026 STARGA, Inc.
- `check_roadmap_ticks.py` (~4548 tok, huge) — # Copyright 2026 STARGA, Inc.
- `check_tool_surface.py` (~4152 tok, huge) — Reachability, applied to the MCP tool surface.
- `count_mcp_tools.py` (~6360 tok, huge) — Count registered MCP tools and assert the count matches PROJECT.md.
- `doc_join.py` (~1277 tok, large) — # Copyright 2026 STARGA, Inc.
- `doc_md.py` (~1653 tok, huge) — # Copyright 2026 STARGA, Inc.
- `docs-alignment-hook.sh` (~455 tok, medium) — docs-alignment-hook.sh — Git pre-commit step to refresh derived doc counts.
- `fetch_test_model.py` (~653 tok, large) — Put the pinned embedding model in the local model cache for the test run.
- `gen_skill_cli_reference.py` (~3889 tok, huge) — # Copyright 2026 STARGA, Inc.
- `native_code.py` (~651 tok, large) — # Copyright 2026 STARGA, Inc.
- `pending_uploads.py` (~1287 tok, large) — Leave in the folder of an upload only the files that the index does not have yet.
- `pre-commit-hook.sh` (~556 tok, large) — Author guard (chained first: a wrong-identity commit must never be created).
- `pre-push-hook.sh` (~472 tok, medium) — pre-push-hook.sh — the last LOCAL gate before an identity becomes public.
- `public_text_allow.py` (~1591 tok, huge) — # Copyright 2026 STARGA, Inc.
- `public_text_gates.py` (~3098 tok, huge) — # Copyright 2026 STARGA, Inc.
- `public_text_rules.py` (~2124 tok, huge) — # Copyright 2026 STARGA, Inc.
- `reachability_baseline.txt` (~366 tok, medium) — api.grpc_server  # waiting: a named client integration that requires gRPC (strea
- `regen_bash_literals.py` (~499 tok, medium) — Regenerate src/mind_mem/_task_status_literals.sh from enums.py.
- `require_named_controls.py` (~1275 tok, large) — # Copyright 2026 STARGA, Inc.
- `roadmap_public_text.py` (~1458 tok, large) — # Copyright 2026 STARGA, Inc.
- `secret_scan.sh` (~414 tok, medium) — Secret scan of the history with the rules of .gitleaks.toml.
- `split_doc_pages.py` (~2154 tok, huge) — # Copyright 2026 STARGA, Inc.
- `split_docs.py` (~2594 tok, huge) — # Copyright 2026 STARGA, Inc.
### `sdk/go/`

- `body_read_test.go` (~719 tok, large) — stallingServer answers with status and part (none for status 0), and then sends nothing more.
- `client.go` (~1498 tok, large) — Option is a functional option for NewClient.
- `client_test.go` (~3805 tok, huge) — Helpers
- `doc.go` (~334 tok, medium) — Package mindmem is the official Go SDK for the mind-mem REST API.
- `errors.go` (~640 tok, large) — APIError is returned for any non-2xx response from the mind-mem server.
- `.gitignore` (~5 tok, tiny) — *.test
- `go.mod` (~198 tok, small) — // The /v5 suffix is required, not cosmetic. This is a subdirectory module in
- `methods.go` (~632 tok, large) — recallRequest is the JSON body POST /v1/recall accepts. Field names and the
- `README.md` (~771 tok, large) — MIND-Mem Go SDK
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

- `transport.go` (~752 tok, large) — localEndings are name endings that are kept for one machine or one private network.
- `transport_test.go` (~659 tok, large)
- `types.go` (~762 tok, large) — Copyright 2026 STARGA, Inc.
### `sdk/js/`

- `.gitignore` (~7 tok, tiny) — node_modules/
- `package.json` (~292 tok, medium) — Keys: name, private, version, description, license
- `package-lock.json` (~3482 tok, huge) — Keys: name, version, lockfileVersion, requires, packages
- `README.md` (~1034 tok, large) — @star-ga/mind-mem-client
### `sdk/js/src/`

- `client.ts` (~1600 tok, huge) — Normalise: strip trailing slash so path joining is consistent.
- `errors.ts` (~438 tok, medium) — Restore prototype chain (required when extending built-ins in TS)
- `index.ts` (~140 tok, small)
- `routes.ts` (~607 tok, large)
- `types.ts` (~452 tok, medium) — Copyright 2026 STARGA, Inc.
### `sdk/js/test/`

- `body-read.test.ts` (~768 tok, large)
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

- `openapi.json` (~5297 tok, huge) — Keys: components, info, openapi, paths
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
### `skills/mind-mem/references/cli/`

- `abstention-eval.md` (~249 tok, medium) — `mm abstention-eval` reference
- `accountability.md` (~151 tok, small) — `mm accountability` reference
- `anchor.md` (~385 tok, medium) — `mm anchor` reference
- `apply-undo.md` (~143 tok, small) — `mm apply-undo` reference
- `audit-model.md` (~298 tok, medium) — `mm audit-model` reference
- `audit-pinned.md` (~252 tok, medium) — `mm audit-pinned` reference
- `bind.md` (~252 tok, medium) — `mm bind` reference
- `chain.md` (~1061 tok, large) — `mm chain` reference
- `compliance.md` (~764 tok, large) — `mm compliance` reference
- `config.md` (~354 tok, medium) — `mm config` reference
- `context.md` (~196 tok, small) — `mm context` reference
- `daemon.md` (~165 tok, small) — `mm daemon` reference
- `dashboard.md` (~185 tok, small) — `mm dashboard` reference
- `dead-ends.md` (~208 tok, medium) — `mm dead-ends` reference
- `detect.md` (~113 tok, small) — `mm detect` reference
- `doctor.md` (~291 tok, medium) — `mm doctor` reference
- `explain.md` (~233 tok, medium) — `mm explain` reference
- `export.md` (~268 tok, medium) — `mm export` reference
- `gate.md` (~372 tok, medium) — `mm gate` reference
- `graph-answer.md` (~433 tok, medium) — `mm graph-answer` reference
- `graph-backfill.md` (~386 tok, medium) — `mm graph-backfill` reference
- `http-serve.md` (~326 tok, medium) — `mm http-serve` reference
- `import.md` (~771 tok, large) — `mm import` reference
- `inbox.md` (~183 tok, small) — `mm inbox` reference
- `inbox-watch.md` (~189 tok, small) — `mm inbox-watch` reference
- `index.md` (~159 tok, small) — `mm index` reference
- `ingest-serve.md` (~300 tok, medium) — `mm ingest-serve` reference
- `inject.md` (~211 tok, medium) — `mm inject` reference
- `inspect.md` (~180 tok, small) — `mm inspect` reference
- `install-all.md` (~270 tok, medium) — `mm install-all` reference
- `install.md` (~209 tok, medium) — `mm install` reference
- `install-model.md` (~251 tok, medium) — `mm install-model` reference
- `kinds.md` (~266 tok, medium) — `mm kinds` reference
- `lineage.md` (~281 tok, medium) — `mm lineage` reference
- `lint.md` (~153 tok, small) — `mm lint` reference
### `skills/mind-mem/references/`

- `cli.md` (~4339 tok, huge) — `mm` command reference
### `skills/mind-mem/references/cli/`

- `mic.md` (~322 tok, medium) — `mm mic` reference
- `migrate.md` (~161 tok, small) — `mm migrate` reference
- `migrate-store.md` (~324 tok, medium) — `mm migrate-store` reference
- `pipeline-status.md` (~172 tok, small) — `mm pipeline-status` reference
- `recall.md` (~406 tok, medium) — `mm recall` reference
- `receipt.md` (~376 tok, medium) — `mm receipt` reference
- `recompact.md` (~459 tok, medium) — `mm recompact` reference
- `record-integrity.md` (~172 tok, small) — `mm record-integrity` reference
- `replay-check.md` (~197 tok, small) — `mm replay-check` reference
- `resume.md` (~163 tok, small) — `mm resume` reference
- `resume-on-start.md` (~178 tok, small) — `mm resume-on-start` reference
- `review.md` (~284 tok, medium) — `mm review` reference
- `seal.md` (~193 tok, small) — `mm seal` reference
- `self-update.md` (~172 tok, small) — `mm self-update` reference
- `send.md` (~202 tok, medium) — `mm send` reference
- `serve.md` (~314 tok, medium) — `mm serve` reference
- `sign-model.md` (~296 tok, medium) — `mm sign-model` reference
- `skill.md` (~580 tok, large) — `mm skill` reference
- `status.md` (~141 tok, small) — `mm status` reference
- `token.md` (~210 tok, medium) — `mm token` reference
- `tool-recall.md` (~147 tok, small) — `mm tool-recall` reference
- `tool-run.md` (~169 tok, small) — `mm tool-run` reference
- `trace.md` (~188 tok, small) — `mm trace` reference
- `trust.md` (~198 tok, small) — `mm trust` reference
- `uninstall-all.md` (~186 tok, small) — `mm uninstall-all` reference
- `usage.md` (~177 tok, small) — `mm usage` reference
- `vault.md` (~308 tok, medium) — `mm vault` reference
- `verify-model.md` (~261 tok, medium) — `mm verify-model` reference
- `view.md` (~191 tok, small) — `mm view` reference
- `wal-replay.md` (~141 tok, small) — `mm wal-replay` reference
- `wal-resolve.md` (~166 tok, small) — `mm wal-resolve` reference
- `wal-status.md` (~129 tok, small) — `mm wal-status` reference
### `skills/mind-mem/references/`

- `configuration.md` (~1391 tok, large) — Configuration
- `faq.md` (~884 tok, large) — FAQ
- `install.md` (~1525 tok, huge) — Installing mind-mem
- `mcp-vs-cli.md` (~765 tok, large) — MCP server or CLI?
- `troubleshooting.md` (~1554 tok, huge) — Troubleshooting
### `skills/mind-mem/`

- `SKILL.md` (~1765 tok, huge) — mind-mem — CLI user manual
### `src/`

- `mcp_server.py` (~280 tok, medium) — Wheel-level compatibility module for `mind_mem.mcp_server`.
### `src/mind_mem/`

- `abstention_classifier.py` (~3316 tok, huge) — Deterministic adversarial abstention classifier for Mind-Mem.
- `abstention_eval.py` (~2634 tok, huge) — # Copyright 2026 STARGA, Inc.
- `abstention_store.py` (~4001 tok, huge) — # Copyright 2026 STARGA, Inc.
- `accountability_dashboard.py` (~6742 tok, huge) — # Copyright 2026 STARGA, Inc.
- `accountability_views.py` (~10401 tok, huge) — # Copyright 2026 STARGA, Inc.
- `acl_file.py` (~2490 tok, huge) — # Copyright 2026 STARGA, Inc.
- `admissibility.py` (~6995 tok, huge) — What recall is allowed to serve — the servability allow-list.
- `admission.py` (~13294 tok, huge) — # Copyright 2026 STARGA, Inc.
- `agent_bridge.py` (~6119 tok, huge) — # Copyright 2026 STARGA, Inc.
- `agent_messaging.py` (~2980 tok, huge) — # Copyright 2026 STARGA, Inc.
- `alerting.py` (~2743 tok, huge) — # Copyright 2026 STARGA, Inc.
- `alert_urls.py` (~1873 tok, huge) — # Copyright 2026 STARGA, Inc.
- `anchoring.py` (~4321 tok, huge) — # Copyright 2026 STARGA, Inc.
- `answer_facts.py` (~3732 tok, huge) — Deterministic facts computed from the evidence before the answerer sees it.
- `answer_quality.py` (~3055 tok, huge) — Answer-quality layer: verification + self-consistency + per-category spec.
### `src/mind_mem/api/`

- `api_keys.py` (~3429 tok, huge) — Per-agent API key store for the mind-mem REST API.
- `auth.py` (~4707 tok, huge) — OIDC/SSO authentication for the mind-mem REST API.
- `grpc_server.py` (~4946 tok, huge) — gRPC wire protocol for mind-mem (v4.0 prep).
- `__init__.py` (~101 tok, small) — ``app`` is the default application of :mod:`.rest`, built at its first use."""
- `issue_key.py` (~483 tok, medium) — # Copyright 2026 STARGA, Inc.
- `principals.py` (~350 tok, medium) — # Copyright 2026 STARGA, Inc.
- `rest.py` (~18917 tok, huge) — REST API layer for mind-mem (v3.2.0, v3.2.1 hardening).
### `src/mind_mem/`

- `append_only.py` (~3667 tok, huge) — # Copyright 2026 STARGA, Inc.
- `apply_created.py` (~641 tok, large) — # Copyright 2026 STARGA, Inc.
- `apply_create.py` (~1295 tok, large) — # Copyright 2026 STARGA, Inc.
- `apply_gates.py` (~1412 tok, large) — # Copyright 2026 STARGA, Inc.
- `apply_restore.py` (~443 tok, medium) — # Copyright 2026 STARGA, Inc.
- `apply_restore_record.py` (~404 tok, medium) — # Copyright 2026 STARGA, Inc.
- `apply_rollback.py` (~948 tok, large) — # Copyright 2026 STARGA, Inc.
- `apply_settle.py` (~2405 tok, huge) — # Copyright 2026 STARGA, Inc.
- `apply_state.py` (~817 tok, large) — # Copyright 2026 STARGA, Inc.
- `apply_text_ops.py` (~1228 tok, large) — # Copyright 2026 STARGA, Inc.
- `apply_undo.py` (~4797 tok, huge) — # Copyright 2026 STARGA, Inc.
- `apply_writes.py` (~1632 tok, huge) — # Copyright 2026 STARGA, Inc.
- `approval_identity.py` (~4787 tok, huge) — Separation of duties: the approver is not the proposer.
- `archive_limits.py` (~869 tok, large) — # Copyright 2026 STARGA, Inc.
- `archive_members.py` (~2615 tok, huge) — # Copyright 2026 STARGA, Inc.
- `asgi_connections.py` (~1388 tok, large) — # Copyright 2026 STARGA, Inc.
- `asgi_tls.py` (~1095 tok, large) — # Copyright 2026 STARGA, Inc.
- `aside.py` (~773 tok, large) — # Copyright 2026 STARGA, Inc.
- `audit_chain.py` (~6829 tok, huge) — mind-mem field-level audit sidecar — tamper-evident append-only ledger.
- `audit_context.py` (~4198 tok, huge) — Request-scoped audit attribution for mind-mem's network transports.
- `audit_pinned.py` (~3903 tok, huge) — Pinned-model audit pipeline — release-CI gate for ``mind-mem.json``.
- `auto_resolver.py` (~3203 tok, huge) — mind-mem Automatic Contradiction Resolution Suggestions.
- `axis_recall.py` (~5249 tok, huge) — # Copyright 2026 STARGA, Inc.
- `backup_digests.py` (~1242 tok, large) — # Copyright 2026 STARGA, Inc.
- `backup_keys.py` (~3094 tok, huge) — # Copyright 2026 STARGA, Inc.
- `backup_members.py` (~964 tok, large) — # Copyright 2026 STARGA, Inc.
- `backup_private.py` (~610 tok, large) — # Copyright 2026 STARGA, Inc.
- `backup_restore.py` (~6442 tok, huge) — mind-mem Backup & Restore CLI. Zero external deps.
- `baseline_snapshot.py` (~4234 tok, huge) — Baseline snapshot for intent drift detection.
### `src/mind_mem/bench/`

- `ab_agent.py` (~2138 tok, huge) — Agent adapters: the one component the harness does not own.
- `ab_arms.py` (~3998 tok, huge) — The two arms, and the invariants that make "memory is the only variable" true.
- `ab_cli.py` (~3452 tok, huge) — ``mind-mem-bench-ab`` -- run the with-memory versus without-memory comparison.
- `ab_grade.py` (~1294 tok, large) — Machine-checked grading. A task passes iff its named tests pass.
- `ab_harness.py` (~3755 tok, huge) — Drive both arms over a task set and produce one number with its uncertainty.
- `ab_report.py` (~3019 tok, huge) — Pool several A/B run artifacts into one delta, with its uncertainty.
- `ab_seed.py` (~2521 tok, huge) — Seed the memory arm from material that existed BEFORE the task's commit.
- `ab_stats.py` (~1524 tok, huge) — The delta, with its uncertainty attached.
- `ab_task.py` (~1210 tok, large) — The unit of the with-memory versus without-memory comparison.
- `eval_adapter.py` (~1250 tok, large) — Pluggable retrieval-eval adapter contract + pipeline self-assertion.
- `eval_adapters.py` (~8254 tok, huge) — Concrete retrieval-eval adapters.
- `eval_scorer.py` (~1122 tok, large) — Dual-protocol retrieval scoring for the eval harness.
- `__init__.py` (~696 tok, large) — mind-mem benchmark harnesses — scalar metrics over the live corpus.
- `longmemeval_suite.py` (~4270 tok, huge) — LongMemEval-S consolidation harness — one loop, any adapter, self-asserting.
- `repo_task_cli.py` (~3651 tok, huge) — Generate ``benchmarks/tasks/real_repo_tasks.json`` -- the A/B task set.
- `repo_task_mining.py` (~3153 tok, huge) — Mine this repository's own git history for machine-checkable agent tasks.
- `repo_task_validation.py` (~4325 tok, huge) — Execute a mined commit to prove it is a real red->green task.
### `src/mind_mem/`

- `block_cas.py` (~3726 tok, huge) — # Copyright 2026 STARGA, Inc.
- `block_create.py` (~4633 tok, huge) — # Copyright 2026 STARGA, Inc.
- `block_lineage.py` (~6290 tok, huge) — Typed block-lineage edges + bounded BFS reader (v3.11.0+, Pattern 3).
- `block_line_probe.py` (~1150 tok, large) — Does the block parser read a line of a field value as structure? Asked of the parser itself.
- `block_lookup.py` (~959 tok, large) — # Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
- `block_maturity.py` (~3340 tok, huge) — Block maturity metric — consolidation gate (Group H, v4.0.x).
- `block_metadata.py` (~5697 tok, huge) — mind-mem A-MEM — auto-evolving block metadata.
- `block_parser.py` (~9375 tok, huge) — Mind Mem Block Parser v1.0 — Self-hosted, zero external dependencies.
- `block_provenance.py` (~2729 tok, huge) — Provenance-rich blocks — optional actor/session/tool/source metadata.
- `block_store_encrypted.py` (~6180 tok, huge) — # Copyright 2026 STARGA, Inc.
- `block_store_postgres.py` (~24802 tok, huge) — PostgresBlockStore — PostgreSQL-backed BlockStore for mind-mem v3.2.0.
- `block_store_postgres_replica.py` (~3666 tok, huge) — v3.2.0 — read-replica routing for PostgresBlockStore.
- `block_store.py` (~18239 tok, huge) — BlockStore abstraction — decouples block access from storage format.
- `bootstrap_corpus.py` (~3919 tok, huge) — mind-mem Bootstrap Corpus — one-time backfill from existing knowledge sources.
- `bootstrap_limit.py` (~723 tok, large) — # Copyright 2026 STARGA, Inc.
- `bootstrap_report.py` (~403 tok, medium) — # Copyright 2026 STARGA, Inc.
- `boundary_witness.py` (~3874 tok, huge) — # Copyright 2026 STARGA, Inc.
- `calibration.py` (~8316 tok, huge) — Calibration feedback loop — track retrieval quality and adjust block ranking.
- `capture_block.py` (~1562 tok, huge) — # Copyright 2026 STARGA, Inc.
- `capture.py` (~6696 tok, huge) — mind-mem Auto-Capture Engine with Structured Extraction. Zero external deps.
- `category_distiller.py` (~6574 tok, huge) — mind-mem Category Distiller — auto-generates thematic summary files from memory blocks.
- `category_pages.py` (~1140 tok, large) — # Copyright 2026 STARGA, Inc.
- `causal_confidence.py` (~1199 tok, large) — Confidence along causal-dependency chains, for ``traverse_graph``.
- `causal_graph.py` (~4701 tok, huge) — mind-mem Temporal Causal Graph — directed dependency tracking with staleness.
- `causal_lm_loader.py` (~552 tok, large) — Load causal language models with the narrow Qwen3.5 config workaround.
- `causal_walk.py` (~2032 tok, huge) — # Copyright 2026 STARGA, Inc.
- `chain_of_note.py` (~1498 tok, large) — Chain-of-note evidence packing (v3.4.0).
- `change_stream.py` (~3164 tok, huge) — # Copyright 2026 STARGA, Inc.
- `chat_citations.py` (~2480 tok, huge) — Citation extraction + validation for the conversational chat layer.
- `chat_cli.py` (~1192 tok, large) — ``mind-mem-chat`` — ask a workspace a question, get cited answers.
- `chat_generators.py` (~2062 tok, huge) — Pluggable answer generators for the conversational chat layer.
- `chat_memory.py` (~11634 tok, huge) — Conversational chat layer — grounded answers with ``[[block_id]]`` citations.
- `check_version.py` (~1189 tok, large) — Version consistency checker for mind-mem.
- `client_config_io.py` (~1953 tok, huge) — # Copyright 2026 STARGA, Inc.
- `client_hooks.py` (~3889 tok, huge) — # Copyright 2026 STARGA, Inc.
- `client_mcp.py` (~3372 tok, huge) — # Copyright 2026 STARGA, Inc.
- `client_paths.py` (~291 tok, medium) — # Copyright 2026 STARGA, Inc.
- `client_registry_data.py` (~6091 tok, huge) — # Copyright 2026 STARGA, Inc.
- `client_registry.py` (~347 tok, medium) — # Copyright 2026 STARGA, Inc.
- `client_registry_schema.py` (~2423 tok, huge) — # Copyright 2026 STARGA, Inc.
- `client_restore.py` (~1584 tok, huge) — # Copyright 2026 STARGA, Inc.
- `client_writers.py` (~6988 tok, huge) — # Copyright 2026 STARGA, Inc.
- `client_yaml_read.py` (~1500 tok, huge) — # Copyright 2026 STARGA, Inc.
- `closed_slots.py` (~6517 tok, huge) — Closed, versioned fact slots on the governed Markdown store.
- `codepoint_sanitize.py` (~2338 tok, huge) — Invisible-Unicode codepoint sanitization for block ingestion (security).
- `coding_schemas.py` (~2127 tok, huge) — mind-mem Coding-Native Memory Schemas.
- `cognitive_forget.py` (~3179 tok, huge) — # Copyright 2026 STARGA, Inc.
- `compaction.py` (~6876 tok, huge) — mind-mem Compaction & GC Engine. Zero external deps.
- `compaction_select.py` (~340 tok, medium) — # Copyright 2026 STARGA, Inc.
- `compiled_truth.py` (~8964 tok, huge) — mind-mem Compiled Truth — synthesized entity pages with append-only evidence.
### `src/mind_mem/compliance/`

- `audit.py` (~1156 tok, large) — # Copyright 2026 STARGA, Inc.
- `detectors.py` (~4660 tok, huge) — # Copyright 2026 STARGA, Inc.
- `door_screen.py` (~2002 tok, huge) — # Copyright 2026 STARGA, Inc.
- `export.py` (~3347 tok, huge) — # Copyright 2026 STARGA, Inc.
- `__init__.py` (~1055 tok, large) — # Copyright 2026 STARGA, Inc.
- `prewrite.py` (~1547 tok, huge) — # Copyright 2026 STARGA, Inc.
- `provenance_policy.py` (~1907 tok, huge) — # Copyright 2026 STARGA, Inc.
- `reason_screen.py` (~1943 tok, huge) — # Copyright 2026 STARGA, Inc.
- `redaction.py` (~2656 tok, huge) — # Copyright 2026 STARGA, Inc.
- `text_screen.py` (~1958 tok, huge) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/`

- `compressors.py` (~2361 tok, huge) — Real `Compressor` implementations for mind_mem.recompaction. Zero new deps.
- `config_types.py` (~1782 tok, huge) — # Copyright 2026 STARGA, Inc.
- `conflict_resolver.py` (~5959 tok, huge) — mind-mem Automated Conflict Resolution Pipeline. Zero external deps. Goes beyond contradiction detection to graduated re
- `connection_manager.py` (~3195 tok, huge) — SQLite connection manager with read/write separation and WAL mode.
- `_conn_lease.py` (~599 tok, large) — In-flight protection for cached ConnectionManagers.
- `consensus_vote.py` (~2067 tok, huge) — Quorum-based consensus voting on contradictions (v3.3.0).
- `consolidation_maturity_gate.py` (~2590 tok, huge) — # Copyright 2026 STARGA, Inc.
- `content_lifecycle.py` (~3292 tok, huge) — # Copyright 2026 STARGA, Inc.
- `context_core.py` (~4677 tok, huge) — # Copyright 2026 STARGA, Inc.
- `contradiction_detector.py` (~8229 tok, huge) — mind-mem Contradiction Detector — Surface conflicts at the governance gate.
- `contradiction_summary.py` (~585 tok, large) — Summaries of a statement-level contradiction scan, for the ``scan`` tool.
- `contradiction_verdict.py` (~1177 tok, large) — # Copyright 2026 STARGA, Inc.
- `core_export.py` (~8595 tok, huge) — # Copyright 2026 STARGA, Inc.
- `corpus_registry.py` (~5931 tok, huge) — Central corpus path registry for mind-mem.
- `corroboration.py` (~2189 tok, huge) — # Copyright 2026 STARGA, Inc.
- `credentials.py` (~1390 tok, large) — # Copyright 2026 STARGA, Inc.
- `cron_runner.py` (~3850 tok, huge) — mind-mem Cron Runner — single entry point for all periodic jobs. Zero external deps.
- `cross_encoder_reranker.py` (~1659 tok, huge) — mind-mem Optional Cross-Encoder Reranker.
- `cross_ledger.py` (~7883 tok, huge) — # Copyright 2026 STARGA, Inc.
- `daemon.py` (~3711 tok, huge) — Background daemon — `mm daemon` (v3.9.0 candidate).
- `database_stamp.py` (~301 tok, medium) — # Copyright 2026 STARGA, Inc.
- `data_marking.py` (~2697 tok, huge) — # Copyright 2026 STARGA, Inc.
- `dead_ends.py` (~3981 tok, huge) — # Copyright 2026 STARGA, Inc.
- `dedup.py` (~4708 tok, huge) — mind-mem 4-layer deduplication filter for search results.
- `deleted_journal_pg.py` (~1198 tok, large) — # Copyright 2026 STARGA, Inc.
- `deletion_journal.py` (~1698 tok, huge) — # Copyright 2026 STARGA, Inc.
- `derivation_closure.py` (~5028 tok, huge) — # Copyright 2026 STARGA, Inc.
- `derivation_corpora.py` (~2343 tok, huge) — # Copyright 2026 STARGA, Inc.
- `derivation_sources.py` (~1558 tok, huge) — # Copyright 2026 STARGA, Inc.
- `doctor_cache.py` (~2295 tok, huge) — # Copyright 2026 STARGA, Inc.
- `door_guard.py` (~1020 tok, large) — # Copyright 2026 STARGA, Inc.
- `door_limits.py` (~2153 tok, huge) — # Copyright 2026 STARGA, Inc.
- `dream_cycle.py` (~15417 tok, huge) — mind-mem Dream Cycle — autonomous memory enrichment. Zero external deps.
- `drift_detector.py` (~6128 tok, huge) — mind-mem Semantic Belief Drift Detection.
- `drift_pairs.py` (~924 tok, large) — # Copyright 2026 STARGA, Inc.
- `durable.py` (~582 tok, large) — # Copyright 2026 STARGA, Inc.
- `edge_grounded_answer.py` (~6335 tok, huge) — # Copyright 2026 STARGA, Inc.
- `edge_proposal_claim.py` (~881 tok, large) — # Copyright 2026 STARGA, Inc.
- `encryption.py` (~8353 tok, huge) — mind-mem Encryption at Rest — optional authenticated encryption for blocks.
- `entity_ingest.py` (~3619 tok, huge) — mind-mem Entity Ingestion — regex-based entity extraction. Zero external deps.
- `entity_merge_claim.py` (~1202 tok, large) — # Copyright 2026 STARGA, Inc.
- `entity_prefetch.py` (~3151 tok, huge) — Entity-graph prefetch for recall (v3.3.0 Tier 3 #8).
- `enums.py` (~3698 tok, huge) — Centralised enum definitions for mind-mem.
- `erase_door.py` (~4995 tok, huge) — # Copyright 2026 STARGA, Inc.
- `erase_log.py` (~563 tok, large) — # Copyright 2026 STARGA, Inc.
- `error_codes.py` (~1918 tok, huge) — mind-mem Error Codes — structured error classification.
- `event_fanout.py` (~4878 tok, huge) — Governance event fan-out (v4.0 prep).
- `evidence_bundle.py` (~2205 tok, huge) — Structured evidence bundle for answerer co-design (v3.3.0 Tier 3 #7).
- `evidence_objects.py` (~15416 tok, huge) — # Copyright 2026 STARGA, Inc.
- `evidence_packer.py` (~3313 tok, huge) — Deterministic evidence packer for Mind-Mem.
- `evidence_recovery.py` (~11304 tok, huge) — # Copyright 2026 STARGA, Inc.
- `extraction_feedback.py` (~2252 tok, huge) — mind-mem Extraction Quality Feedback Tracker.
- `extractor.py` (~7670 tok, huge) — mind-mem Entity & Fact Extractor (Regex NER-lite). Zero external deps.
- `fact_slots.py` (~19945 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_fault_points.py` (~532 tok, large) — # Copyright 2026 STARGA, Inc.
- `feature_gate.py` (~2240 tok, huge) — Shared config-resolver for retrieval features (architect audit item #6).
- `federation_connect.py` (~3599 tok, huge) — # Copyright 2026 STARGA, Inc.
- `field_audit.py` (~3112 tok, huge) — mind-mem Per-Field Mutation Audit — tracks individual field changes.
- `field_forms.py` (~355 tok, medium) — # Copyright 2026 STARGA, Inc.
- `field_text.py` (~443 tok, medium) — # Copyright 2026 STARGA, Inc.
- `file_share.py` (~2296 tok, huge) — # Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
- `file_stamp.py` (~484 tok, medium) — # Copyright 2026 STARGA, Inc.
- `frame_fields.py` (~2222 tok, huge) — # Copyright 2026 STARGA, Inc.
- `gateway_hook.py` (~543 tok, large) — # Copyright 2026 STARGA, Inc.
- `governance_bench.py` (~1932 tok, huge) — mind-mem Governance Benchmark Suite.
- `governance_gate.py` (~23907 tok, huge) — # Copyright 2026 STARGA, Inc.
- `governance_raft.py` (~2474 tok, huge) — Raft-style consensus wrapper for governance writes (v4.0 prep).
- `granularity_align.py` (~6304 tok, huge) — Granularity / abstraction alignment — named merge operation (Group H, v4.0.x).
- `graph_ingest.py` (~7393 tok, huge) — Corpus → typed knowledge-graph ingestion (HITL-gated).
- `graph_recall.py` (~4634 tok, huge) — Multi-hop graph traversal for recall (v3.3.0 Tier 1 #2).
- `graph_schema.py` (~2094 tok, huge) — # Copyright 2026 STARGA, Inc.
- `graph_sources.py` (~1837 tok, huge) — # Copyright 2026 STARGA, Inc.
- `guardrail_patterns.py` (~1463 tok, large) — # Copyright 2026 STARGA, Inc.
- `guardrails.py` (~6282 tok, huge) — # Copyright 2026 STARGA, Inc.
- `guardrail_surface.py` (~1704 tok, huge) — # Copyright 2026 STARGA, Inc.
- `hash_chain_v2.py` (~11318 tok, huge) — # Copyright 2026 STARGA, Inc.
- `hidden_text.py` (~922 tok, large) — # Copyright 2026 STARGA, Inc.
- `hook_installer.py` (~6564 tok, huge) — # Copyright 2026 STARGA, Inc.
- `http_read_scope.py` (~972 tok, large) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/importers/`

- `engine.py` (~10535 tok, huge) — # Copyright 2026 STARGA, Inc.
- `fs_source.py` (~3075 tok, huge) — # Copyright 2026 STARGA, Inc.
- `__init__.py` (~1998 tok, huge) — # Copyright 2026 STARGA, Inc.
- `late_record.py` (~2047 tok, huge) — # Copyright 2026 STARGA, Inc.
- `note_parsers.py` (~3822 tok, huge) — # Copyright 2026 STARGA, Inc.
- `okf_source.py` (~1938 tok, huge) — # Copyright 2026 STARGA, Inc.
- `parsers.py` (~4018 tok, huge) — # Copyright 2026 STARGA, Inc.
- `qdrant_source.py` (~2357 tok, huge) — # Copyright 2026 STARGA, Inc.
- `quarantine.py` (~5729 tok, huge) — # Copyright 2026 STARGA, Inc.
- `records.py` (~1264 tok, large) — # Copyright 2026 STARGA, Inc.
- `_shared.py` (~947 tok, large) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/`

- `inbox_archive.py` (~542 tok, large) — # Copyright 2026 STARGA, Inc.
- `inbox.py` (~8867 tok, huge) — Inbox folder ingestion — `mm inbox-watch` (v3.9.0 candidate).
- `inbox_write.py` (~925 tok, large) — # Copyright 2026 STARGA, Inc.
- `index_day_heal.py` (~268 tok, medium) — # Copyright 2026 STARGA, Inc.
- `ingestion_pipeline.py` (~8851 tok, huge) — # Copyright 2026 STARGA, Inc.
- `ingest_landing.py` (~431 tok, medium) — # Copyright 2026 STARGA, Inc.
- `ingest_webhook.py` (~1787 tok, huge) — # Copyright 2026 STARGA, Inc.
- `__init__.py` (~1030 tok, large) — # Mind Mem — Memory + Immune System for AI agents
- `init_workspace.py` (~7041 tok, huge) — mind-mem workspace initializer. Zero external deps (Postgres optional).
- `intel_ids.py` (~486 tok, medium) — # Copyright 2026 STARGA, Inc.
- `intel_scan.py` (~15255 tok, huge) — Mind Mem Intelligence Scanner v2.0 — Self-hosted, zero external dependencies.
- `intent_router.py` (~3156 tok, huge) — mind-mem Intent Router — 9-type adaptive query intent classification.
- `interaction_signals.py` (~4844 tok, huge) — # Copyright 2026 STARGA, Inc.
- `iterative_recall.py` (~2840 tok, huge) — Iterative chain-of-retrieval for multi-hop evidence (v3.4.0).
- `journal_check.py` (~1128 tok, large) — # Copyright 2026 STARGA, Inc.
- `kalman_belief.py` (~4683 tok, huge) — # Copyright 2026 STARGA, Inc.
- `key_guard.py` (~2196 tok, huge) — # Copyright 2026 STARGA, Inc.
- `key_lineage.py` (~1496 tok, large) — # Copyright 2026 STARGA, Inc.
- `key_pending.py` (~1166 tok, large) — # Copyright 2026 STARGA, Inc.
- `key_rotation.py` (~4795 tok, huge) — # Copyright 2026 STARGA, Inc.
- `key_service.py` (~912 tok, large) — # Copyright 2026 STARGA, Inc.
- `kg_fusion.py` (~2194 tok, huge) — Typed knowledge-graph fusion into recall (opt-in, default OFF).
- `knowledge_graph.py` (~22708 tok, huge) — # Copyright 2026 STARGA, Inc.
- `landed_text.py` (~4298 tok, huge) — # Copyright 2026 STARGA, Inc.
- `ledger_anchor.py` (~1973 tok, huge) — # Copyright 2026 STARGA, Inc.
- `ledger_file.py` (~327 tok, medium) — # Copyright 2026 STARGA, Inc.
- `lifecycle_evidence.py` (~5005 tok, huge) — # Copyright 2026 STARGA, Inc.
- `lifecycle_pending.py` (~2798 tok, huge) — # Copyright 2026 STARGA, Inc.
- `lineage_kinds.py` (~1064 tok, large) — Every explicit lineage kind of a block pair, kept apart from the one-row ``co_retrieval`` edge.
- `lineage_staleness.py` (~2108 tok, huge) — Lineage→staleness propagation (v3.12.0, Theme C).
- `lint_autofix.py` (~2248 tok, huge) — # Copyright 2026 STARGA, Inc.
- `lint.py` (~3879 tok, huge) — # Copyright 2026 STARGA, Inc.
- `live_changes.py` (~1090 tok, large) — # Copyright 2026 STARGA, Inc.
- `llm_extractor.py` (~10673 tok, huge) — mind-mem LLM Entity & Fact Extractor (Optional, config-gated).
- `llm_noise_profile.py` (~5453 tok, huge) — # Copyright 2026 STARGA, Inc.
- `lock_owner.py` (~678 tok, large) — # Copyright 2026 STARGA, Inc.
- `lone_digits.py` (~414 tok, medium) — # Copyright 2026 STARGA, Inc.
- `maintenance_migrate.py` (~2990 tok, huge) — v3.2.0 §2.2 — one-shot migration helper for ``maintenance/`` subdivision.
- `maturity_breadth_scan.py` (~3066 tok, huge) — # Copyright 2026 STARGA, Inc.
- `mcp_entry.py` (~495 tok, medium) — Thin entry point for the ``mind-mem-mcp`` console script.
### `src/mind_mem/mcp/infra/`

- `acl.py` (~10375 tok, huge) — Per-tool ACL — scope enforcement for the MCP surface.
- `anon_http.py` (~752 tok, large) — # Copyright 2026 STARGA, Inc.
- `config.py` (~1329 tok, large) — ``mind-mem.json`` config loading + configurable limits.
- `constants.py` (~98 tok, small) — MCP-surface-wide constants shared by the infra submodules.
- `http_auth.py` (~2324 tok, huge) — HTTP bearer-token authentication helpers for the MCP surface.
- `__init__.py` (~838 tok, large) — MCP infrastructure compatibility exports, resolved only when requested.
- `local_door.py` (~136 tok, small) — # Copyright 2026 STARGA, Inc.
- `observability.py` (~3857 tok, huge) — Observability + DB-busy helpers for the MCP surface.
- `path_allowlist.py` (~563 tok, large) — # Copyright 2026 STARGA, Inc.
- `raised_errors.py` (~1100 tok, large) — # Copyright 2026 STARGA, Inc.
- `rate_limit.py` (~1147 tok, large) — Per-client sliding-window rate limiter for the MCP surface.
- `replies.py` (~753 tok, large) — # Copyright 2026 STARGA, Inc.
- `reply_edge.py` (~1185 tok, large) — # Copyright 2026 STARGA, Inc.
- `server_roots.py` (~2036 tok, huge) — # Copyright 2026 STARGA, Inc.
- `workspace.py` (~3387 tok, huge) — Workspace resolution + path-safety helpers.
### `src/mind_mem/mcp/`

- `__init__.py` (~215 tok, medium) — v3.2.0 §1.2 decomposition namespace — subpackage for MCP server modules.
- `resources.py` (~4538 tok, huge) — MCP ``@mcp.resource`` declarations.
### `src/mind_mem/`

- `mcp_server.py` (~2378 tok, huge) — Mind-Mem MCP Server — public facade (v3.2.0 §1.2 PR-final shim).
### `src/mind_mem/mcp/`

- `server.py` (~4361 tok, huge) — FastMCP instance + ``main()`` entry point for the Mind-Mem MCP server.
### `src/mind_mem/mcp/tools/`

- `agent.py` (~3047 tok, huge) — Agent-bridge + vault MCP tools.
- `arch_mind.py` (~3693 tok, huge) — arch-mind MCP tools — wraps the ``arch-mind`` binary as 7 MCP tools.
- `audit.py` (~4811 tok, huge) — Audit MCP tools — Merkle proofs, hash chain + evidence chain verification.
- `benchmark.py` (~2816 tok, huge) — Benchmark + category-summary MCP tools.
- `calibration.py` (~3221 tok, huge) — Calibration MCP tools — feedback (quality) + outcome attribution (utility).
- `chat.py` (~1199 tok, large) — Chat surface — grounded question answering over the workspace.
- `consolidation.py` (~8652 tok, huge) — Memory-consolidation MCP tools.
- `core.py` (~3330 tok, huge) — Context-core MCP tools — ``.mmcore`` bundle lifecycle.
- `encryption.py` (~2971 tok, huge) — At-rest encryption MCP tools — ``encrypt_file`` / ``decrypt_file``.
- `frames.py` (~2195 tok, huge) — # Copyright 2026 STARGA, Inc.
- `governance.py` (~18411 tok, huge) — Governance MCP tools — propose / apply / rollback / scan / contradictions / memory_evolution.
- `graph.py` (~10236 tok, huge) — Knowledge-graph + causal-graph MCP tools.
- `guardrails.py` (~2004 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_helpers.py` (~2200 tok, huge) — Shared tool-internal helpers — workspace paths + lazy-init singletons.
- `__init__.py` (~146 tok, small) — Per-domain ``@mcp.tool`` modules (v3.2.0 §1.2 PR-3+).
- `kernels.py` (~2385 tok, huge) — MIND kernel + compiled-truth MCP tools.
- `lineage.py` (~1056 tok, large) — MCP wrapping for the v3.11.0 typed block-lineage graph (Pattern 3).
- `lint.py` (~1635 tok, huge) — # Copyright 2026 STARGA, Inc.
- `memory_ops.py` (~19397 tok, huge) — Memory operations MCP tools — index / lifecycle / health / export.
- `mic_map.py` (~2436 tok, huge) — MIC/MAP serialization MCP tools — wraps ``mind_mem.mic_map``.
- `model.py` (~3806 tok, huge) — Model audit / signing MCP tools — wraps ``mind_mem.model_audit``,
- `ontology.py` (~1022 tok, large) — Ontology MCP tools — ``ontology_load`` + ``ontology_validate``.
- `pipeline.py` (~1179 tok, large) — MCP wrapping for pipeline-hash inspection + dirty-block re-extraction.
- `public.py` (~5931 tok, huge) — # mypy: disable-error-code="no-any-return"
- `quality.py` (~1102 tok, large) — MCP wrapping for the v3.11.0 deterministic quality gate.
- `signal.py` (~944 tok, large) — Interaction-signal MCP tools — ``observe_signal`` + ``signal_stats``.
- `trajectory.py` (~1582 tok, huge) — Trajectory-memory MCP tool — case-based recall over past task outcomes.
- `walkthrough_persona.py` (~1864 tok, huge) — MCP wrapping for v3.9 walkthrough + persona projection.
### `src/mind_mem/`

- `memory_index.py` (~2862 tok, huge) — Auto-generated hierarchical index — ``index.md`` + ``log.md`` (Group C).
- `memory_mesh.py` (~1903 tok, huge) — # Copyright 2026 STARGA, Inc.
- `memory_tiers.py` (~7005 tok, huge) — # Copyright 2026 STARGA, Inc.
- `merkle_tree.py` (~3673 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_mic_map_accel.pyx` (~1136 tok, large) — # cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
- `mic_map.py` (~8391 tok, huge) — MIC/MAP — STARGA-native serialization for MIND IR graphs.
- `migrate_copy.py` (~730 tok, large) — # Copyright 2026 STARGA, Inc.
- `mind_ffi.py` (~7804 tok, huge) — mind-mem FFI bridge — loads an optional native scoring library.
- `mind_filelock.py` (~10347 tok, huge) — mind-mem file locking — cross-platform advisory locks. Zero external deps.
- `mind_kernels.py` (~3107 tok, huge) — # Copyright 2026 STARGA, Inc.
- `mm_cli_receipts.py` (~408 tok, medium) — # Copyright 2026 STARGA, Inc.
- `model_audit.py` (~3610 tok, huge) — Model checkpoint audit — scan for remote-code hooks, unsafe pickle, tokenizer injection.
- `model_gate.py` (~7729 tok, huge) — Load-gate registry for ``mm audit-model`` checkpoints.
- `model_manifest.py` (~1584 tok, huge) — # Copyright 2026 STARGA, Inc.
- `model_pin.py` (~729 tok, large) — # Copyright 2026 STARGA, Inc.
- `model_provenance.py` (~2127 tok, huge) — Provenance allowlist check for ``mm audit-model`` checkpoints.
- `model_signature_files.py` (~2742 tok, huge) — # Copyright 2026 STARGA, Inc.
- `model_signing_doors.py` (~1654 tok, huge) — # Copyright 2026 STARGA, Inc.
- `model_signing.py` (~3217 tok, huge) — Two-key manifest signing for model checkpoints: ML-DSA-87 and SLH-DSA-SHAKE-256s.
- `module_spawn.py` (~771 tok, large) — The command and environment of a child interpreter that runs a module.
- `mrs.py` (~5300 tok, huge) — # Copyright 2026 STARGA, Inc.
- `multi_modal.py` (~3180 tok, huge) — # Copyright 2026 STARGA, Inc.
- `namespace_retrieval.py` (~5947 tok, huge) — Configuration and enforcement for namespace retrieval properties.
- `namespaces.py` (~5197 tok, huge) — mind-mem Multi-Agent Namespace & ACL Engine. Zero external deps.
- `novel_term_gate.py` (~1611 tok, huge) — # Copyright 2026 STARGA, Inc.
- `observability.py` (~3834 tok, huge) — mind-mem Observability Module. Zero external deps.
- `observation_axis.py` (~3925 tok, huge) — # Copyright 2026 STARGA, Inc.
- `observation_compress.py` (~1420 tok, large) — Observation Compression Layer for Mind-Mem.
- `ollama_host.py` (~1088 tok, large) — Single source of truth for the ollama base URL.
- `online_trainer.py` (~6133 tok, huge) — # Copyright 2026 STARGA, Inc.
- `ontology.py` (~4085 tok, huge) — # Copyright 2026 STARGA, Inc.
- `ontology_spec.py` (~1044 tok, large) — # Copyright 2026 STARGA, Inc.
- `opencode_config.py` (~1873 tok, huge) — # Copyright 2026 STARGA, Inc.
- `operator_text.py` (~4448 tok, huge) — # Copyright 2026 STARGA, Inc.
- `outbound_http.py` (~1509 tok, huge) — # Copyright 2026 STARGA, Inc.
- `outcome_actors.py` (~1321 tok, large) — Outcome signals that count distinct reporters for corroboration.
- `outcome_attribution.py` (~4497 tok, huge) — Outcome attribution — did the recalled memory actually *help*?
- `outcome_folds.py` (~857 tok, large) — # Copyright 2026 STARGA, Inc.
- `outcome_store.py` (~4902 tok, huge) — Outcome-attribution persistence over the calibration store.
- `path_redact.py` (~1937 tok, huge) — # Copyright 2026 STARGA, Inc.
- `payload_admission.py` (~3614 tok, huge) — # Copyright 2026 STARGA, Inc.
- `personas.py` (~1256 tok, large) — Persona-aware recall projection (v3.9.0 candidate).
- `pickle_archive.py` (~750 tok, large) — # Copyright 2026 STARGA, Inc.
- `pickle_scan.py` (~3465 tok, huge) — # Copyright 2026 STARGA, Inc.
- `pipeline_hash.py` (~3837 tok, huge) — Hash-of-code pipeline invalidation (v3.9.0 candidate).
- `prefetch.py` (~7610 tok, huge) — # Copyright 2026 STARGA, Inc.
- `prefix_cache.py` (~3043 tok, huge) — # Copyright 2026 STARGA, Inc.
- `preimage.py` (~1547 tok, huge) — # Copyright 2026 STARGA, Inc.
- `private_files.py` (~1213 tok, large) — # Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
- `project_key.py` (~3342 tok, huge) — # Copyright 2026 STARGA, Inc.
- `project_profile.py` (~1681 tok, huge) — # Copyright 2026 STARGA, Inc.
- `promotion_report.py` (~487 tok, medium) — # Copyright 2026 STARGA, Inc.
- `proposal_fingerprint.py` (~1472 tok, large) — # Copyright 2026 STARGA, Inc.
- `proposal_ids.py` (~881 tok, large) — # Copyright 2026 STARGA, Inc.
- `proposal_sink.py` (~2958 tok, huge) — The one writer of a staged governance proposal's proposer stamp.
- `proposal_status.py` (~1400 tok, large) — # Copyright 2026 STARGA, Inc.
- `protection.py` (~2403 tok, huge) — Runtime protection layer for mind-mem (v3.3.0+).
- `provenance_class.py` (~2682 tok, huge) — Provenance class — the FIFTH deterministic component of the validity gate.
- `py.typed` (~0 tok, tiny)
- `q1616.py` (~562 tok, large) — # Copyright 2026 STARGA, Inc.
- `quality_gate.py` (~2691 tok, huge) — Deterministic block quality gate (v3.11.0, Pattern 2).
- `query_expansion.py` (~5380 tok, huge) — Multi-query expansion for improved recall.
- `query_planner.py` (~2979 tok, huge) — Query decomposition for multi-hop questions (v3.3.0 Tier 1 #1).
- `read_authz.py` (~3445 tok, huge) — # Copyright 2026 STARGA, Inc.
- `read_own_write.py` (~433 tok, medium) — # Copyright 2026 STARGA, Inc.
- `recall_abstention.py` (~4603 tok, huge) — # Copyright 2026 STARGA, Inc.
- `recall_attestation.py` (~13101 tok, huge) — Per-run recall attestation — runtime evidence of *how* an answer was produced.
- `recall_cache_mac.py` (~883 tok, large) — # Copyright 2026 STARGA, Inc.
- `recall_cache.py` (~7251 tok, huge) — v3.2.0 — distributed recall result cache (Redis + in-process LRU fallback).
- `recall_conditions.py` (~1720 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_recall_constants.py` (~3755 tok, huge) — Recall engine constants — search fields, BM25 params, regex patterns, limits."""
- `_recall_context.py` (~2655 tok, huge) — Recall engine context packing — post-retrieval augmentation rules."""
- `_recall_detection.py` (~7244 tok, huge) — Recall engine detection — query type classification, text extraction, block utilities."""
- `recall_digests.py` (~2132 tok, huge) — Canonical digests the recall attestation commits to.
- `_recall_expansion.py` (~3248 tok, huge) — Recall engine query expansion — domain synonyms, month normalization, RM3."""
- `_recall_explain.py` (~2233 tok, huge) — Score decomposition record for explainable recall (v3.11.0, Pattern 1).
- `recall.py` (~7762 tok, huge) — mind-mem Recall Engine (BM25 + TF-IDF + Graph + Stemming). Zero external deps.
- `_recall_reranking.py` (~4315 tok, huge) — Recall engine reranking — deterministic feature-based re-scoring of BM25 hits."""
- `_recall_scoring.py` (~4992 tok, huge) — Recall engine scoring — BM25F helper, date scores, graph boosting, negation, date proximity, categories.
- `recall_smart_chunk.py` (~2826 tok, huge) — Config seam wiring :mod:`smart_chunker` into the BM25 chunk-boost path.
- `recall_supersede.py` (~2789 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_recall_temporal.py` (~2214 tok, huge) — Recall engine temporal filtering — resolve relative time references and filter blocks."""
- `_recall_tokenization.py` (~795 tok, large) — Recall engine tokenization — Porter stemmer and tokenizer."""
- `recall_vector.py` (~25323 tok, huge) — mind-mem Vector Recall Backend (Semantic Search with Embeddings).
- `_recall_workspace.py` (~2208 tok, huge) — # Copyright 2026 STARGA, Inc.
- `recompact_cli.py` (~4247 tok, huge) — Safe CLI orchestration for proposal-only memory recompaction.
- `recompaction.py` (~2489 tok, huge) — mind-mem Iterative Re-Compression ("sleep") Engine. Zero external deps.
- `recompact_place.py` (~281 tok, medium) — # Copyright 2026 STARGA, Inc.
- `record_diff.py` (~985 tok, large) — # Copyright 2026 STARGA, Inc.
- `record_gaps.py` (~994 tok, large) — # Copyright 2026 STARGA, Inc.
- `record_integrity.py` (~2018 tok, huge) — # Copyright 2026 STARGA, Inc.
- `record_restore.py` (~720 tok, large) — # Copyright 2026 STARGA, Inc.
- `record_undo.py` (~4497 tok, huge) — # Copyright 2026 STARGA, Inc.
- `relation_review.py` (~449 tok, medium) — Review aids for staged relation signals (``mm graph-backfill``).
- `removal_rows.py` (~4070 tok, huge) — # Copyright 2026 STARGA, Inc.
- `replay_check.py` (~4365 tok, huge) — # Copyright 2026 STARGA, Inc.
- `request_context.py` (~2388 tok, huge) — One immutable policy context per request, consumed by the engine itself.
- `request_text.py` (~555 tok, large) — # Copyright 2026 STARGA, Inc.
- `rerank_ensemble.py` (~4693 tok, huge) — Reranker ensemble via Borda count (v3.3.0 Tier 4 #9).
- `restore_files.py` (~1439 tok, large) — # Copyright 2026 STARGA, Inc.
- `restore_plan.py` (~4066 tok, huge) — # Copyright 2026 STARGA, Inc.
- `resume_brief.py` (~2720 tok, huge) — # Copyright 2026 STARGA, Inc.
- `retention_class.py` (~1840 tok, huge) — # Copyright 2026 STARGA, Inc.
- `retrieval_graph.py` (~8456 tok, huge) — Retrieval logger + co-retrieval graph for usage-based score propagation.
- `retrieval_receipts.py` (~6274 tok, huge) — # Copyright 2026 STARGA, Inc.
- `retrieval_trace.py` (~1252 tok, large) — Per-feature retrieval attribution (v3.3.0 architect audit item #7).
- `review_batch.py` (~3290 tok, huge) — # Copyright 2026 STARGA, Inc.
- `review_cli.py` (~2331 tok, huge) — # Copyright 2026 STARGA, Inc.
- `review_evidence.py` (~1780 tok, huge) — # Copyright 2026 STARGA, Inc.
- `review_metrics.py` (~1169 tok, large) — # Copyright 2026 STARGA, Inc.
- `review_preview.py` (~4673 tok, huge) — # Copyright 2026 STARGA, Inc.
- `review_queue.py` (~2862 tok, huge) — # Copyright 2026 STARGA, Inc.
- `review_render.py` (~2122 tok, huge) — # Copyright 2026 STARGA, Inc.
- `review_session.py` (~1743 tok, huge) — # Copyright 2026 STARGA, Inc.
- `rollback_finish.py` (~2102 tok, huge) — # Copyright 2026 STARGA, Inc.
- `rollback_rows.py` (~2526 tok, huge) — # Copyright 2026 STARGA, Inc.
- `rollback_window.py` (~1179 tok, large) — # Copyright 2026 STARGA, Inc.
- `safetensors_header.py` (~767 tok, large) — # Copyright 2026 STARGA, Inc.
- `salt_file.py` (~1235 tok, large) — # Copyright 2026 STARGA, Inc.
- `scan_sources.py` (~477 tok, medium) — # Copyright 2026 STARGA, Inc.
- `schema_state_pg.py` (~1307 tok, large) — # Copyright 2026 STARGA, Inc.
- `schema_step.py` (~326 tok, medium) — # Copyright 2026 STARGA, Inc.
- `schema_version.py` (~2588 tok, huge) — Mind-Mem Schema Version Migration. Zero external deps.
- `scopes.py` (~283 tok, medium) — # Copyright 2026 STARGA, Inc.
- `scoring_instant.py` (~1643 tok, huge) — The recency seam — one UTC date, resolved once, threaded everywhere.
- `seal_cli.py` (~1008 tok, large) — # Copyright 2026 STARGA, Inc.
- `sealed_file.py` (~2921 tok, huge) — # Copyright 2026 STARGA, Inc.
- `sealed_list.py` (~4783 tok, huge) — # Copyright 2026 STARGA, Inc.
- `sealed_list_whole.py` (~3100 tok, huge) — # Copyright 2026 STARGA, Inc.
- `sealed_mark.py` (~1063 tok, large) — # Copyright 2026 STARGA, Inc.
- `sealed_names.py` (~1142 tok, large) — # Copyright 2026 STARGA, Inc.
- `sealed_presence.py` (~2420 tok, huge) — # Copyright 2026 STARGA, Inc.
- `sealed_record.py` (~1167 tok, large) — # Copyright 2026 STARGA, Inc.
- `sealed_set.py` (~820 tok, large) — # Copyright 2026 STARGA, Inc.
- `sealed_text.py` (~2140 tok, huge) — # Copyright 2026 STARGA, Inc.
- `sealed_walk.py` (~1938 tok, huge) — # Copyright 2026 STARGA, Inc.
- `sealed_window.py` (~398 tok, medium) — # Copyright 2026 STARGA, Inc.
- `sealed_writes.py` (~622 tok, large) — # Copyright 2026 STARGA, Inc.
- `search_exits.py` (~2481 tok, huge) — # Copyright 2026 STARGA, Inc.
- `secret_shapes.py` (~1510 tok, huge) — # Copyright 2026 STARGA, Inc.
- `secret_text.py` (~594 tok, large) — # Copyright 2026 STARGA, Inc.
- `self_update.py` (~5219 tok, huge) — # Copyright 2026 STARGA, Inc.
- `semantic_capability.py` (~219 tok, medium) — Explicit capability boundary for semantic answer verification.
- `served_ledger.py` (~13409 tok, huge) — # Copyright 2026 STARGA, Inc.
- `served_ledger_tail.py` (~1360 tok, large) — # Copyright 2026 STARGA, Inc.
- `session_boost.py` (~1511 tok, huge) — Session-boundary preservation for recall (v3.3.0 Tier 2 #5).
- `session_expansion.py` (~2104 tok, huge) — Session expansion: answer from whole conversation sessions instead of isolated turns.
- `session_summarizer.py` (~4547 tok, huge) — mind-mem Session Summarizer. Zero external deps.
- `settings_text.py` (~548 tok, large) — # Copyright 2026 STARGA, Inc.
- `shared_store.py` (~1309 tok, large) — # Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
- `skill_bundle.py` (~1087 tok, large) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/skill_opt/`

- `adapters.py` (~2790 tok, huge) — # Copyright 2026 STARGA, Inc.
- `analyzer.py` (~2231 tok, huge) — # Copyright 2026 STARGA, Inc.
- `config.py` (~1672 tok, huge) — # Copyright 2026 STARGA, Inc.
- `fleet_bridge.py` (~2254 tok, huge) — # Copyright 2026 STARGA, Inc.
- `history.py` (~2579 tok, huge) — # Copyright 2026 STARGA, Inc.
- `__init__.py` (~89 tok, small) — # Copyright 2026 STARGA, Inc.
- `mutator.py` (~907 tok, large) — # Copyright 2026 STARGA, Inc.
- `scorer.py` (~1404 tok, large) — # Copyright 2026 STARGA, Inc.
- `staged.py` (~540 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_runner.py` (~2429 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_types.py` (~1612 tok, huge) — # Copyright 2026 STARGA, Inc.
- `validator.py` (~3224 tok, huge) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/slh_dsa/`

- `_core.py` (~1888 tok, huge) — # Copyright 2026 STARGA, Inc.
- `__init__.py` (~630 tok, large) — # Copyright 2026 STARGA, Inc.
- `_sign.py` (~1592 tok, huge) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/`

- `slot_proposal.py` (~537 tok, large) — Render a staged closed-slot proposal (``closed_slots.stage_slot_update``).
- `smart_chunker.py` (~7626 tok, huge) — mind-mem Smart Chunker — Semantic-boundary document chunking.
- `smoke_test.sh` (~694 tok, large) — mind-mem Smoke Test — end-to-end verification
- `snapshot_orphans.py` (~1627 tok, huge) — # Copyright 2026 STARGA, Inc.
- `snapshot_rewind.py` (~3857 tok, huge) — # Copyright 2026 STARGA, Inc.
- `spec_binding.py` (~3946 tok, huge) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/spec/`

- `export_asyncapi.py` (~3903 tok, huge) — # Copyright 2026 STARGA, Inc.
- `export_openapi.py` (~2243 tok, huge) — # Copyright 2026 STARGA, Inc.
- `__init__.py` (~215 tok, medium) — # Copyright 2026 STARGA, Inc.
- `_paths.py` (~516 tok, large) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/`

- `speculative_prefetch.py` (~3195 tok, huge) — # Copyright 2026 STARGA, Inc.
- `sqlite_uri.py` (~159 tok, small) — # Copyright 2026 STARGA, Inc.
- `sqlite_wal.py` (~292 tok, medium) — # Copyright 2026 STARGA, Inc.
- `staleness.py` (~1179 tok, large) — # Copyright 2026 STARGA, Inc.
- `status_cell.py` (~421 tok, medium) — # Copyright 2026 STARGA, Inc.
- `step_owner.py` (~828 tok, large) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/storage/`

- `corpus_files.py` (~5181 tok, huge) — # Copyright 2026 STARGA, Inc.
- `__init__.py` (~5437 tok, huge) — Storage factory for mind-mem block stores (v3.2.0).
- `refusal.py` (~946 tok, large) — # Copyright 2026 STARGA, Inc.
- `sharded_pg.py` (~6413 tok, huge) — Sharded Postgres / Citus routing (v4.0 prep).
### `src/mind_mem/`

- `store_modes.py` (~1714 tok, huge) — # Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
- `streaming.py` (~6293 tok, huge) — Rate-limited front gate for the ingest webhook (v3.3.0, wired 5.0.1).
- `summary_links.py` (~782 tok, large) — # Copyright 2026 STARGA, Inc.
- `superseded_source.py` (~798 tok, large) — # Copyright 2026 STARGA, Inc.
- `task_frames.py` (~3705 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_task_status_literals.sh` (~154 tok, small) — AUTO-GENERATED — do not edit by hand.
- `telemetry.py` (~3199 tok, huge) — mind-mem Telemetry — OpenTelemetry traces + Prometheus metrics.
### `src/mind_mem/templates/`

- `AUDIT.md` (~31 tok, tiny) — AUDIT — MIND-Mem v1.0
- `BRIEFINGS.md` (~47 tok, tiny) — BRIEFINGS — MIND-Mem v1.0
- `CONTRADICTIONS.md` (~57 tok, small) — CONTRADICTIONS — MIND-Mem v1.0
- `DECISIONS.md` (~87 tok, small) — DECISIONS — MIND-Mem v1.0
- `DECISIONS_PROPOSED.md` (~50 tok, small) — DECISIONS_PROPOSED — MIND-Mem v1.0
- `DRIFT.md` (~55 tok, small) — DRIFT — MIND-Mem v1.0
- `EDITS_PROPOSED.md` (~34 tok, tiny) — EDITS_PROPOSED — MIND-Mem v1.0
- `IMPACT.md` (~43 tok, tiny) — IMPACT — MIND-Mem v1.0
- `incidents.md` (~38 tok, tiny) — INCIDENTS — MIND-Mem v1.0
- `intel-state.json` (~197 tok, small) — Keys: governance_mode, version, auto_apply_low_risk, flip_gate_week1_clean, last_scan
- `maint-state.json` (~12 tok, tiny) — Keys: last_run, last_weekly
- `MEMORY.md` (~70 tok, small) — Memory Protocol v1.0
- `people.md` (~31 tok, tiny) — PEOPLE — MIND-Mem v1.0
- `projects.md` (~39 tok, tiny) — PROJECTS — MIND-Mem v1.0
- `SCAN_LOG.md` (~80 tok, small) — SCAN_LOG — MIND-Mem v1.0
- `SIGNALS.md` (~51 tok, small) — SIGNALS — MIND-Mem v1.0
- `TASKS.md` (~93 tok, small) — TASKS — MIND-Mem v1.0
- `TASKS_PROPOSED.md` (~33 tok, tiny) — TASKS_PROPOSED — MIND-Mem v1.0
- `tools.md` (~33 tok, tiny) — TOOLS — MIND-Mem v1.0
### `src/mind_mem/`

- `temporal_metadata.py` (~1938 tok, huge) — Temporal metadata injection for retrieved blocks (v3.4.0).
- `tenant_audit.py` (~2360 tok, huge) — Per-tenant audit chain isolation (v4.0 prep).
- `tenant_kms.py` (~3010 tok, huge) — Per-tenant key management + envelope encryption (v4.0 prep).
- `terminal_text.py` (~795 tok, large) — # Copyright 2026 STARGA, Inc.
- `token_expiry.py` (~617 tok, large) — Pure parsing and filtering for optional bearer-token expiries.
### `src/mind_mem/tool_output/`

- `__init__.py` (~200 tok, medium) — mind_mem.tool_output — context-offload for large command/tool output (§5).
- `store.py` (~3940 tok, huge) — Tool-output store — full text out-of-context, keyed by handle (mind-mem §5).
- `summarize.py` (~2197 tok, huge) — Deterministic tool-output summarizer (mind-mem §5 — context offload).
### `src/mind_mem/`

- `tracking.py` (~6283 tok, huge) — # Copyright 2026 STARGA, Inc.
- `trajectory_claim.py` (~804 tok, large) — # Copyright 2026 STARGA, Inc.
- `trajectory.py` (~6376 tok, huge) — Trajectory Memory — task execution trace storage and recall.
- `transcript_capture.py` (~4259 tok, huge) — mind-mem Transcript JSONL Capture. Zero external deps.
- `tree_files.py` (~1157 tok, large) — # Copyright 2026 STARGA, Inc. — Apache-2.0 (see ../LICENSE).
- `trust_scores.py` (~2416 tok, huge) — Standalone trust surface — a thin façade over the validity gate.
- `trust_signals.py` (~2118 tok, huge) — Workspace signal loaders for the validity gate's provenance component.
- `truth_score.py` (~1975 tok, huge) — Probabilistic truth score for memory blocks (v3.3.0).
- `turbo_quant.py` (~1295 tok, large) — # Copyright 2026 STARGA, Inc.
- `uncertainty_propagation.py` (~1262 tok, large) — # Copyright 2026 STARGA, Inc.
- `undo_journal_pg.py` (~1597 tok, huge) — # Copyright 2026 STARGA, Inc.
- `undo_journal.py` (~4264 tok, huge) — # Copyright 2026 STARGA, Inc.
- `union_recall.py` (~1312 tok, large) — Union-style retrieval for decomposed queries (v3.4.0).
- `usage_meter.py` (~5233 tok, huge) — # Copyright 2026 STARGA, Inc.
### `src/mind_mem/v4/`

- `backpressure.py` (~4315 tok, huge) — v4 backpressure controller (round 4 audit, 9.75→10 gap).
- `block_kinds.py` (~6483 tok, huge) — v4 block-kind taxonomy (Group B: knowledge graph).
- `block_metadata.py` (~4055 tok, huge) — v4 block metadata + schema-validation hooks.
- `block_versioning.py` (~1872 tok, huge) — Block versioning + time-travel — reconstruct what a block said, and when.
- `circuit_breaker.py` (~4577 tok, huge) — v4 circuit breaker (round 5 audit, Mistral + GLM 9.9→10 gap).
- `cognitive_kernel.py` (~2851 tok, huge) — v4 Cognitive Mind Kernel — composable retrieval strategies (Group A).
- `embedding_pipeline.py` (~2388 tok, huge) — v4 embedding auto-derivation pipeline (Group A — closes the
- `feature_flags.py` (~6958 tok, huge) — v4.0 feature-flag registry.
- `federation_client.py` (~5361 tok, huge) — Federation wire-transport client for mind-mem v4.
- `federation.py` (~7347 tok, huge) — v4 federated cross-agent consistency (Group D).
- `flag_registry.py` (~8516 tok, huge) — Three-state registry for every declared v4 feature flag.
- `health.py` (~2527 tok, huge) — v4 health-check surface (round 4 audit, 9.75→10 gap).
- `hnsw_kind_index.py` (~3547 tok, huge) — v4 HNSW kind-filtered ANN index (Group D).
- `__init__.py` (~1010 tok, large) — mind-mem v4.0 surface — side-by-side scaffolding, default OFF.
- `kernels.py` (~4065 tok, huge) — v4 kernel strategy implementations (Group A).
- `kind_backfill.py` (~3066 tok, huge) — The v4 kind-index build pass — ``mm kinds backfill``'s engine.
- `kind_summaries.py` (~5349 tok, huge) — v4 per-kind global summaries (Group B — GraphRAG-style).
- `logging_context.py` (~1422 tok, large) — v4 structured logging context (round 4 audit, 9.75→10 gap).
- `observability.py` (~2993 tok, huge) — v4 observability — counters, timers, histograms, exporters.
- `pq.py` (~5262 tok, huge) — v4 product-quantization (PQ) encoding for embedding storage (Group D).
- `self_editing.py` (~3873 tok, huge) — v4 self-editing on recall (Group A — MemGPT pattern).
- `surprise_retrieval.py` (~2619 tok, huge) — v4 surprise-weighted retrieval term (Group A: cognition / model layer).
- `tls_floor.py` (~4385 tok, huge) — TLS 1.3 floor and certificate pinning for mind-mem's own network surfaces.
- `vocabulary.py` (~3042 tok, huge) — v4 vocabulary-bound fields — per-workspace controlled vocabularies.
### `src/mind_mem/`

- `validate_py.py` (~5834 tok, huge) — Mind Mem Integrity Validator — canonical engine.
- `validate.sh` (~1490 tok, large) — src/mind_mem/validate.sh — thin forwarder to the Python validator.
- `validate.sh.pre-forwarder` (~7379 tok, huge) — #!/usr/bin/env bash
- `validity_gate.py` (~4382 tok, huge) — Phase-2 recall validity gate — flag-gated, deterministic demotion.
- `value_lines.py` (~366 tok, medium) — # Copyright 2026 STARGA, Inc.
- `vault_target_guard.py` (~3123 tok, huge) — A vault write never lands in a directory that a workspace's store owns.
- `vector_guard.py` (~1077 tok, large) — # Copyright 2026 STARGA, Inc.
- `vector_inertness.py` (~3064 tok, huge) — # Copyright 2026 STARGA, Inc.
- `vector_postgres_generation.py` (~1399 tok, large) — # Copyright 2026 STARGA, Inc.
- `vector_provenance.py` (~1830 tok, huge) — # Copyright 2026 STARGA, Inc.
- `vector_sent.py` (~604 tok, large) — # Copyright 2026 STARGA, Inc.
- `vector_sqlite_generation.py` (~3836 tok, huge) — # Copyright 2026 STARGA, Inc.
- `verify_cli.py` (~11788 tok, huge) — # Copyright 2026 STARGA, Inc.
- `viewer.py` (~3706 tok, huge) — Read-only local memory and graph viewer.
### `src/mind_mem/viewer_static/`

- `app.js` (~563 tok, large)
- `index.html` (~230 tok, medium) — <!doctype html>
- `style.css` (~72 tok, small) — :root{font-family:system-ui,sans-serif;color:#1e293b;background:#f8fafc}body{mar
### `src/mind_mem/`

- `walkthrough.py` (~2460 tok, huge) — Dependency-ordered walkthrough — `compile_walkthrough` (v3.9.0 candidate).
- `wal_legacy.py` (~863 tok, large) — # Copyright 2026 STARGA, Inc.
- `wal_resolve.py` (~3389 tok, huge) — # Copyright 2026 STARGA, Inc.
- `watcher.py` (~1453 tok, large) — Mind-Mem File Watcher — auto-reindex on workspace changes. Zero external deps.
- `word_split.py` (~1086 tok, large) — # Copyright 2026 STARGA, Inc.
- `workspace_registry.py` (~3569 tok, huge) — # Copyright 2026 STARGA, Inc.
- `world_anchors.py` (~2986 tok, huge) — # Copyright 2026 STARGA, Inc.
- `world_git_probe.py` (~1670 tok, huge) — # Copyright 2026 STARGA, Inc.
- `world_staleness_config.py` (~1671 tok, huge) — # Copyright 2026 STARGA, Inc.
- `world_staleness.py` (~3931 tok, huge) — # Copyright 2026 STARGA, Inc.
- `world_symbol_probe.py` (~1461 tok, large) — # Copyright 2026 STARGA, Inc.
- `write_ahead_log.py` (~2000 tok, huge) — # Copyright 2026 STARGA, Inc.
- `write_ids.py` (~1142 tok, large) — # Copyright 2026 STARGA, Inc.
- `write_version.py` (~751 tok, large) — # Copyright 2026 STARGA, Inc.
### `tests/`

- `_abstention_fixture.py` (~2135 tok, huge) — # Copyright 2026 STARGA, Inc.
- `acl_invalid_states.py` (~867 tok, large) — # Copyright 2026 STARGA, Inc.
- `anon_http_harness.py` (~1497 tok, large) — # Copyright 2026 STARGA, Inc.
- `_applied_state.py` (~425 tok, medium) — # Copyright 2026 STARGA, Inc.
- `_built_project.py` (~1151 tok, large) — # Copyright 2026 STARGA, Inc.
- `_census_reason_fixtures.py` (~693 tok, large) — # Copyright 2026 STARGA, Inc.
- `conftest.py` (~4980 tok, huge) — Shared test fixtures.
- `_create_only_callers.py` (~395 tok, medium) — # Copyright 2026 STARGA, Inc.
- `_doctor_store.py` (~1834 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_door_walk.py` (~2176 tok, huge) — The call-graph walk that finds every staging and approval door of the package.
- `_ended.py` (~269 tok, medium) — # Copyright 2026 STARGA, Inc.
- `_erase_doors.py` (~1336 tok, large) — # Copyright 2026 STARGA, Inc.
- `_erase_truth.py` (~1368 tok, large) — # Copyright 2026 STARGA, Inc.
- `_exception_text_scan.py` (~1375 tok, large) — # Copyright 2026 STARGA, Inc.
- `_f6_callers.py` (~468 tok, medium) — # Copyright 2026 STARGA, Inc.
- `_f6_counts.py` (~2721 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_f6_entries.py` (~4309 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_f6_lists.py` (~3627 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_f6_order.py` (~1276 tok, large) — # Copyright 2026 STARGA, Inc.
- `f6_plaintext_at_base.py` (~728 tok, large) — # Copyright 2026 STARGA, Inc.
- `_f6_sites.py` (~2072 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_f6_sweep.py` (~4429 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_f6_work.py` (~3224 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_f6_work_rows.py` (~5408 tok, huge) — # Copyright 2026 STARGA, Inc.
### `tests/fixtures/`

- `ci_jobs_advisory_red.json` (~2657 tok, huge) — Keys: _provenance, workflow_runs, 90000000001
- `ci_jobs_by_run.json` (~7130 tok, huge) — Keys: _provenance, 33579619488, 33511997100, 33566252435
- `ci_runs_by_sha.json` (~471 tok, medium) — Keys: 1ec7f63e011443eca2e63299b08c51241fa09915, 313134b66d99b9ebaed8af77fb0092a6b5115c53, a0850815782277b17fbd1243fd0f084d51a0e651, ba4cd4e12de5091b38d971b0ee921f47effd2acd
- `code_scanning_alerts_open.json` (~248 tok, medium)
- `code_scanning_analyses.json` (~213 tok, medium)
- `fact_slots_changed_cases.json` (~4444 tok, huge)
### `tests/fixtures/importers/agent_memory/`

- `feedback_append_only_writes.md` (~125 tok, small)
- `MEMORY.md` (~59 tok, small) — Auto Memory
### `tests/fixtures/importers/agent_memory/memory/`

- `nested_retention_policy.md` (~73 tok, small)
### `tests/fixtures/importers/agent_memory/`

- `OPERATING-MANUAL.md` (~63 tok, small) — Operating manual
- `reference_pool_health_checks.md` (~136 tok, small)
### `tests/fixtures/importers/`

- `chat_session.json` (~293 tok, medium) — Keys: session_id, created_at, messages
- `chroma_export.json` (~245 tok, medium) — Keys: collection, ids, documents, metadatas, embeddings
- `chroma_near_duplicates.json` (~86 tok, small) — Keys: collection, ids, documents, metadatas
- `letta_agent.af.json` (~268 tok, medium) — Keys: agent_type, name, created_at, system, core_memory
- `mem0_export.json` (~326 tok, medium) — Keys: results
### `tests/fixtures/importers/vault/daily/`

- `2026-01-15.md` (~31 tok, tiny) — 2026-01-15
### `tests/fixtures/importers/vault/notes/`

- `architecture.md` (~93 tok, small)
- `empty-note.md` (~7 tok, tiny)
### `tests/fixtures/importers/vault/notes/incidents/`

- `connection-pool-outage.md` (~75 tok, small)
### `tests/fixtures/importers/vault/.obsidian/`

- `app.json` (~7 tok, tiny) — Keys: editorMode
### `tests/fixtures/importers/vault/templates/`

- `note.md` (~18 tok, tiny)
### `tests/fixtures/`

- `locomo_mini.json` (~710 tok, large)
### `tests/fixtures/public_names_5_0_3/`

- `part1.json` (~889 tok, large) — Keys: tools
- `part2.json` (~1045 tok, large) — Keys: tools
- `part3.json` (~206 tok, medium) — Keys: verbs
### `tests/fixtures/`

- `pypi_mind_mem_releases.json` (~483 tok, medium) — Keys: info, releases
- `storing_doors.json` (~6027 tok, huge) — Keys: content:a file of mm import, content:a file of the inbox, content:the signals of every reader of logs and transcripts, grpc:approve, grpc:propose
- `write_door_registry.json` (~3685 tok, huge) — Keys: src/mind_mem/agent_messaging.py::send_message::create_block, src/mind_mem/anchoring.py::restamp_unanchored::write_unchanged, src/mind_mem/api/grpc_server.py::handle_governance::getattr(?), src/mind_mem/apply_engine.py::_op_append_block::create_new_blocks, src/mind_mem/apply_engine.py::_op_append_list_item::write_unchanged
### `tests/fixtures/write_raw_registry/`

- `part1.json` (~3603 tok, huge) — Keys: src/mind_mem/append_only.py::ensure_append_only::os.open, src/mind_mem/append_only.py::is_append_only::os.open, src/mind_mem/apply_engine.py::_cleanup_orphan_files::os.remove, src/mind_mem/apply_engine.py::_live_config_kept::atomic_write, src/mind_mem/apply_engine.py::_live_config_kept::os.remove
- `part2.json` (~3959 tok, huge) — Keys: src/mind_mem/deletion_journal.py::note_left::open, src/mind_mem/encryption.py::_replace_corpus_file::create_beside, src/mind_mem/encryption.py::_replace_corpus_file::os.fdopen, src/mind_mem/encryption.py::_replace_corpus_file::os.unlink, src/mind_mem/encryption.py::_replace_corpus_file::replace_file
- `part3.json` (~3245 tok, huge) — Keys: src/mind_mem/mm_cli.py::config_set::atomic_write, src/mind_mem/model_gate.py::_atomic_write_json::os.fdopen, src/mind_mem/model_gate.py::_atomic_write_json::os.unlink, src/mind_mem/model_gate.py::_atomic_write_json::replace_file, src/mind_mem/namespaces.py::init_multi_agent_workspace::open
- `part4.json` (~1868 tok, huge) — Keys: src/mind_mem/acl_file.py::_create_exclusive::os.fdopen, src/mind_mem/acl_file.py::_create_exclusive::os.open, src/mind_mem/acl_file.py::_open_regular::os.open, src/mind_mem/acl_file.py::_write_temp::os.unlink, src/mind_mem/acl_file.py::create_acl_file::os.link
- `part5.json` (~1985 tok, huge) — Keys: src/mind_mem/durable.py::flush_file::os.open, src/mind_mem/durable.py::flush_folder::os.open, src/mind_mem/file_share.py::_discard::os.unlink, src/mind_mem/file_share.py::atomic_write::replace_file, src/mind_mem/file_share.py::atomic_write::stage_file
### `tests/`

- `_header_reads.py` (~1482 tok, large) — # Copyright 2026 STARGA, Inc.
### `tests/integration/`

- `__init__.py` (~0 tok, tiny)
- `test_full_pipeline.py` (~1982 tok, huge) — Integration test: full mind-mem pipeline.
### `tests/`

- `_ledger_rows.py` (~1486 tok, large) — # Copyright 2026 STARGA, Inc.
- `_ledger_workers.py` (~424 tok, medium) — # Copyright 2026 STARGA, Inc.
- `_measured.py` (~419 tok, medium) — # Copyright 2026 STARGA, Inc.
- `_model_signing_speed.py` (~550 tok, large) — One fixed key pair for the signing door tests, and each SLH-DSA signature made once.
- `_network_guard.py` (~2269 tok, huge) — No test of the default run opens a connection to an address that is not local.
- `_older_proposal.py` (~251 tok, medium) — # Copyright 2026 STARGA, Inc.
- `_open_audit.py` (~744 tok, large) — # Copyright 2026 STARGA, Inc.
- `_pg_pool_guard.py` (~696 tok, large) — Close the Postgres pools a test opened, so per-test schemas do not pile up.
- `_pg_recorder.py` (~1300 tok, large) — # Copyright 2026 STARGA, Inc.
- `_pin_resolver.py` (~5152 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_platform_compat.py` (~3662 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_reason_screen_fixtures.py` (~1167 tok, large) — # Copyright 2026 STARGA, Inc.
- `_recall_clock_sentinel.py` (~3033 tok, huge) — Two independent instruments for proving the recall scoring path reads no clock.
### `tests/red_team/`

- `behavioral_audit.py` (~636 tok, large) — Behavioral audit scaffold for the mind-mem MCP surface.
- `conftest.py` (~170 tok, small) — pytest configuration for the red_team test package.
- `__init__.py` (~0 tok, tiny)
### `tests/red_team/transcripts/`

- `.gitkeep` (~0 tok, tiny)
### `tests/`

- `_reply_sweep.py` (~1504 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_restart_worker.py` (~176 tok, small) — # Copyright 2026 STARGA, Inc.
- `_restore_scope.py` (~540 tok, large) — # Copyright 2026 STARGA, Inc.
- `_review_autoapprove_scan.py` (~1369 tok, large) — # Copyright 2026 STARGA, Inc.
- `_review_fixtures.py` (~2062 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_sealed_ws.py` (~819 tok, large) — # Copyright 2026 STARGA, Inc.
- `_search_exits.py` (~1892 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_slow_peer.py` (~468 tok, medium) — # Copyright 2026 STARGA, Inc.
- `_status_forms.py` (~1570 tok, huge) — # Copyright 2026 STARGA, Inc.
- `stdio_reach_fixture.py` (~1098 tok, large) — # Copyright 2026 STARGA, Inc.
- `_stops.py` (~643 tok, large) — # Copyright 2026 STARGA, Inc.
- `_storing_doors.py` (~3231 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_storing_programs.py` (~1395 tok, large) — # Copyright 2026 STARGA, Inc.
- `_supersede_scenarios.py` (~1708 tok, huge) — Workspaces and recall legs shared by the supersede-chain and index-namespace tests.
- `test_a_big_scope_keeps_every_digest.py` (~1130 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_ab_report_unstated_comparability.py` (~1048 tok, large) — An unstated comparability field is not agreement.
- `test_abstention_classifier.py` (~3963 tok, huge) — Tests for the adversarial abstention classifier."""
- `test_abstention_doors.py` (~2744 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_abstention_separation.py` (~2375 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_abstention_store.py` (~5632 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_accountability_dashboard.py` (~6883 tok, huge) — RA.5 — the lifecycle-tier dashboard, and the four refusals it inherits.
- `test_accountability_views.py` (~6566 tok, huge) — RA.2 — precision and waste as derived views, and the four refusals that shape them.
- `test_acl_default_immutable.py` (~892 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_acl_file_create.py` (~959 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_acl_file_special_entries.py` (~717 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_acl_invalid_fail_closed.py` (~2408 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_acl_invalid_field_types.py` (~1672 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_acl_invalid_rest.py` (~1643 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_acl_invalid_sweep.py` (~1243 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_acl_staging_readers.py` (~5914 tok, huge) — A user-scope staging write is allowed only while no reader serves it to others.
- `test_acl_tool_coverage.py` (~2384 tok, huge) — ACL coverage invariant for the MCP tool surface.
- `test_acl_user_scope_read_only.py` (~7523 tok, huge) — No USER-scope MCP tool may write, in any argument combination.
- `test_active_only_across_stores.py` (~2277 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_active_only_filter.py` (~312 tok, medium) — Tests for active_only recall filter."""
- `test_active_only_index_legs.py` (~1184 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_adjacent_public_acl.py` (~3611 tok, huge) — ACL controls for public retrieval doors beside the ranked recall tool."""
- `test_admissibility_unreadable_status.py` (~1130 tok, large) — An unreadable ``Status`` must be withheld on the stale-index path too.
- `test_admission_non_string_status.py` (~288 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_admission_routing_read_legs.py` (~3013 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_admission_rule_examples.py` (~842 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_admission_seam.py` (~12891 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_admit_proposal_openers.py` (~3596 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_adversarial_corpus.py` (~2329 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_agent_bridge.py` (~2335 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_agent_bridge_sync_dirs.py` (~1328 tok, large) — Regression tests for VaultBridge.scan's sync_dirs handling.
- `test_agent_id_filter.py` (~335 tok, medium) — Tests for agent_id namespace filtering."""
- `test_agent_messaging.py` (~2778 tok, huge) — Tests for v4.0.19 agent-to-agent messaging (`mm send` / `mm inbox`).
- `test_a_journal_from_disk_is_checked.py` (~2755 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_a_kill_at_the_close_loses_no_digest.py` (~1271 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_a_killed_apply_gets_its_receipt.py` (~946 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_alerting.py` (~2038 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_alert_url_allowlist.py` (~2003 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_alignment_tar_extraction.py` (~1221 tok, large) — The docs-alignment authority unpacks a ``git archive`` tarball; prove it
- `test_allow_decompose.py` (~311 tok, medium) — Tests for _allow_decompose recall parameter."""
- `test_an_approval_can_name_its_text.py` (~1456 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_anon_http_gate.py` (~1941 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_anon_http_transport.py` (~1724 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_answer_facts.py` (~2746 tok, huge) — Computed evidence facts: resolved event dates, deltas, neighbours and choice options.
- `test_answer_quality_confidence.py` (~761 tok, large) — ``self_consistency`` confidence must be votes over samples REQUESTED.
- `test_answer_quality.py` (~1288 tok, large) — Tests for the v3.3.0 answer-quality shims."""
- `test_anticipation_cache_corpus_stamp.py` (~2080 tok, huge) — The anticipation cache never serves an answer a non-governed write changed.
- `test_anticipation_cache_limit.py` (~950 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_anticipation_cache.py` (~10363 tok, huge) — The anticipation cache, proven to retire with the ledger head rather than a clock.
- `test_api_keys.py` (~2133 tok, huge) — Tests for APIKeyStore in src/mind_mem/api/api_keys.py."""
- `test_append_only_audit_log.py` (~3895 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_apply_abort_is_recorded.py` (~5008 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_apply_create_unparsed_op.py` (~781 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_apply_double_apply_guard.py` (~424 tok, medium) — apply must re-validate proposal status UNDER the workspace lock.
- `test_apply_engine_audit_gates.py` (~3493 tok, huge) — Apply-engine gates that were reporting a verdict they had not earned.
- `test_apply_engine_backend_routing.py` (~1074 tok, large) — v3.2.0 §1.4 PR-6 — apply_engine routes through configured BlockStore."""
- `test_apply_engine_op_routing.py` (~2130 tok, huge) — v3.2.2 — execute_op routes block-level ops through BlockStore.
- `test_apply_engine.py` (~13164 tok, huge) — Tests for apply_engine.py — focus on security, validation, and rollback."""
- `test_apply_engine_text_range_atomic.py` (~2033 tok, huge) — Text-range ops (``insert_after_block`` / ``replace_range``) must be atomic.
- `test_apply_engine_timestamp_utc.py` (~3375 tok, huge) — Apply/rollback audit timestamps must be genuinely UTC, not local-time-with-a-Z.
- `test_apply_rollback_rows.py` (~2120 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_apply_runs_after_an_erase.py` (~2228 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_approver_not_proposer.py` (~3090 tok, huge) — Separation of duties: the identity that proposed a change cannot approve it.
- `test_approver_precedence.py` (~2058 tok, huge) — The approval identity rules: each argument-precedence rule and each comparison is pinned.
- `test_archive_limits.py` (~1279 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_arch_mind_argument_guards.py` (~1530 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_arch_mind_fixture_provenance.py` (~3452 tok, huge) — Provenance of the arch-mind governance fixtures.
- `test_arch_mind_rules_gate.py` (~4959 tok, huge) — Mechanical enforcement of ``.arch-mind/rules.mind``.
- `test_a_seal_is_proven.py` (~663 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_aside_is_named.py` (~1129 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_a_stop_between_two_writes.py` (~3330 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_atomicity_maintenance_scope.py` (~1325 tok, large) — v3.2.0 §2.2 — regression test for the ``maintenance/`` atomicity fix.
- `test_atomic_write.py` (~1957 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_audit_chain.py` (~2552 tok, huge) — Tests for mind-mem hash-chain mutation log (audit_chain.py)."""
- `test_audit_pinned.py` (~3587 tok, huge) — Pinned-model audit pipeline — release-CI gate.
- `test_author_identity_pairs.py` (~1848 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_author_identity_trailers.py` (~709 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_auto_resolver.py` (~1185 tok, large) — Tests for mind-mem auto contradiction resolution (auto_resolver.py)."""
- `test_axis_recall_mcp.py` (~1381 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_axis_recall.py` (~3683 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_b34_second_process.py` (~1018 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_backpressure_recovery.py` (~1081 tok, large) — Two defects the slice-3 verifier reproduced, pinned so they cannot return.
- `test_backpressure_wiring.py` (~5799 tok, huge) — ``v4/backpressure`` wired into the producer loops that can drown the store.
- `test_backup_is_private.py` (~1002 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_backup_keys.py` (~3448 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_backup_restore.py` (~3508 tok, huge) — Tests for backup_restore.py — zero external deps (stdlib unittest)."""
- `test_bad_port_and_answers.py` (~910 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_bandit_gate.py` (~5280 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_baseline_snapshot.py` (~3033 tok, huge) — Tests for baseline snapshot and drift detection (#431)."""
- `test_bench_eval_harness.py` (~4522 tok, huge) — Tests for the LongMemEval consolidation harness (self-asserting adapters).
- `test_bench_hard_timeout.py` (~1824 tok, huge) — The per-question timeout must preempt a NATIVE hang, not just a Python one.
- `test_bench_hybrid_dispatch.py` (~6324 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_bigrams.py` (~168 tok, small) — Tests for bigram extraction."""
- `test_binding_restore_integrity.py` (~3937 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_binding_restore_round2.py` (~3838 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_bitemporal_edge_validity.py` (~2524 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_block_boundary_rule.py` (~1559 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_block_id_format.py` (~345 tok, medium) — Tests for block ID format validation."""
- `test_block_id_prefix.py` (~1234 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_block_lineage.py` (~2303 tok, huge) — Tests for the v3.11.0 typed block-lineage graph (Pattern 3)."""
- `test_block_maturity_group_h.py` (~4178 tok, huge) — Tests for Group H maturity metric — consolidation gate.
- `test_block_metadata.py` (~945 tok, large) — Tests for A-MEM block metadata evolution."""
- `test_block_metadata_wiring.py` (~3680 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_block_meta_store_wiring.py` (~1963 tok, huge) — The block-metadata store must exist, and one importance scale must reach the planner.
- `test_block_parser_chunks.py` (~1658 tok, huge) — Tests for block_parser.py — overlapping chunk splitting + dedup."""
- `test_block_parser_edge.py` (~643 tok, large) — Extended block parser tests."""
- `test_block_parser_fields.py` (~377 tok, medium) — Tests for block parser field extraction."""
- `test_block_parser_multifile.py` (~337 tok, medium) — Tests for parsing multiple files."""
- `test_block_parser_no_silent_truncation.py` (~638 tok, large) — Regression: block_parser must not silently drop corpus past a size cap.
- `test_block_parser.py` (~3427 tok, huge) — Tests for block_parser.py — zero external deps (stdlib unittest)."""
- `test_block_parser_spacing.py` (~685 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_block_parser_value_space.py` (~308 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_block_provenance.py` (~3753 tok, huge) — Tests for provenance-rich blocks (roadmap Group E).
- `test_block_store_encrypted.py` (~1004 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_block_store_encrypted_write_surface.py` (~4220 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_block_store_lock.py` (~928 tok, large) — v3.2.0 §1.4 PR-4 — MarkdownBlockStore.lock() tests."""
- `test_block_store.py` (~2220 tok, huge) — Tests for block_store.py — BlockStore protocol and MarkdownBlockStore."""
- `test_block_store_snapshot.py` (~2193 tok, huge) — v3.2.0 §1.4 PR-3 — MarkdownBlockStore.snapshot / restore / diff tests.
- `test_block_store_write.py` (~3845 tok, huge) — v3.2.0 §1.4 PR-2 — MarkdownBlockStore.write_block + delete_block tests."""
- `test_block_types.py` (~437 tok, medium) — Tests for different block types in recall."""
- `test_bootstrap_corpus.py` (~1798 tok, huge) — Tests for bootstrap_corpus.py — backfill pipeline module."""
- `test_bootstrap_corpus_wiring.py` (~5453 tok, huge) — Wiring + quarantine proof for the ``mind-mem-bootstrap`` ingest door.
- `test_boundary_witness_cli_e2e.py` (~3954 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_boundary_witness.py` (~2442 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_broad_handler_seam_pin.py` (~1763 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_built_integrity.py` (~3240 tok, huge) — Source-bound controls for the wheel/sdist integrity release gate."""
- `test_calibration_fd_bound.py` (~908 tok, large) — The calibration connection cache must stay bounded under workspace churn.
- `test_calibration.py` (~3269 tok, huge) — Tests for calibration feedback loop.
- `test_calibration_window_determinism.py` (~1159 tok, large) — The calibration window boundary is UTC-anchored and pinnable.
- `test_captured_text_filter.py` (~1928 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_capture_governed_signals.py` (~3277 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_capture.py` (~2193 tok, huge) — Tests for capture.py — zero external deps (stdlib unittest)."""
- `test_capture_signal_id_store_collision.py` (~1826 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_category_distiller.py` (~2660 tok, huge) — Tests for category_distiller.py — CategoryDistiller class."""
- `test_category_pages.py` (~2217 tok, huge) — A category page holds the text of served blocks only: a delete cuts it at once, and a rebuild removes an empty page."""
- `test_causal_graph.py` (~1566 tok, huge) — Tests for mind-mem temporal causal graph (causal_graph.py)."""
- `test_causal_lm_import.py` (~596 tok, large)
- `test_causal_lm_loader.py` (~622 tok, large)
- `test_causal_walk_limits.py` (~1658 tok, huge) — The causal graph gives an answer of a bounded size that names each limit it met, and no withdrawn block."""
- `test_chain_recover_reason_screened.py` (~3213 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_chain_transaction_capability.py` (~1204 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_chain_truncation.py` (~5069 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_change_stream_backpressure.py` (~956 tok, large) — The change stream's backpressure counters, and the drain that gives
- `test_chat_computed_facts.py` (~671 tok, large) — chat_with_memory(computed_facts=True) puts code-computed dates/options in the prompt; off is byte-identical."""
- `test_chat_session_expansion.py` (~516 tok, large) — chat_with_memory(session_expansion_chars=N) answers from whole admitted sessions; 0 leaves it unchanged."""
- `test_chat_with_memory.py` (~7563 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_checks_read_what_an_op_writes.py` (~2470 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_check_version_gate.py` (~475 tok, medium) — Regression tests for the version-consistency gate.
- `test_check_version.py` (~271 tok, medium) — Tests for version consistency checker."""
- `test_check_workspace_backend.py` (~3293 tok, huge) — Backend-aware workspace validation — ``mcp.infra.workspace._check_workspace``.
- `test_chunk_text.py` (~231 tok, medium) — Tests for text chunking."""
- `test_ci_green_per_job_gate.py` (~4340 tok, huge) — The CI-green gate must read JOBS, not just the workflow run's conclusion.
- `test_cli_detector_refusal.py` (~1619 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_client_hooks_uninstall.py` (~1751 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_client_integrations.py` (~5587 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_cli_help_is_harmless.py` (~1922 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_cli_hint_correctness.py` (~1371 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_closure_root_order.py` (~391 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_closure_walk_values.py` (~770 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_codepoint_sanitize.py` (~3864 tok, huge) — Tests for invisible-Unicode ingest sanitization (security).
- `test_code_scanning_hardening.py` (~1132 tok, large) — Regression tests for the code-scanning findings closed together.
- `test_coding_schemas.py` (~1284 tok, large) — Tests for mind-mem coding-native memory schemas."""
- `test_cognitive_forget.py` (~2315 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_compaction.py` (~1905 tok, huge) — Tests for compaction.py — GC and archival engine."""
- `test_companion_baseline_attestation.py` (~5755 tok, huge) — A legacy recovery anchor may be bound forward, never blessed.
- `test_competitive_intel.py` (~1881 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_compiled_truth.py` (~4665 tok, huge) — Tests for mind-mem compiled truth pages (compiled_truth.py)."""
- `test_compliance_export_corpus_boundary.py` (~1606 tok, huge) — Export reads the configured corpus, including released ingestion records.
- `test_compliance_export.py` (~4108 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_compliance_provenance.py` (~3329 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_compliance_redaction.py` (~7158 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_compressors.py` (~2718 tok, huge) — Tests for compressors.py — real Compressor implementations.
- `test_concurrency_stress.py` (~4169 tok, huge) — Concurrency and performance stress tests for recall engine.
- `test_concurrent_integration.py` (~10951 tok, huge) — Integration tests for concurrent access and partial failure in mind-mem.
- `test_conditions_before_limit.py` (~3983 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_config_keys_have_readers.py` (~5175 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_config_loads_per_call.py` (~2195 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_config_number.py` (~366 tok, medium) — A number setting with a wrong value is named by its key, and the value stays on the server."""
- `test_config_read_door.py` (~2871 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_configured_backend_degraded_public.py` (~1593 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_config_value_replies.py` (~1816 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_config_wrong_types.py` (~1250 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_conflict_resolver_hash_mapping.py` (~320 tok, medium) — Audit trail must print the WINNER's hash next to Winner, not block_a's.
- `test_conflict_resolver_id_counter.py` (~744 tok, large) — Proposal ids must never be re-minted over ids already in the file.
- `test_conflict_resolver.py` (~2363 tok, huge) — Tests for conflict_resolver.py — zero external deps (stdlib unittest)."""
- `test_connection_manager_close_all_threads.py` (~1926 tok, huge) — Regression tests: close() must reach read connections in every thread.
- `test_connection_manager.py` (~2536 tok, huge) — Tests for ConnectionManager — SQLite connection pooling with read/write separation (#466)."""
- `test_connection_release_belief_and_v4_probes.py` (~2634 tok, huge) — Every SQLite connection these modules open is CLOSED, not just committed.
- `test_conn_manager_cache_is_bounded.py` (~847 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_consensus_vote.py` (~1137 tok, large) — v3.3.0 — quorum-based consensus voting on contradictions."""
- `test_consensus_vote_trust.py` (~441 tok, medium) — Regression tests: configured namespace trust actually reaches the tally.
- `test_consensus_vote_wiring.py` (~4142 tok, huge) — Restore-44 slice 5 — ``consensus_vote`` wired into ``conflict_resolver``.
- `test_consolidation_index_path.py` (~2113 tok, huge) — Regression: consolidation tools must read the index the product writes.
- `test_consolidation_maturity_gate.py` (~3750 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_consolidation_namespace_acl.py` (~1860 tok, huge) — Consolidation previews must use the caller's canonical admitted corpus."""
- `test_consolidation_supersede_window.py` (~773 tok, large) — plan_consolidation scans a bounded window of blocks (``ORDER BY id LIMIT``).
- `test_constants.py` (~1959 tok, huge) — Tests for recall constants module."""
- `test_content_addressed_landing.py` (~1116 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_content_lifecycle.py` (~3227 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_content_source_provenance.py` (~5230 tok, huge) — Tests for content-provenance tagging (roadmap T-001).
- `test_context_core.py` (~3175 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_context_pack.py` (~2584 tok, huge) — Tests for context_pack rules: adjacency, diversity, pronoun rescue."""
- `test_context_pack_scripts.py` (~673 tok, large) — Tests for context packing via scripts._recall_context."""
- `test_contradiction_changed_fact.py` (~1045 tok, large) — A changed fact (Tuesday -> Thursday) is flagged as a contradiction.
- `test_contradiction_detector.py` (~5871 tok, huge) — Tests for contradiction_detector.py — Contradiction detection at governance gate (#432).
- `test_contradiction_text_cost.py` (~710 tok, large) — The cost of comparing stored statements stays in line with their length.
- `test_cooccurrence_partner_order.py` (~435 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_core_export_wiring.py` (~4570 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_core_v140.py` (~2707 tok, huge) — Tests for v1.4.0 core hardening: issues #28, #30, #32, #34."""
- `test_corpora_of_the_working_directory.py` (~355 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_corpus_reader_pin.py` (~2730 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_corpus_reads.py` (~1376 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_correction_supersede_loop.py` (~3202 tok, huge) — A correction proposed through MCP never lands as a second active truth.
- `test_corroboration_lineage_predicates.py` (~878 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_corroboration_lineage.py` (~2455 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_cron_runner_config_fail_closed.py` (~1159 tok, large) — An unreadable toggle file must mean "run nothing", never "run everything".
- `test_cron_runner.py` (~4343 tok, huge) — Tests for cron_runner.py — periodic job orchestration, config loading, subprocess dispatch."""
- `test_cross_encoder_auto_enable.py` (~1801 tok, huge) — v3.3.0 Tier 2 #6 — cross-encoder rerank auto-enables on ambiguous queries.
- `test_cross_encoder_configured_model.py` (~631 tok, large) — The single-model cross-encoder honours ``cross_encoder.model`` / ``cross_encoder.device``.
- `test_cross_encoder_model_cache_key.py` (~1012 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_cross_encoder.py` (~1324 tok, large) — Tests for optional cross-encoder reranker."""
- `test_daemon.py` (~1895 tok, huge) — Tests for the v3.9 background daemon (`mm daemon`)."""
- `test_damaged_inputs.py` (~1971 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_data_frame_readers.py` (~1217 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_data_frame_spellings.py` (~579 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_data_key_missing_refuses.py` (~1367 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_date_bound_normalisation.py` (~1547 tok, huge) — Date bounds must mean the same thing whatever a Date field looks like.
- `test_date_score.py` (~174 tok, small) — Tests for date scoring function."""
- `test_decompose_query.py` (~223 tok, medium) — Tests for query decomposition."""
- `test_decrypt_file_audit_trail.py` (~1282 tok, large) — Regression test for the `decrypt_file` forensic audit trail
- `test_dedup.py` (~5676 tok, huge) — Tests for dedup.py -- 4-layer deduplication filter."""
- `test_dedup_vector.py` (~1087 tok, large) — Tests for vector-enhanced cosine dedup (Layer 2b)."""
- `test_delete_door_replies_whole.py` (~2857 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_delete_failure_reply.py` (~1969 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_delete_log_texts.py` (~1618 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_delete_receipt_fields.py` (~710 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_delete_scope_steps.py` (~1950 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_dependency_audit_closure.py` (~1464 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_deploy_compose.py` (~563 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_derivation_closure_doors.py` (~752 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_derivation_closure_examples.py` (~2891 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_derivation_closure_inputs.py` (~1026 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_derivation_closure.py` (~3703 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_derivation_corpora_examples.py` (~1742 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_derivation_corpora_inputs.py` (~869 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_derivation_corpora.py` (~777 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_derivation_corpora_shapes.py` (~917 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_derivation_producers.py` (~2216 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_derivation_sources_examples.py` (~2286 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_detection.py` (~326 tok, medium) — Tests for query detection module."""
- `test_detector_runtime_refusal.py` (~1068 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_dialogue_diversity.py` (~1519 tok, huge) — One conversation must not be able to occupy the whole answer.
- `test_doc_layout.py` (~4953 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_docs_claims.py` (~818 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_docs_name_code_defaults.py` (~1234 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_docs_reference_507.py` (~2268 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_doctor_cache_edges.py` (~5072 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_doctor_exit_status.py` (~1224 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_doctor_rebuild_cache_default_backend.py` (~893 tok, large) — ``mm doctor --rebuild-cache`` must not crash on the DEFAULT markdown backend.
- `test_doctor_rebuild_cache.py` (~4428 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_doctor_refused_dsn.py` (~3042 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_doctor_sends_no_write.py` (~2053 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_doctor_summary_links.py` (~901 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_documented_surfaces_exist.py` (~2129 tok, huge) — Documentation that names a symbol, a backend or an installable extra has
- `test_door_credential_bytes.py` (~1180 tok, large) — A credential that is not ASCII is a wrong credential on every door: refused, never an unhandled error."""
- `test_door_host_rule.py` (~1462 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_door_limits.py` (~1151 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_door_request_rules.py` (~2639 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_door_time_and_places.py` (~1972 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_door_walk.py` (~2584 tok, huge) — The door walk follows every indirection a tool uses to reach a staging or approval function.
- `test_downgrade_mitigation.py` (~1016 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_dream_cycle_backends.py` (~2824 tok, huge) — Backend-aware dream-cycle maintenance passes (audit bug 11).
- `test_dream_cycle_governed_entities.py` (~3249 tok, huge) — The dream cycle's auto-created entities are governed blocks (AUD-06).
- `test_dream_cycle.py` (~5649 tok, huge) — Tests for dream_cycle.py — autonomous memory enrichment passes."""
- `test_dream_cycle_store_error.py` (~641 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_dream_entity_id_claim.py` (~616 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_drift_detector_encrypted_backend.py` (~1531 tok, huge) — Drift detection over an ``encrypted`` block-store backend.
- `test_drift_detector.py` (~3914 tok, huge) — Tests for mind-mem semantic belief drift detection (drift_detector.py)."""
- `test_drift_findings_written_before_the_report.py` (~334 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_drift_pairs.py` (~1089 tok, large) — The drift scan of a large corpus ends in time, gives the same signals as a full comparison, and names its limits."""
- `test_dsn_redaction.py` (~575 tok, large) — Tests for DSN password redaction in the migrate-store receipt.
- `test_e3_apply_provenance_refusal.py` (~1692 tok, huge) — Public apply keeps provenance refusals structured and transactional."""
- `test_edge_cases.py` (~4078 tok, huge) — Edge-case and stress tests for mind-mem — block_parser, recall, and MCP server."""
- `test_edge_corroboration.py` (~3178 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_edge_grounded_answer.py` (~5219 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_edge_proposal_retry.py` (~1062 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_edge_reader_waits_for_a_writer.py` (~500 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_edge_table_lookalikes.py` (~618 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_edge_table_shapes.py` (~826 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_embedding_augmentation_probe.py` (~1703 tok, huge) — M1 — the embed-vs-store exposure, measured rather than assumed.
- `test_embed_fallback_error_provenance.py` (~880 tok, large) — Fallback diagnostics must preserve genuine loader and encoder failures."""
- `test_embed_last_resort_is_cache_only.py` (~1235 tok, large) — The last-resort embedding fallback must not perform an unbounded download.
- `test_encrypted_removal_rows.py` (~860 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_answers_without_store.py` (~810 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_blank_env.py` (~670 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_broad_handlers.py` (~703 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_cli_cwd_roots.py` (~1125 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_cli_door.py` (~2025 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_cli_placements.py` (~2472 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_entry_sweep.py` (~3896 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_good_run.py` (~2235 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_hybrid_guards.py` (~2063 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_late_refusal.py` (~808 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_network_decoy.py` (~2057 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_no_entry_guards.py` (~2221 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_no_store_verbs.py` (~2064 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_public_factories.py` (~3136 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_readers.py` (~3191 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_refuses_doors.py` (~4140 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_refuses.py` (~3067 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_refuses_scan.py` (~837 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_refuses_sites.py` (~2016 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_rest_body.py` (~819 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_rollback_lock.py` (~734 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_rows_direct.py` (~2959 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_shell_engine.py` (~1692 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_subcommand_registry.py` (~1027 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_unknown_backend.py` (~1390 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_watch_commands.py` (~2178 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_work_counts.py` (~1363 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_encrypted_start_wrong_key.py` (~1429 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_encryption.py` (~2848 tok, huge) — Tests for mind-mem encryption at rest."""
- `test_enrichment_output_enforcement.py` (~1489 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_entity_discovery_fields.py` (~1031 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_entity_discovery_store_rows.py` (~986 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_entity_facts_two_writers.py` (~841 tok, large) — Facts that several processes add to one entity at one time all stay."""
- `test_entity_ingest_admission_paths.py` (~1595 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_entity_ingest.py` (~4122 tok, huge) — Tests for the entity_ingest module — extraction, filtering, signal generation."""
- `test_entity_ingest_scan_sources.py` (~625 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_entity_merge_claim_race.py` (~1069 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_entity_merge_proposal_retry.py` (~510 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_entity_observations.py` (~1974 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_entity_prefetch.py` (~1674 tok, huge) — v3.3.0 Tier 3 #8 — entity-graph prefetch.
- `test_enums.py` (~534 tok, large) — Tests for centralised enums (mind_mem.enums)."""
- `test_erase_absence_is_proven.py` (~750 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_advice_parts.py` (~2565 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_already_tombstoned.py` (~986 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_class_and_bounds.py` (~2945 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_closure_filters.py` (~2184 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_closure_forms.py` (~1582 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_cost_count.py` (~1011 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_door_start.py` (~1312 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_edge_custody.py` (~2151 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_edge_direction.py` (~798 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_edge_door_scope.py` (~1018 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_edges_under_byte_paths.py` (~855 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_edges_under_uri_characters.py` (~541 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_edge_table_columns.py` (~515 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_expects_before_it_writes.py` (~1617 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_fail_closed.py` (~2171 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_failure_details.py` (~1965 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_inactive_rows.py` (~989 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_index_seams.py` (~1697 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_late_namespaced_copy.py` (~690 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_lineage_kinds_custody.py` (~926 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_log_and_allow_list.py` (~795 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_namespaced_corpora.py` (~2166 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_number_subject_removal_rows.py` (~780 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_on_an_encrypted_store.py` (~1275 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_partial_is_told.py` (~3419 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_parts_by_hand.py` (~1208 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_plan_absent_and_late.py` (~1037 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_plan_copy_checks.py` (~934 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_plan_current_directory.py` (~1187 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_plan_edge_id_texts.py` (~637 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_plan_edge_table_names.py` (~931 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_plan_empty_parts.py` (~761 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_plan_guards.py` (~876 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_plan_lookalike_sources.py` (~493 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_erase_plan_row_ids_named_like_relations.py` (~698 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_plan_schema_as_it_stands.py` (~1920 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_plan_shape.py` (~471 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_erase_plan_workspace_names.py` (~682 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_plan_workspace_path_text.py` (~514 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_primary_reads.py` (~757 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_reaches_derived_blocks.py` (~2523 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_read_back_every_corpus.py` (~1392 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_refusals_with_empty_names.py` (~789 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_refusal_texts.py` (~832 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_release_window_bounds.py` (~1043 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_replies_are_true.py` (~3131 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_replies_hold_no_path.py` (~2067 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_replies_of_a_clear.py` (~2043 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_scope_attribution.py` (~1095 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_state_corner_cases.py` (~838 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_state_details.py` (~2650 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_erase_state_orders.py` (~579 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_store_write_errors.py` (~1105 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_tombstone_gate_and_gaps.py` (~1259 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_tombstone_results.py` (~808 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_twin_and_canonical_copies.py` (~1382 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_erase_twin_files_across_corpora.py` (~400 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_error_codes.py` (~2394 tok, huge) — Tests for mind-mem Error Codes module."""
- `test_error_codes_wiring.py` (~823 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_error_paths.py` (~5924 tok, huge) — Error path and edge-case tests for mind-mem — malformed inputs, missing files, bad configs."""
- `test_event_fanout.py` (~1153 tok, large) — v4.0 prep — governance event fan-out."""
- `test_event_fanout_wiring.py` (~7068 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_event_id_filter.py` (~1925 tok, huge) — Unit tests for the event_id recall post-filter.
- `test_every_door_in_strict_mode.py` (~1374 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_every_serving_surface_attests.py` (~10902 tok, huge) — Every door proves what it served — not one of them.
- `test_evidence_bundle.py` (~1562 tok, huge) — v3.3.0 Tier 3 #7 — structured evidence bundle.
- `test_evidence_chain_fork_refusal.py` (~3127 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_evidence_chain_recovery.py` (~10916 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_evidence_forward_compat.py` (~2819 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_evidence_objects.py` (~4263 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_evidence_packer.py` (~5180 tok, huge) — Tests for the evidence packer module."""
- `test_excerpt.py` (~248 tok, medium) — Tests for excerpt generation."""
- `test_excerpt_scan_ends.py` (~438 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_expand_query_config_knob.py` (~2045 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_expand_query.py` (~265 tok, medium) — Tests for query expansion module."""
- `test_export_gguf_base_binding.py` (~1413 tok, large) — Offline controls for GGUF source selection and adapter/base binding."""
- `test_extraction_feedback_durability.py` (~1194 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_extraction_recall_gate.py` (~1749 tok, huge) — Read-path extraction gate + feedback anchoring + graph-edge ACL.
- `test_extractor.py` (~3387 tok, huge) — Tests for the regex NER-lite entity/fact extractor."""
- `test_extractor_windowed_scan.py` (~1782 tok, huge) — Regression tests for the windowed extract_facts scan (issue #530).
- `test_fact_card_context.py` (~1339 tok, large) — A fact card must stay SMALL. It must not become a copy of its parent.
- `test_fact_indexing.py` (~3305 tok, huge) — Tests for Feature 2 (fact card indexing) and Feature 4 (metadata-augmented embeddings)."""
- `test_fact_slots_context.py` (~10956 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_fact_slots_failclosed.py` (~4806 tok, huge) — # ruff: noqa: E501  (tables of natural-language test sentences)
- `test_failed_apply_keeps_later_writes.py` (~2588 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_failed_apply_keeps_other_writers.py` (~2996 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_failed_apply_sweeps.py` (~2138 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_failed_apply_window_doors.py` (~2039 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_fastapi_telemetry_compat.py` (~774 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_feature_gate.py` (~7614 tok, huge) — Tests for FeatureGate — the shared config-resolver for retrieval features."""
- `test_federation_connect.py` (~3816 tok, huge) — ``mind-mem-connect`` — the join, and the three ways a join can go wrong.
- `test_federation_lww_vclock_convergence.py` (~1699 tok, huge) — LAST_WRITER_WINS must converge the version vector, not just the log.
- `test_federation_peer_allowlist.py` (~1679 tok, huge) — Regression tests for MIND_MEM_FED_PEERS operator-side peer allowlist
- `test_federation_resolve_race.py` (~553 tok, large) — resolve_conflict must NOT run vclock upserts when its UPDATE was a no-op.
- `test_feedback_credit.py` (~1375 tok, large) — Regression gate for Group I per-hit feedback-quality credit (Stage 3.1).
- `test_feedback_success_bench.py` (~1129 tok, large) — Regression gate for benchmarks/feedback_success_bench.py (Group I item 3).
- `test_fetch_test_model.py` (~389 tok, medium) — The CI model fetch pins one revision and caches it under the path the CI action names."""
- `test_field_audit.py` (~1399 tok, large) — Tests for mind-mem per-field mutation audit (field_audit.py)."""
- `test_field_extraction.py` (~201 tok, medium) — Tests for field token extraction."""
- `test_field_value_escape.py` (~4060 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_filelock_exited_owner.py` (~1279 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_filelock.py` (~7548 tok, huge) — Tests for filelock.py — cross-platform advisory locking."""
- `test_filelock_stress.py` (~1196 tok, large) — Stress tests for mind-mem file locking under contention."""
- `test_file_share.py` (~3403 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_file_share_reads.py` (~2876 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_file_share_state_files.py` (~3830 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_file_stamp.py` (~1140 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_filtered_search_has_no_caps.py` (~645 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_finding_counts_and_partial_deletes.py` (~333 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_find_similar_filters_before_limit.py` (~908 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_first_start_folders.py` (~1187 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_flag_composition.py` (~6718 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_flag_registry.py` (~8442 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_flushed_writes.py` (~1628 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_frames_disclosure.py` (~3138 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_front_matter_time.py` (~457 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_fts5_bm25_weights.py` (~391 tok, medium) — bm25() weights must align 1:1 with the indexed blocks_fts columns.
- `test_fts_fallback.py` (~4498 tok, huge) — Tests for FTS fallback behavior, recall envelope structure, block size cap,
- `test_gate_checks_run_under_the_lock.py` (~2118 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_gov1_expansion_admission.py` (~2058 tok, huge) — Workspace-bound admission controls for graph and KG result splicing."""
- `test_governance_bench.py` (~815 tok, large) — Tests for mind-mem governance benchmark suite."""
- `test_governance_concurrency.py` (~1368 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_governance_provenance_gate.py` (~1314 tok, large) — Governance receipt scopes enforce the workspace provenance policy."""
- `test_governance_raft.py` (~1398 tok, large) — v4.0 prep — Raft-style consensus wrapper for governance writes."""
- `test_governance_receipt_ts_anchor.py` (~531 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_governance_scan_backends.py` (~2830 tok, huge) — Backend-aware governance ``scan`` — audit bugs #3 / #10.
- `test_governed_artifact_writes.py` (~7547 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_decision_id_claim.py` (~1917 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_delete_clear_enumeration.py` (~4276 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_delete_compaction.py` (~5802 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_delete_forward_compat.py` (~3018 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_delete_http.py` (~9941 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_delete_mcp_tool.py` (~6361 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_delete_stores.py` (~8613 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_delete_unmapped_prefix.py` (~2991 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_detector_writes.py` (~5355 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_edge_scope.py` (~3361 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_restore_seam.py` (~5686 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_session_summary_ids.py` (~669 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_governed_signal_and_edge.py` (~9882 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_summary_errors_reach_caller.py` (~2044 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_write_concurrency.py` (~1971 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_write_id_claim_race.py` (~1738 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_write_is_screened.py` (~1250 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_governed_write_paths.py` (~10628 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_governed_write_restart_and_migration.py` (~1325 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_granularity_align_discriminators.py` (~762 tok, large) — A merge is never proposed between memories that differ in who, when or time zone.
- `test_granularity_align.py` (~3318 tok, huge) — Tests for granularity_align — named merge operation (Group H, v4.0.x).
- `test_granularity_align_wiring.py` (~6932 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_graph_backfill_backends.py` (~1526 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_graph_backfill_postgres.py` (~2173 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_graph_boost.py` (~6077 tok, huge) — Tests for graph boost, context packing, config validation, and block cap.
- `test_graph_boost_recall.py` (~315 tok, medium) — Tests for graph_boost recall parameter."""
- `test_graph_ingest.py` (~3865 tok, huge) — Corpus → typed knowledge-graph wiring (extraction → HITL signal → apply).
- `test_graph_recall.py` (~1498 tok, large) — v3.3.0 Tier 1 #2 — multi-hop graph traversal on recall results.
- `test_graph_schema_versioning.py` (~5941 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_graph_self_approval.py` (~1777 tok, huge) — Separation of duties on the graph doors: a proposer never approves its own proposal.
- `test_graph_shows_served_sources.py` (~3669 tok, huge) — An edge of the knowledge graph is shown while the block it came from is served, at each door that shows edges."""
- `test_graph_sources_postgres.py` (~814 tok, large) — The graph over a PostgreSQL store: a deleted block shows no text of its proposal, and a row without a source file is rea
- `test_grid_search.py` (~1199 tok, large) — Tests for benchmarks/grid_search.py — grid generation and utility functions."""
- `test_group_h_robustness.py` (~7118 tok, huge) — Robustness tests for Group-H modules: edge-cases, error-paths, boundary values.
- `test_group_s_corroboration_breadth.py` (~7064 tok, huge) — Group S — cross-project corroboration as a maturity component.
- `test_grpc_server.py` (~2259 tok, huge) — v4.0 prep — gRPC wire protocol (tests for the grpcio-free handlers)."""
- `test_guardrail_blocks.py` (~10748 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_guardrail_status_and_sources.py` (~1989 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_guardrail_surface_never_grows.py` (~1279 tok, large) — Guardrail surfacing must never return more hits than it was given.
- `test_hash_chain_v2.py` (~6315 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_health_embedding_coverage.py` (~3068 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_healthy_workspaces_start.py` (~2313 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_hidden_text_is_shown_and_refused.py` (~1215 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_honest_uses_beside_the_repairs.py` (~1324 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_hook_installer_client_roundtrip.py` (~2367 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_hook_installer_client_sources.py` (~1085 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_hook_installer_force_preserves_siblings.py` (~703 tok, large) — Regression test for the --force clobber bug in hook_installer."""
- `test_hook_installer_mcp_force_preserves_siblings.py` (~1561 tok, huge) — Regression test: install_mcp_config(force=True) must merge, not clobber.
- `test_hook_installer_registry.py` (~5352 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_host_paths_of_network_callers.py` (~1630 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_http_admin_routes_need_admin.py` (~886 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_http_auth_fail_closed.py` (~1884 tok, huge) — v3.7.0 H4: HTTP / REST auth must fail CLOSED by default.
- `test_http_auth_optin_not_honoured_when_auth_configured.py` (~1049 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_http_memories_etag.py` (~380 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_http_read_admission.py` (~10631 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_http_token_read_scope.py` (~1424 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_http_transport_audit_headers.py` (~6710 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_http_transport.py` (~6127 tok, huge) — Tests for the v3.9 HTTP transport adapter.
- `test_hybrid_degraded_marker.py` (~4151 tok, huge) — Tests for the in-band recall degradation marker (Task 2).
- `test_hybrid_expansion_reentrancy.py` (~4145 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_hybrid_recall_fusion_noise.py` (~2099 tok, huge) — Regression gate for the hybrid-recall NOISE bug (empty BM25 arm → 1/(k+1) floor).
- `test_hybrid_recall.py` (~3107 tok, huge) — Tests for hybrid_recall.py -- HybridBackend + RRF fusion."""
- `test_hybrid_search.py` (~832 tok, large) — Tests for hybrid search functionality."""
- `test_identity_seam_is_transport_neutral.py` (~5628 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_id_space_exhaustion.py` (~632 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_image_has_package_files.py` (~396 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_importers_field_injection.py` (~1609 tok, huge) — Regression gate: dump content cannot forge a second block field.
- `test_importers_notes.py` (~9087 tok, huge) — Tests for the note-tree and transcript importers.
- `test_importers.py` (~5662 tok, huge) — Tests for the roadmap Group G migration importers (file-based subset).
- `test_importers_qdrant.py` (~3597 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_importers_quarantine.py` (~6695 tok, huge) — Acceptance gate for import quarantine (``mind_mem.importers.quarantine``).
- `test_import_record_after_a_stop.py` (~2040 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_import_stays_inside.py` (~1419 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_inbox_archive_and_retry.py` (~960 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_inbox_create_lock.py` (~698 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_inbox_id_collision.py` (~1273 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_inbox.py` (~2729 tok, huge) — Tests for the v3.9 inbox folder ingestion."""
- `test_index_cell_of_a_released_tombstone.py` (~1492 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_index_counts_with_releases.py` (~684 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_index_crossing_write_door_probe.py` (~2127 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_indexed_filter_metadata.py` (~2109 tok, huge) — Real SQLite/public-path coverage for compound recall filters."""
- `test_indexed_namespace_acl.py` (~3227 tok, huge) — Namespace ACLs must guard indexed recall before any result processing."""
- `test_indexed_source_admission.py` (~1124 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_indexed_source_hash_admission.py` (~636 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_indexed_source_status_overlay.py` (~471 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_indexed_validity_topk.py` (~2073 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_index_list_status.py` (~2764 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_index_release_admission.py` (~1089 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_index_release_of_a_container_status.py` (~804 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_index_repair_advice.py` (~1941 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_index_rows_active_only.py` (~593 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_index_serves_no_empty_id.py` (~838 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_index_stats_b1.py` (~523 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_index_status_of_an_earlier_index.py` (~301 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_index_table_writers.py` (~1109 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_ingest_door_rules.py` (~1686 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_ingestion_pipeline_wiring.py` (~6491 tok, huge) — The webhook ingest door — wiring proof for `mm ingest-serve` (5.0.1).
- `test_ingest_log_two_consumers.py` (~944 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_ingest_signal_shapes.py` (~616 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_ingest_tiers.py` (~4614 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_init_workspace_postgres.py` (~1650 tok, huge) — Postgres regression tests for ``init_workspace`` (audit bug #8).
- `test_init_workspace.py` (~4105 tok, huge) — Tests for init_workspace — config validation and workspace scaffolding."""
- `test_inject_frame_fields.py` (~1190 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_injection_framing_e2e.py` (~4940 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_installed_program_in_client_config.py` (~797 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_install_force_keeps_user_text.py` (~2067 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_install_keeps_neighbouring_settings.py` (~2839 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_install_prints_own_entry.py` (~1284 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_install_script.py` (~994 tok, large) — # pip --user honours PYTHONUSERBASE on every platform; without it a
- `test_install_script_writes.py` (~1798 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_install_unparseable_configs.py` (~2534 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_install_workspace_links.py` (~1630 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_integration.py` (~1386 tok, large) — Integration test: full mind-mem lifecycle init → capture → scan → recall."""
- `test_integrity_manifest_refusals.py` (~1688 tok, huge) — An absent, incomplete or substituted manifest cannot satisfy strict mode."""
- `test_intel_findings_fields.py` (~2393 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_intel_findings_inputs.py` (~1065 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_intel_scan_admission.py` (~1751 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_intel_scan.py` (~5959 tok, huge) — Tests for intel_scan.py — contradiction detection, drift analysis, impact graph."""
- `test_intent_classify.py` (~328 tok, medium) — Tests for intent classification."""
- `test_intent_router_adaptive.py` (~3622 tok, huge) — Tests for adaptive intent routing (#470).
- `test_intent_router.py` (~1176 tok, large) — Tests for 9-type intent router."""
- `test_interaction_signals.py` (~3549 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_issue_139_140_recall_infra.py` (~3173 tok, huge) — Regression tests for recall-infra issues #139 and #140.
- `test_issue_526_acl_fail_closed.py` (~682 tok, large) — Regression for issue #526: ACL `_get_request_scope` must fail-closed.
- `test_issue_527_three_way_merge_vclock.py` (~1469 tok, large) — Regression for issue #527: THREE_WAY_MERGE must bump the vclock.
- `test_issue_529_federation_client_hardening.py` (~1202 tok, large) — Regression for issue #529: FederationClient hardening.
- `test_iter_active_blocks.py` (~2267 tok, huge) — Backend-aware active-block enumeration — ``storage.iter_active_blocks``.
- `test_iter_blocks_encrypted_backend.py` (~1774 tok, huge) — Backend-aware enumeration on the ``encrypted`` block-store backend.
- `test_k3_edge_chat.py` (~4582 tok, huge) — Production-caller controls for the optional K3 graph/chat bridge.
- `test_kalman_belief.py` (~3728 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_key_issuer_approval.py` (~1753 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_key_rotation.py` (~4047 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_key_rotation_stops.py` (~2001 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_kg_fusion.py` (~2013 tok, huge) — Typed-knowledge-graph fusion into recall (opt-in, default OFF).
- `test_knowledge_graph.py` (~3904 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_knowledge_graph_workspace_path.py` (~541 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_landed_text_is_verified.py` (~3277 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_late_refusal_recorded.py` (~2770 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_ledger_hierarchy.py` (~8001 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_ledger_path_identity.py` (~3260 tok, huge) — Regression controls for ledger refusal across path aliases."""
- `test_legacy_restore_symlink_confinement.py` (~1152 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_lifecycle_evidence.py` (~5244 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_lifecycle_filter.py` (~1796 tok, huge) — Unit tests for the optional lifecycle block field and recall filter.
- `test_lifecycle_receipts_after_a_stop.py` (~2247 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_limits_count_new_items.py` (~1822 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_lineage_edge_reads.py` (~1274 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_lineage_edge_weight.py` (~490 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_lineage_kinds.py` (~1790 tok, huge) — Every explicit lineage kind of a block pair is kept, so ``derived_from`` is never lost.
- `test_lineage_oracle.py` (~1083 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_lineage_staleness.py` (~2990 tok, huge) — End-to-end tests for the v3.12 lineage→staleness wiring (Theme C).
- `test_lint_autofix.py` (~5002 tok, huge) — Tests for the lint -> repair-proposal path (mind_mem.lint / lint_autofix).
- `test_lint_wiring.py` (~4397 tok, huge) — ``lint`` is actually reachable — from ``mm lint`` and from the MCP surface.
- `test_live_status_map_values.py` (~852 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_llama_cpp_provider_contract.py` (~1294 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_llm_extractor_gate.py` (~2248 tok, huge) — Backend wiring — :func:`mind_mem.llm_extractor._gate_check_local`.
- `test_llm_extractor.py` (~1842 tok, huge) — Tests for the optional LLM entity/fact extractor module."""
- `test_llm_noise_profile.py` (~2359 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_llm_noise_profile_wiring.py` (~7834 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_lock_owner.py` (~1415 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_locomo_bench_ingest.py` (~542 tok, large) — LoCoMo benchmark ingestion: shared-image descriptions are part of a turn; evidence budget scales with top_k."""
- `test_locomo_suite.py` (~2743 tok, huge) — Tests for the LoCoMo recall harness (self-asserting adapters).
- `test_longmemeval_full_run.py` (~1696 tok, huge) — The full-run driver must score the same pool the canonical harness does.
- `test_m2_custom_namespace_direct_get.py` (~2256 tok, huge) — M2: direct reads and recall for explicitly declared custom roots."""
- `test_m2_m3_namespace_contract.py` (~3272 tok, huge) — Source-bound M2/M3 namespace reachability and floor controls."""
- `test_m4_closed_set_slots.py` (~5921 tok, huge) — M4 closed-set slots: declaration, staging, and governed supersession."""
- `test_m5_enforcement_boundaries.py` (~2959 tok, huge) — M5 output enforcement controls for summaries and evidence scope."""
- `test_m5_semantic_capability.py` (~1551 tok, huge) — M5 semantic-verification capability boundary controls."""
- `test_maintenance_migrate.py` (~741 tok, large) — v3.2.0 §2.2 — tests for maintenance/ subdivision migration."""
- `test_maintenance_migrate_wiring.py` (~3998 tok, huge) — ``maintenance_migrate`` is actually reachable — from apply and from ``mm``.
- `test_maintenance_scripts_ship.py` (~1434 tok, large) — Every maintenance script listed must actually reach an install.
- `test_make_typecheck_gate.py` (~1661 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_markdown_store_construction_pin.py` (~1816 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_markdown_update_delete_readback.py` (~1427 tok, large) — Read-after-write for update and delete on the Markdown store.
- `test_marks_follow_the_read_scope.py` (~589 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_mcp_agent_inject.py` (~5423 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_mcp_anchor_tools.py` (~2280 tok, huge) — The external-anchor tools wired onto the audit family in 5.0.0.
- `test_mcp_arch_mind_tools.py` (~2350 tok, huge) — Tests for the arch-mind MCP tool wrapper.
- `test_mcp_audit_verify_chain.py` (~2980 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_mcp_auth_snapshot.py` (~1597 tok, huge) — Request authentication is resolved once at the observed MCP boundary."""
- `test_mcp_compiled_truth_add_evidence.py` (~3841 tok, huge) — The one compiled-truth tool that WRITES, and the only one nothing tested.
- `test_mcp_compiled_truth_contradictions.py` (~4716 tok, huge) — ``compiled_truth_contradictions`` — the detective half of the truth pages.
- `test_mcp_compiled_truth_load.py` (~4715 tok, huge) — The compiled-truth read tool -- registered since v3.2.0, never tested.
- `test_mcp_content_lifecycle.py` (~3892 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_mcp_data_note.py` (~620 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_mcp_db_error_backstop.py` (~1717 tok, huge) — The MCP tool decorator must not let a backend DB error crash the server.
- `test_mcp_delete_reply_table.py` (~2471 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_mcp_entity_merge.py` (~4798 tok, huge) — Governed RA.4 entity equivalence controls.
- `test_mcp_exception_text_registry.py` (~3388 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_mcp_export_corpus_boundary.py` (~936 tok, large) — MCP export must use the same configured, admitted corpus as other exports.
- `test_mcp_failure_replies.py` (~4252 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_mcp_graph_hitl.py` (~1868 tok, huge) — MCP-surface tests for the HITL typed-edge flow + provenance (v4.4.0 Finding 1)
- `test_mcp_http_gate_matches_enforcement.py` (~2884 tok, huge) — The MCP HTTP startup gate must agree with what actually enforces auth.
- `test_mcp_integration.py` (~5673 tok, huge) — MCP transport and auth integration tests (#474).
- `test_mcp_list_cores.py` (~3526 tok, huge) — ``list_cores`` — the read side of the ``.mmcore`` lifecycle, previously unpinned.
- `test_mcp_list_evidence.py` (~4578 tok, huge) — ``list_evidence`` — the audit family's only *reader* of the evidence chain.
- `test_mcp_namespace_direct_get.py` (~4909 tok, huge) — Namespace-selected MCP direct reads remain ACL- and admission-bound."""
- `test_mcp_ontology_load.py` (~4738 tok, huge) — ``ontology_load`` -- the MCP door onto the OWL-lite schema layer.
- `test_mcp_ontology_validate.py` (~4891 tok, huge) — ``ontology_validate`` — the MCP tool, as distinct from the ontology library.
- `test_mcp_pipeline.py` (~1495 tok, large) — Tests for the v3.9.0 pipeline-hash MCP tools."""
- `test_mcp_product_version.py` (~285 tok, medium) — The MCP handshake identifies the product, not its framework dependency."""
- `test_mcp_quality_preview_matches_enforcement.py` (~1206 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_mcp_reply_edge.py` (~4591 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_mcp_server.py` (~5336 tok, huge) — Tests for mcp_server.py — tests the MCP server resources and tool logic.
- `test_mcp_thread_leak.py` (~3511 tok, huge) — Regression tests for the MCP-server thread leak (2026-07-04).
- `test_mcp_tools_model.py` (~3142 tok, huge) — Tests for ``mind_mem.mcp.tools.model`` — MCP wrappers for audit / sign / verify."""
- `test_mcp_tools.py` (~277 tok, medium) — Tests for MCP server tool definitions."""
- `test_mcp_tool_surface_v3_2.py` (~2006 tok, huge) — v3.2.0 — consolidated MCP public dispatcher tests."""
- `test_mcp_traverse_graph.py` (~5735 tok, huge) — ``traverse_graph`` — the causal-graph tool that nothing tested.
- `test_mcp_unload_core.py` (~3434 tok, huge) — ``unload_core`` — the MCP tool that had no test anywhere.
- `test_mcp_v140.py` (~6017 tok, huge) — Tests for MCP v1.4.0 features — issues #29, #31, #35, #36.
- `test_mcp_walkthrough_persona.py` (~2313 tok, huge) — Tests for the v3.9.0 MCP walkthrough + persona wrapper tools."""
- `test_measured.py` (~423 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_medlow_batch12_regressions.py` (~3396 tok, huge) — Regression tests for the batch-12 medium/low audit findings.
- `test_memory_ab_analysis.py` (~2566 tok, huge) — Reps reduction, context poisoning, and disclosure — checked on known inputs.
- `test_memory_ab_harness.py` (~6947 tok, huge) — The A/B harness's own guarantees, tested rather than asserted in prose.
- `test_memory_ab_placebo.py` (~1051 tok, large) — The placebo arm must be a fair match, or it is a second memory arm.
- `test_memory_ab_report.py` (~4309 tok, huge) — Pooling stratum artifacts into one delta -- and refusing to pool dishonestly.
- `test_memory_index.py` (~3017 tok, huge) — Tests for the auto-generated hierarchical index (Group C).
- `test_memory_ops_backend_parity.py` (~2462 tok, huge) — ``delete_memory_item`` and ``memory_health`` on a non-Markdown backend.
- `test_memory_ops_postgres_backend.py` (~3255 tok, huge) — Backend-aware memory_ops tools — Postgres parity (audit bug 5).
- `test_memory_practical_e2e.py` (~2401 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_memory_tiers.py` (~3479 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_merkle_tree.py` (~3837 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_mic_map_accel.py` (~1848 tok, huge) — Regression tests for the optional Cython accelerator at
- `test_mic_map_adversarial.py` (~3419 tok, huge) — Adversarial corpus for ``mind_mem.mic_map`` parsers.
- `test_mic_map_bench.py` (~5333 tok, huge) — pytest-benchmark suite for ``mind_mem.mic_map``.
- `test_mic_map_cli.py` (~1659 tok, huge) — Integration tests for the ``mm mic`` CLI subcommand.
- `test_mic_map_fuzz.py` (~2471 tok, huge) — Property-based fuzz tests for ``mind_mem.mic_map``.
- `test_mic_map_mcp.py` (~1812 tok, huge) — Integration tests for the MIC/MAP MCP tools (``mic_convert_tool``,
- `test_mic_map.py` (~3230 tok, huge) — Tests for ``mind_mem.mic_map`` — STARGA mic@2 / mic-b serialization.
- `test_mic_map_stream.py` (~2770 tok, huge) — Streaming-parser tests for ``mind_mem.mic_map.parse_micb_stream``.
- `test_mic_map_type_table_cost.py` (~486 tok, medium) — The mic@2 type table is read in linear time and has the limit of the binary form.
- `test_migrate_store_compares_lists.py` (~889 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_migrate_store_no_replace.py` (~814 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_mind_ffi.py` (~1147 tok, large) — Tests for MIND FFI module."""
- `test_mind_kernels_v3_3.py` (~998 tok, large) — Kernel-loading tests for v3.3.0 features.
- `test_mind_kernels_wiring.py` (~5671 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_mined_files_and_dangling_references.py` (~763 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_ml_dsa_vectors.py` (~750 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_mm_cli_audit_pinned_tilde.py` (~1077 tok, large) — ``mm audit-pinned`` must resolve a ``~`` config path before deriving the
- `test_mm_cli_bind_arms_the_gate.py` (~4579 tok, huge) — ``mm bind`` — the missing command that arms GovernanceGate step 1.
- `test_mm_cli_chain_recover.py` (~2196 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_mm_cli_config_set.py` (~3637 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_mm_cli_debug.py` (~3352 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_mm_cli_keyfile_perms.py` (~1426 tok, large) — ``mm sign-model --generate-key`` and the private key file it writes.
- `test_mm_cli_receipt_envelopes.py` (~1904 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_mm_doctor_postgres_hint.py` (~1635 tok, huge) — Regression test: mm doctor must emit a clear hint when backend=postgres
- `test_model_audit.py` (~3557 tok, huge) — Tests for ``mind_mem.model_audit`` — checkpoint static-security audit.
- `test_model_audit_unreadable_files.py` (~1411 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_model_card_training_metrics.py` (~364 tok, medium) — Model cards must not replace missing run evidence with invented metrics."""
- `test_model_gate.py` (~3410 tok, huge) — Tests for ``mind_mem.model_gate`` — load-gate registry."""
- `test_model_ledger_writers.py` (~994 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_model_loader_arguments.py` (~1157 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_model_manifest_entries.py` (~3237 tok, huge) — What the manifest walk refuses: entries that are not files, and names a manifest line cannot hold.
- `test_model_pin.py` (~961 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_model_project_backend.py` (~1706 tok, huge) — Regression tests for the model-project backend (roadmap v4.0.15).
- `test_model_provenance.py` (~2391 tok, huge) — Tests for ``mind_mem.model_provenance`` — base_model allowlist."""
- `test_model_revert_reason_screened.py` (~1831 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_model_signature_properties.py` (~2184 tok, huge) — What a changed, swapped, cut or doubled byte does to a signed checkpoint: never a pass, never a traceback."""
- `test_model_signing.py` (~2364 tok, huge) — ``mind_mem.model_signing``: the manifest, both signatures and the verify order."""
- `test_model_signing_refusals.py` (~3807 tok, huge) — What the signing doors refuse: a private key in the checkpoint, a key that nobody pinned, a file swapped under a check."
- `test_module_spawn_names.py` (~726 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_module_spawn_pin_controls.py` (~2337 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_module_spawn_pin.py` (~4609 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_module_spawn.py` (~2992 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_modules_put_back.py` (~212 tok, medium) — A test that replaces a module of the package puts it back: a later import would make a second copy of it."""
- `test_mrs_wiring.py` (~6750 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_multi_file_recall.py` (~329 tok, medium) — Tests for recall across multiple files."""
- `test_multiline_value_doors.py` (~1898 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_multiline_value_round_trip.py` (~1791 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_multi_modal_wiring.py` (~8022 tok, huge) — ``multi_modal`` is actually reachable — and the door it opens quarantines.
- `test_named_approver.py` (~2223 tok, huge) — An approval needs a named approver.
- `test_namespace_corpus_kinds_of_the_working_directory.py` (~790 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_namespace_reachability.py` (~2646 tok, huge) — M2: namespace direct-get versus production recall reachability.
- `test_namespace_read_guards.py` (~2522 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_namespaces.py` (~5908 tok, huge) — Tests for namespaces.py — zero external deps (stdlib unittest)."""
- `test_names_with_numbers_and_scripts.py` (~2136 tok, huge) — A number and a single letter tell two things apart, in every script; a text that says the same thing twice stays one."""
- `test_native_c_abi.py` (~2252 tok, huge) — Required, opt-in ABI gate for the checked-in C kernel reference.
- `test_native_categories.py` (~901 tok, large) — The native library and the Python path give the same categories, and an incomplete library is not used."""
- `test_native_code.py` (~1008 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_network_audit_headers.py` (~5769 tok, huge) — Audit headers propagate end-to-end — roadmap v4.0.0 Group D (RM-2291).
- `test_network_cert_pinning.py` (~5212 tok, huge) — Certificate pinning is opt-in, and when it is on it refuses — RM-2290 / RM-2382.
- `test_network_guard.py` (~2088 tok, huge) — The default test run fails a test that opens a connection to an address that is not local, and names it.
- `test_network_tls_floor.py` (~3100 tok, huge) — The TLS 1.3 floor holds by construction — roadmap v4.0.0 Group D (RM-2290).
- `test_niah.py` (~5014 tok, huge) — Needle In A Haystack (NIAH) benchmark for mind-mem recall.
- `test_no_prior_art_attribution_repo_wide.py` (~2859 tok, huge) — No prior-art identifier may appear in a tracked file, anywhere in the repository.
- `test_no_silent_success_paths.py` (~3880 tok, huge) — Regressions for paths that used to report success while doing the wrong thing.
- `test_no_vacuous_skips.py` (~7106 tok, huge) — A skipped test reads as a pass — so the skip surface itself needs a gate.
- `test_novel_term_gate.py` (~2246 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_observability.py` (~791 tok, large) — Tests for observability.py — structured logging and metrics."""
- `test_observation_axis.py` (~3330 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_observation_compress.py` (~2793 tok, huge) — Tests for observation_compress module.
- `test_oidc_admin_enforcement.py` (~1830 tok, huge) — v3.2.1 — OIDC JWTs must pass through ``_require_admin`` checks.
- `test_oidc_auth.py` (~3323 tok, huge) — Tests for OIDCProvider / OIDCConfig in src/mind_mem/api/auth.py."""
- `test_oidc_key_discovery_and_audience.py` (~2358 tok, huge) — Regression tests: where the signing keys come from, and who a token is for.
- `test_oidc_pyjwt_security.py` (~2178 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_okf_bundle_round_trip_fidelity.py` (~1605 tok, huge) — An OKF bundle must survive its own writer, and a dropped concept must be loud.
- `test_okf_export.py` (~3745 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_ollama_host_resolver.py` (~2790 tok, huge) — Tests for the shared ollama base-URL resolver (v4.3.1).
- `test_one_corpus_definition.py` (~9593 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_one_credential_one_principal.py` (~3774 tok, huge) — One credential is one approval identity on every transport.
- `test_one_dsn_doors.py` (~2258 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_one_token_set.py` (~2774 tok, huge) — One active token set: a token that one door retired opens none of them.
- `test_online_trainer_wiring.py` (~8382 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_ontology_predicate_constraints.py` (~2358 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_ontology.py` (~2306 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_ontology_spec.py` (~1387 tok, large) — An ontology with a wrong form is refused with its place, and the active one stays."""
- `test_openclaw_hook.py` (~2330 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_opencode_install.py` (~2947 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_operator_rollback_integrity.py` (~2151 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_operator_rollback_window.py` (~1301 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_operator_text.py` (~5278 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_optional_requirements_lock.py` (~561 tok, large) — Checks for the reproducible optional dependency lock."""
- `test_other_doors_of_the_same_rules.py` (~1707 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_outbound_local_address.py` (~2834 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_outbound_redirects.py` (~2254 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_outcome_attribution_bounds.py` (~3468 tok, huge) — Abuse bounds for outcome attribution — one reporter, one vote.
- `test_outcome_attribution.py` (~4175 tok, huge) — Regression gate for outcome attribution — did the memory actually help?
- `test_outcome_distinct_actors.py` (~1557 tok, huge) — Outcome corroboration counts distinct reporters, not report rows.
- `test_outcome_sidecars_after_a_stop.py` (~1238 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_outcome_verified_actors.py` (~2687 tok, huge) — Corroboration counts VERIFIED actors: an actor the transport did not bind is the one anonymous actor.
- `test_package_imports_exist.py` (~622 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_paired_scorecard_gate.py` (~6609 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_payload_admission.py` (~5425 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_pending_uploads.py` (~1221 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_personas.py` (~1336 tok, large) — Tests for the v3.9 persona-aware recall projection."""
- `test_pg_block_store_ping.py` (~738 tok, large) — Tests for ``PostgresBlockStore.ping()`` — active backend health probe.
- `test_pg_delete_journal_required.py` (~746 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_pg_deletion_journal.py` (~1138 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_pg_pool_autocommit_isolation.py` (~3304 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_pg_pool_guard.py` (~1415 tok, large) — Per-test Postgres schemas must not leave pools, threads or connections behind.
- `test_pg_restore_file_path.py` (~1186 tok, large) — restore() must preserve each block's file_path (routing metadata).
- `test_pickle_scan.py` (~3477 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_pipeline_hash.py` (~3381 tok, huge) — Tests for v3.9 hash-of-code pipeline invalidation."""
- `test_plan_on_a_bare_thread.py` (~627 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_plan_reads_on_two_threads.py` (~865 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_pod_host_key.py` (~885 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_policy_in_every_state.py` (~2480 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_postgres_active_admission.py` (~6732 tok, huge) — R2-06 — on Postgres, ``blocks.active`` must mean what admission means.
- `test_postgres_block_store.py` (~9007 tok, huge) — v3.2.0 §1.4 PR-5 — PostgresBlockStore integration tests.
- `test_postgres_partial_import.py` (~992 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_postgres_pool_shutdown.py` (~1472 tok, large) — Regression coverage for process-wide Postgres pool shutdown."""
- `test_postgres_replica_read_after_write_live.py` (~4188 tok, huge) — Read-after-write on a real Postgres primary and streaming replica, with the replica held behind.
- `test_postgres_replica_routing.py` (~2241 tok, huge) — v3.2.0 — tests for read-replica routing in ReplicatedPostgresBlockStore."""
- `test_postgres_text_search_status.py` (~756 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_post_train_chain_receipts.py` (~824 tok, large) — Regression controls for the post-training receipt comparison shell path."""
- `test_prefetch_context.py` (~1496 tok, large) — Tests for prefetch_context() in recall.py."""
- `test_prefix_cache.py` (~3140 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_pre_push_hook_published_commits.py` (~938 tok, large) — # Copyright (c) 2026 STARGA, Inc. All rights reserved.
- `test_private_files_pin.py` (~1368 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_prompts_frame_store_text.py` (~2153 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_proposal_field_screening.py` (~1229 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_proposal_fingerprint_and_shown_digest.py` (~1747 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_proposal_ids_over_all_files.py` (~1565 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_proposal_names_the_party.py` (~2327 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_proposal_rewrite_bounds.py` (~2175 tok, huge) — The proposal sink: each comparison field and each scan boundary is pinned.
- `test_proposal_rewrite.py` (~4017 tok, huge) — Every change of a staged proposal file passes the one rewrite, and the stamp never moves.
- `test_proposal_sink.py` (~3918 tok, huge) — Every staged proposal passes one writer, and that writer stamps ``ProposedBy``.
- `test_proposal_status_lock.py` (~1398 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_propose_retry_and_readback.py` (~2031 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_proposer_stamp.py` (~2231 tok, huge) — The proposer of a staged proposal is the identity the transport bound.
- `test_protection.py` (~2068 tok, huge) — Tests for mind_mem.protection (v3.3.0+)."""
- `test_public_install_lines.py` (~886 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_public_mcp_acl.py` (~2718 tok, huge) — Public MCP recall binds verified transport principals before retrieval."""
- `test_public_release_bundle.py` (~1478 tok, large) — Offline validation of the committed reproducible benchmark kit.
- `test_public_text_gates.py` (~4009 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_published_error_text.py` (~2267 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_q1616_preimage.py` (~1496 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_quality_gate.py` (~1971 tok, huge) — Tests for the v3.11.0 deterministic block quality gate.
- `test_quality_gate_recent_window.py` (~2480 tok, huge) — quality_gate rule 6 (``near_duplicate``) must actually execute in the product.
- `test_quality_gate_skipped_rules.py` (~794 tok, large) — A rule that did not run must not look like a rule that passed.
- `test_quality_gate_strict_mode.py` (~2937 tok, huge) — Tests for v3.12.0 Theme B: quality-gate config plumbing + propose_update wiring.
- `test_quarantine_redteam.py` (~7739 tok, huge) — Red-team proof for the claim the whole product rests on.
- `test_query_decomposition.py` (~1604 tok, huge) — Tests for multi-hop query decomposition (#6)."""
- `test_query_expansion_auto_enable.py` (~1270 tok, large) — v3.3.0 Tier 2 #4 — query expansion auto-enables on ambiguous queries.
- `test_query_expansion_multi_provider.py` (~1242 tok, large) — Tests for multi-provider LLM query expansion (OpenAI-compatible endpoints)."""
- `test_query_expansion.py` (~3833 tok, huge) — Tests for query_expansion.py -- multi-query expansion for improved recall."""
- `test_query_planner.py` (~1348 tok, large) — v3.3.0 Tier 1 #1 — query decomposition for multi-hop questions.
- `test_query_split_cost.py` (~775 tok, large) — The cost of splitting a multi-hop question stays in line with its length.
- `test_query_term_stemming.py` (~1052 tok, large) — The query and the index must agree on what a word stems to.
- `test_ra1_context_storage_proposal.py` (~1061 tok, large) — Source-bound controls for the e376 serving-context proposal.
- `test_ra1_direct_python_snapshot.py` (~1713 tok, huge) — The public Python recall wrapper must snapshot policy before ranking."""
- `test_ra1_empty_config_backend_binding.py` (~1677 tok, huge) — The captured empty policy must not fall back to a later backend choice."""
- `test_ra1_engine_ranks_under_captured_context.py` (~1788 tok, huge) — The engine ranks under the CAPTURED config, not the file as it stands when a leg runs.
- `test_ra1_kernel_cli_serving.py` (~3008 tok, huge) — Acceptance controls for the primary ``mm recall --kernel`` serving door.
- `test_ra1_public_boundary_binding.py` (~6755 tok, huge) — Public axis/prefetch RA.1 boundaries must retain one request snapshot.
- `test_ra1_serving_receipt_binds_engine_config.py` (~3802 tok, huge) — The recorded receipt must bind the config the ENGINE consumed — and the binding must not
- `test_ra1v2_all_doors_snapshot.py` (~3382 tok, huge) — Every serving door binds ONE snapshot, or says it could not.
- `test_ra1v2_live_serve_binding.py` (~4337 tok, huge) — The live serve binding: a real serve records a v2 row, and a failed bind is visible.
- `test_ra4_proposal_rationale.py` (~932 tok, large) — Every accepted proposal type needs the caller's written rationale."""
- `test_readback_every_door.py` (~2393 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_readme_client_tables.py` (~3191 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_read_surface_acl_enumeration.py` (~4430 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_read_surface_acl.py` (~5475 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_read_surface_acl_residual.py` (~7797 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_read_surface_acl_tools.py` (~10036 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_read_surface_admission.py` (~6911 tok, huge) — Every read surface, swept with a three-status canary.
- `test_read_surface_classification.py` (~9355 tok, huge) — The registry-wide read-surface classification — the committed table.
- `test_read_surface_host_paths.py` (~4377 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_read_surface_paths.py` (~4765 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_read_surface_resources.py` (~7373 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_reason_door_registry.py` (~1892 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_reason_multiline.py` (~996 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_reason_program_text.py` (~1117 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_reason_screen_adapters.py` (~909 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_recall_abstention.py` (~5415 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_recall_abstention_wiring.py` (~5731 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_recall_admissibility.py` (~8967 tok, huge) — Acceptance gate for recall admissibility — the servability allow-list.
- `test_recall_as_of.py` (~1297 tok, large) — Tests for the ``recall(..., as_of=)`` time-travel plumb-through (roadmap Group B).
- `test_recall_attestation_anchor.py` (~4089 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_recall_attestation_completeness.py` (~3691 tok, huge) — An attestation must distinguish two runs that served different answers.
- `test_recall_attestation_failure_boundary.py` (~1196 tok, large) — Failure-boundary controls for the post-cache recall attestation rail."""
- `test_recall_attestation.py` (~5631 tok, huge) — Tests for the per-run recall attestation (recall_attestation.py).
- `test_recall_attestation_served_backend.py` (~3676 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_recall_attestation_unrequested_leg.py` (~789 tok, large) — An unrequested vector leg must not be attested as degraded.
- `test_recall_attestation_v2.py` (~8107 tok, huge) — Acceptance gate for the ``RECALL_ATTEST_v2`` preimage.
- `test_recall_cache_chain_head.py` (~2914 tok, huge) — The recall cache belongs to a corpus state, not to a clock.
- `test_recall_cache_corpus_stamp.py` (~2763 tok, huge) — A recall answer is never served from cache after a write that changes it.
- `test_recall_cache_entry_check.py` (~1357 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_recall_cache.py` (~1940 tok, huge) — Tests for v3.2.0 distributed recall cache (LRU + Redis)."""
- `test_recall_cache_vector_path_parity.py` (~1418 tok, large) — The corpus stamp resolves every vector input exactly as its reader does.
- `test_recall_cache_vector_stamp.py` (~1452 tok, large) — The corpus stamp covers the vector-side retrieval inputs too.
- `test_recall_cache_workspace_projection.py` (~2052 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_recall_cli_workspace.py` (~2373 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_recall_clock_guard.py` (~5537 tok, huge) — Every leg of the recall scoring path, proven to read no clock.
- `test_recall_concurrent.py` (~344 tok, medium) — Tests for concurrent recall queries."""
- `test_recall_context_field.py` (~263 tok, medium) — Tests for context field in blocks."""
- `test_recall_cross_encoder.py` (~1689 tok, huge) — Tests for cross-encoder reranker integration in recall pipeline."""
- `test_recall_date_field.py` (~315 tok, medium) — Tests for date field in recall results."""
- `test_recall_detection.py` (~1523 tok, huge) — Tests for _recall_detection.py — query type classification and text extraction."""
- `test_recall_determinism.py` (~4983 tok, huge) — The determinism seam: recall is a pure function of (corpus, config, scoring_instant).
- `test_recall_dia_dedup.py` (~1498 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_recall_edge_cases.py` (~570 tok, large) — Edge case tests for recall engine."""
- `test_recall_empty_query_types.py` (~322 tok, medium) — Tests for various empty/minimal query types."""
- `test_recall_empty_workspace.py` (~134 tok, small) — Tests for recall on empty workspaces."""
- `test_recall_expansion_no_overbroad_synonyms.py` (~811 tok, large) — Regression tests for over-broad synonym entries in _QUERY_EXPANSIONS.
- `test_recall_explain.py` (~4593 tok, huge) — Tests for the explain=True flag on recall and hybrid_search MCP tools.
- `test_recall_filter_pushdown.py` (~5825 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_recall_filters_reach_the_surface.py` (~1901 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_recall_format_cache_isolation.py` (~1891 tok, huge) — ``format`` is not in the recall-cache key, so it must not be applied inside it.
- `test_recall_hit_text.py` (~3000 tok, huge) — A recall hit shows the text of its block, for every block type and on every store.
- `test_recall_hot_path_5_0_2.py` (~4530 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_recall_intent_router.py` (~1212 tok, large) — Tests for IntentRouter integration in recall pipeline."""
- `test_recall_large_workspace.py` (~343 tok, medium) — Tests for recall with large workspaces."""
- `test_recall_limit.py` (~395 tok, medium) — Tests for recall limit parameter behavior."""
- `test_recall_metadata.py` (~1345 tok, large) — Tests for A-MEM block metadata integration in recall pipeline."""
- `test_recall_pgvector_engagement.py` (~2392 tok, huge) — Regression tests for the Postgres pgvector recall-engagement audit.
- `test_recall_post_filters.py` (~319 tok, medium) — recall() applies lifecycle/event_id/min_maturity on EVERY dispatch path.
- `test_recall_postgres_backend.py` (~4456 tok, huge) — Backend-aware recall dispatch — Postgres parity (audit bug 1).
- `test_recall_priority.py` (~414 tok, medium) — Tests for priority boost in recall."""
- `test_recall.py` (~3883 tok, huge) — Tests for recall.py — zero external deps (stdlib unittest)."""
- `test_recall_quality_locomo.py` (~2613 tok, huge) — LoCoMo recall-quality regression gate.
- `test_recall_query_id_join.py` (~7773 tok, huge) — RA.1's residual, closed: the recall envelope publishes the run identity.
- `test_recall_recursion_fix.py` (~2260 tok, huge) — Regression tests for the recall ↔ query_index mutual recursion bug.
- `test_recall_references.py` (~270 tok, medium) — Tests for reference-based recall."""
- `test_recall_replaced_demotion_invariants.py` (~1917 tok, huge) — Dead-status demotion keeps every recall invariant it sits next to.
- `test_recall_rerank_depth_and_score_contract.py` (~12182 tok, huge) — One score contract (F1) + rerank depth (F2).
- `test_recall_reranking.py` (~2740 tok, huge) — Tests for _recall_reranking.py — deterministic reranker + LLM rerank."""
- `test_recall_scoring_dates.py` (~1424 tok, large) — A slash-dated corpus must not silently lose its temporal signal.
- `test_recall_scoring_order.py` (~646 tok, large) — Tests for recall result scoring order."""
- `test_recall_scoring_timezone_determinism.py` (~2523 tok, huge) — Recency scoring must not depend on the host's timezone.
- `test_recall_source_field.py` (~279 tok, medium) — Tests for source field in recall results."""
- `test_recall_speaker.py` (~263 tok, medium) — Tests for speaker-based recall."""
- `test_recall_status_boost.py` (~399 tok, medium) — Tests for status boost in recall."""
- `test_recall_sufficiency.py` (~1295 tok, large) — Regression gate for Group I item 2 recall-sufficiency score.
- `test_recall_supersede_chain.py` (~4528 tok, huge) — A superseded memory never outranks, and is never returned instead of, its superseder.
- `test_recall_superseded_leg_cut.py` (~2588 tok, huge) — A superseded block never displaces its live replacement at ANY limit.
- `test_recall_superseded_rank.py` (~403 tok, medium) — A superseded memory never outranks the live memory that replaced it.
- `test_recall_superseded_scan_cross_encoder.py` (~1345 tok, large) — The scan leg's cross-encoder cut must not let a superseded block take its replacement's slot.
- `test_recall_superseded_wide_pool.py` (~2896 tok, huge) — A superseded block never displaces its live replacement, whatever the pool size.
- `test_recall_supersedes.py` (~216 tok, medium) — Tests for supersedes field in recall."""
- `test_recall_tags.py` (~320 tok, medium) — Tests for tag-based recall."""
- `test_recall_temporal.py` (~2800 tok, huge) — Tests for _recall_temporal.py — time-aware hard filters for temporal queries."""
- `test_recall_time_bounded.py` (~1977 tok, huge) — Regression tests for time-bounded recall (roadmap v4.0.0 Group E).
- `test_recall_vector.py` (~5496 tok, huge) — Tests for recall_vector.py — VectorBackend semantic search."""
- `test_recall_wire_owner.py` (~3251 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_recall_workspace_zero_index_probe.py` (~917 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_recompact_cli.py` (~4755 tok, huge) — Production-path controls for the proposal-only H1 recompaction command."""
- `test_recompaction_bench.py` (~7347 tok, huge) — Tests for bench/recompaction_bench.py — the recompaction scalar metric.
- `test_recompaction.py` (~1962 tok, huge) — Tests for recompaction.py — iterative re-compression to a fixed point.
- `test_recompact_one_place.py` (~1023 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_record_day_with_time.py` (~1314 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_record_integrity_survey.py` (~1883 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_redaction_at_every_door.py` (~2607 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_redaction_door_walk.py` (~1384 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_reject_after_a_killed_apply.py` (~4095 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_reject_reason_screened.py` (~1918 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_relation_tag_encoding.py` (~203 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_release_alerts_gate.py` (~6566 tok, huge) — Tests for the code-scanning alerts release gate.
- `test_release_archive.py` (~295 tok, medium) — Non-dataset examples for exact prompt/answer reuse."""
- `test_release_inputs.py` (~571 tok, large) — Synthetic coverage for download-only dataset reconstruction."""
- `test_release_judge.py` (~303 tok, medium) — Synthetic scoring protocol tests; no network or model needed."""
- `test_release_preflight_gates.py` (~5507 tok, huge) — Tests for the release-preflight gates.
- `test_release_runtime.py` (~457 tok, medium) — Serving-boundary tests use invented questions and fake retrieval only."""
- `test_release_sbom.py` (~3035 tok, huge) — Fail-closed controls for the wheel-bound release SBOM helper."""
- `test_release_scoring.py` (~1295 tok, large) — Synthetic tests of evidence binding, correction selection and offline metrics."""
- `test_release_tombstones_before_limit.py` (~722 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_release_verification_text.py` (~633 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_remote_vector_admission.py` (~2682 tok, huge) — Remote vector hits must be checked against the current corpus authority."""
- `test_removal_rows_proof.py` (~2716 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_removal_rows.py` (~2136 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_replay_check.py` (~4122 tok, huge) — Replay — does the ledger corroborate what one recall attestation claims?
- `test_replica_read_after_write.py` (~6332 tok, huge) — Read-after-write on a replicated block store whose replica is behind the primary (fakes, no Postgres).
- `test_replies_of_the_other_servers.py` (~628 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_repo_root_artifact_guard.py` (~686 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_repo_task_generation.py` (~3390 tok, huge) — Tests for the real-repo A/B task generator.
- `test_repo_task_mining_exclusion_scope.py` (~1303 tok, large) — The shared-service pre-exclusion must scan everything the harness executes.
- `test_repo_task_repeats_floor.py` (~1012 tok, large) — ``repeats`` below two silently deleted the determinism guarantee.
- `test_repo_task_tar_extraction_guard.py` (~811 tok, large) — The tar-extraction guard in ``bench.repo_task_validation``.
- `test_repro_cross_drive_paths.py` (~612 tok, large) — A package written to another drive must not take down the run.
- `test_repro_disclosure_consistency.py` (~1312 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_repro_package.py` (~3792 tok, huge) — The verifier must be able to FAIL.
- `test_request_context_binding.py` (~1540 tok, huge) — The request context must be READ by the engine, and by its thread workers.
- `test_request_context_isolation.py` (~1116 tok, large) — The context must not outlive its request, and must not leak between them.
- `test_required_named_controls.py` (~2126 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_rerank_debug.py` (~342 tok, medium) — Tests for rerank debug mode."""
- `test_rerank_ensemble.py` (~1531 tok, huge) — v3.3.0 Tier 4 #9 — reranker ensemble via Borda count.
- `test_reranker_model_cache.py` (~1909 tok, huge) — Reranker weights load once per process, not once per query.
- `test_reranking.py` (~246 tok, medium) — Tests for reranking module."""
- `test_reserved_key_names.py` (~1182 tok, large) — An API key stored under a reserved name signs in as nobody, is not rotated, and ``mm doctor`` names it."""
- `test_resource_acl_rate_limit.py` (~1114 tok, large) — MCP resources go through the same ACL and rate limiting as tools.
- `test_resource_ranked_serving.py` (~855 tok, large) — Indexed MCP recall must use the live admitted serving boundary."""
- `test_rest_admin_gate_api_key_only.py` (~2102 tok, huge) — The REST admin gate must fire in an API-key-only deployment.
- `test_rest_admin_scope_handoff.py` (~1250 tok, large) — Real REST -> observed-MCP admin scope handoff controls (RA.4).
- `test_rest_api_oidc.py` (~2737 tok, huge) — Tests for OIDC callback + admin API key endpoints (v3.2.0)."""
- `test_rest_api.py` (~4404 tok, huge) — Tests for the mind-mem REST API layer (v3.2.0).
- `test_rest_audit_headers.py` (~1517 tok, huge) — Regression tests for the audit-header middleware (roadmap v4.0.0 Group D).
- `test_rest_docs_and_bucket_hardening.py` (~1166 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_rest_hardening_batch.py` (~2443 tok, huge) — REST-layer defects found inside files that also carried a HIGH finding.
- `test_rest_local_anonymous_capability.py` (~843 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_restore44_parked_modules.py` (~6385 tok, huge) — The parked modules from the 5.0.0 restore: still here, still whole, still parked.
- `test_restore_beside_writers.py` (~2957 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_restore_does_not_rewind.py` (~10802 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_restore_is_gated_at_the_seam.py` (~5004 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_restore_key_service.py` (~1154 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_restore_lost_keys.py` (~2900 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_restore_member_names.py` (~2129 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_restore_member_set.py` (~1060 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_restore_record_manifest_containment.py` (~2247 tok, huge) — A snapshot MANIFEST.json cannot make the restore record name foreign blocks.
- `test_restore_whole_files.py` (~1964 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_rest_tls_limits.py` (~1715 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_rest_unproven_caller.py` (~1617 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_retention_class.py` (~2883 tok, huge) — RA.4 — the retention class, and the two things it must refuse to be.
- `test_retrieval_diagnostics.py` (~2428 tok, huge) — Tests for retrieval diagnostics (#428), corpus isolation (#429), and intent instrumentation (#430)."""
- `test_retrieval_graph.py` (~2242 tok, huge) — Tests for retrieval_graph.py — retrieval logging, co-retrieval graph, hard negatives."""
- `test_retrieval_receipts.py` (~5225 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_retrieval_trace.py` (~978 tok, large) — Tests for v3.3.0 per-feature retrieval attribution."""
- `test_retrieval_trace_wiring.py` (~3224 tok, huge) — ``retrieval_trace`` wired into the live recall pipeline.
- `test_review_batch.py` (~2860 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_review_cli.py` (~3748 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_review_evidence.py` (~1361 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_review_hardening.py` (~4758 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_review_metrics.py` (~1233 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_review_no_autoapprove.py` (~1499 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_review_preview.py` (~1502 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_review_preview_routed_writes.py` (~1530 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_review_queue.py` (~2231 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_review_render.py` (~2348 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_rm3_expand.py` (~321 tok, medium) — Tests for RM3 query expansion."""
- `test_roadmap_hygiene.py` (~4132 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_roadmap_public_text.py` (~2755 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_roadmap_ticks_gate.py` (~2742 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_rollback_needs_an_approver.py` (~2210 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_rollback_reason_screened.py` (~2513 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_rollback_record_names_its_caller.py` (~583 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_rollback_refusal_returned.py` (~937 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_rollback_restores_memory_only.py` (~899 tok, large) — Rolling back a correction restores memory, never the configuration.
- `test_rrf_fuse_metadata_union.py` (~456 tok, medium) — RRF fusion keeps every leg's metadata, not only the dict it picked.
- `test_runpod_release_bundle.py` (~8429 tok, huge) — Offline closure tests for the RunPod training/evaluation release bundle."""
- `test_safetensors_header.py` (~860 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_salt_missing_refuses.py` (~2848 tok, huge) — A missing salt file over sealed content refuses; it is never made again.
- `test_schema_step_lock.py` (~2948 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_schema_version.py` (~2454 tok, huge) — Tests for schema_version.py — zero external deps (stdlib unittest)."""
- `test_scope_outcome_is_truthful.py` (~6893 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_scoring_ledger_boundary.py` (~1120 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_scoring.py` (~337 tok, medium) — Tests for BM25 scoring functions."""
- `test_sdk_asyncapi_drift.py` (~1462 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_sdk_exporter_package_layout.py` (~913 tok, large) — The spec exporters must work after installation outside a checkout."""
- `test_sdk_js_packaging.py` (~2354 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_sdk_openapi_drift.py` (~3346 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_sdk_release_versioning.py` (~1752 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_sdk_response_contract.py` (~1235 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_sdk_route_conformance.py` (~1778 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_seal_accept_reads.py` (~464 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_sealed_appends.py` (~2799 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_sealed_list_planted.py` (~3610 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_sealed_list.py` (~3914 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_sealed_list_ways_around.py` (~5739 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_sealed_proposal_append.py` (~4198 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_sealed_set.py` (~1814 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_sealed_text_moves.py` (~1472 tok, large) — Text moved between files keeps its seal, and a sealed file that cannot be read says why in public words.
- `test_sealed_without_key.py` (~1640 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_search_exit_rows.py` (~4360 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_search_exits_serve_current_blocks.py` (~658 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_search_in_sealed_files.py` (~3626 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_sec02_live_request_parity.py` (~5225 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_sec02_route_scope_parity.py` (~2378 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_sec03_scan_bounded.py` (~2373 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_security_scanning_alerts.py` (~1395 tok, large) — Regression tests for code-scanning alerts #189 and #192.
- `test_seed_write_linear.py` (~3236 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_self_edit_approval.py` (~1970 tok, huge) — The v4 self-edit store takes the proposer stamp and the one approval rule.
- `test_self_editing_old_content.py` (~980 tok, large) — ``propose_edit`` must snapshot the block's real current content.
- `test_self_update.py` (~2729 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_served_ledger_concurrency.py` (~7166 tok, huge) — The served ledger under a SECOND WRITER — the two shapes production has.
- `test_served_ledger_cut_row.py` (~1620 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_served_ledger.py` (~12515 tok, huge) — RA.1 — the served-set ledger: proof of what was served, joinable to outcome.
- `test_served_ledger_v2_compat.py` (~1724 tok, huge) — Reader-only compatibility controls for mixed v1/v2 served ledgers.
- `test_session_boost.py` (~1488 tok, large) — v3.3.0 Tier 2 #5 — session-boundary preservation via recall-side boost.
- `test_session_expansion_order.py` (~479 tok, medium) — Chosen sessions come out in session order, not in the corpus's alphabetical key order.
- `test_session_expansion.py` (~742 tok, large) — Session expansion returns whole admitted sessions, ranked by hits then session BM25, within a budget."""
- `test_session_start_line.py` (~791 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_session_summarizer_door.py` (~4309 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_session_summarizer.py` (~3928 tok, huge) — Comprehensive tests for mind_mem/session_summarizer.py.
- `test_session_summary_one_read.py` (~2591 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_sharded_pg.py` (~4415 tok, huge) — v4.0 prep — sharded Postgres routing tests (mock underlying stores)."""
- `test_shell_pythonpath_rule.py` (~1463 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_shell_spawn_pin.py` (~3347 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_shell_spawn.py` (~2177 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_signal_landing_derived_names.py` (~653 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_signal_landing_sources.py` (~361 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_signal_provenance_sources.py` (~616 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_silent_failure_regressions.py` (~3528 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_skeptical_query.py` (~194 tok, small) — Tests for skeptical query detection."""
- `test_skill_manual.py` (~4179 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_skill_opt_adapters.py` (~943 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_skill_opt_analyzer.py` (~3122 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_skill_opt_config_orchestrator_path.py` (~899 tok, large) — The orchestrator location must be settable from OUTSIDE the installed package.
- `test_skill_opt_fleet_bridge.py` (~2121 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_skill_opt_governed_submission.py` (~1450 tok, large) — ``skill_opt.validator.submit_to_governance`` stages a governed block (AUD-06).
- `test_skill_opt.py` (~3373 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_skill_opt_test_runner.py` (~1509 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_skill_opt_validation_quorum.py` (~569 tok, large) — The skill-mutation acceptance vote needs an actual electorate.
- `test_skill_signal_link.py` (~1111 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_slh_dsa_properties.py` (~646 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_slh_dsa_vectors.py` (~1131 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_smart_chunker_code.py` (~1135 tok, large) — Tests for code-aware chunking in smart_chunker.py."""
- `test_smart_chunker.py` (~8973 tok, huge) — Tests for smart_chunker.py — semantic-boundary document chunking."""
- `test_smart_chunker_wiring.py` (~4909 tok, huge) — ``smart_chunker`` wired into the BM25 chunk-scoring boost.
- `test_snapshot_names_its_scope.py` (~4702 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_snapshot_path_confinement.py` (~1455 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_snapshot_snap_id.py` (~5713 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_sources_of_mined_text_and_edges.py` (~1266 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_source_training_corpus.py` (~2617 tok, huge) — Controls for the source-only MCP contract preparation artifact."""
- `test_spec_binding.py` (~3156 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_speculative_prefetch.py` (~3071 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_spend_approval_consumer.py` (~2448 tok, huge) — Controls for the approval parser and the RunPod launch boundary."""
- `test_sqlite_handle_close_tool_output_hnsw.py` (~2197 tok, huge) — Every SQLite connection ``tool_output/store.py`` opens must be CLOSED before
- `test_sqlite_index_backends.py` (~2781 tok, huge) — Backend-parity regression tests for ``sqlite_index`` (audit bugs 4, 9, 13, 14).
- `test_sqlite_index_edit_detection.py` (~1781 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_sqlite_index_evict_race.py` (~956 tok, large) — Evicting a cached ConnectionManager must not close it under a running query.
- `test_sqlite_index_namespaces.py` (~3256 tok, huge) — The sqlite index covers every namespace recall can serve, filtered by the caller.
- `test_sqlite_index.py` (~5547 tok, huge) — Tests for sqlite_index.py — SQLite FTS5 index for mind-mem recall."""
- `test_sqlite_wal.py` (~389 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_stack_trace_exposure_294.py` (~2493 tok, huge) — Exception text never reaches an API caller (code-scanning #294).
- `test_staging_doors_stamp.py` (~4519 tok, huge) — Every registered tool that stages a proposal records the transport-bound proposer.
- `test_stale_write_refused.py` (~1939 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_stamp_line_separators.py` (~3188 tok, huge) — A proposer stamp never holds a line separator or a control character.
- `test_started_programs_input.py` (~995 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_starts_once.py` (~1789 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_state_file_modes.py` (~2829 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_states_left_by_a_stop_more.py` (~633 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_states_left_by_a_stop.py` (~1700 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_status_blind_readers.py` (~1002 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_status_cell_binds.py` (~1967 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_status_cell_doors.py` (~1269 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_status_cell_readers.py` (~2353 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_stdio_isolation_claims.py` (~1880 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_stdio_unbound_notice.py` (~1677 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_stdio_unbound_reach.py` (~3248 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_stdio_unbound_transport.py` (~1591 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_still_live_namespace_names.py` (~401 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_stopwords.py` (~247 tok, medium) — Tests for stopword handling."""
- `test_storage_factory.py` (~3307 tok, huge) — Tests for mind_mem.storage.get_block_store factory (v3.2.0)."""
- `test_store_approver_argument.py` (~2134 tok, huge) — Each store-level approval function checks the approver its caller names, in both directions.
- `test_stored_input_edges.py` (~2507 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_streaming_front_gate.py` (~5460 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_streaming.py` (~2023 tok, huge) — v3.3.0 — back-pressure-aware streaming ingest queue."""
- `test_summary_hash_ascii_hex.py` (~1128 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_summary_read_errors_class.py` (~4752 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_summary_waits_for_a_lock.py` (~1074 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_summary_worker_transcript_rewrite.py` (~3160 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_superseded_source.py` (~3393 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_supersede_pointer.py` (~1697 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_tags_field_shapes.py` (~3422 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_task_frames.py` (~7343 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_telemetry.py` (~2829 tok, huge) — Tests for src/mind_mem/telemetry.py.
- `test_temp_files_beside_targets.py` (~4373 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_temp_name_pin.py` (~963 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_temporal_decay_scoring.py` (~863 tok, large) — v3.3.0 Tier 1 #3 — half-life decay on block ``Created``/``Date`` field.
- `test_temporal_filter_empty_fallback.py` (~344 tok, medium) — A temporal hard-filter window that excludes every candidate falls back to the unfiltered ranking."""
- `test_temporal.py` (~223 tok, medium) — Tests for temporal filtering module."""
- `test_tenant_audit.py` (~2833 tok, huge) — v4.0 prep — per-tenant audit chain façade."""
- `test_tenant_kms.py` (~1916 tok, huge) — v4.0 prep — per-tenant KMS envelope encryption."""
- `test_tenant_kms_wiring.py` (~3617 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_terminal_text.py` (~1318 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_text_io_is_utf8.py` (~4121 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_text_ops_keep_ids_unique.py` (~2427 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_the_long_check_runs_before_the_lock.py` (~2223 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_tier_axis_collapse.py` (~1611 tok, huge) — RA.0 — one tier axis, and the other ladders deleted rather than abstracted.
- `test_tier_decay.py` (~924 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_tier_manager_releases_descriptors.py` (~754 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_tmpdir_containment.py` (~702 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_token_expiry.py` (~341 tok, medium) — Pure token-expiry grammar and boundary tests."""
- `test_tokenization.py` (~436 tok, medium) — Tests for tokenization module."""
- `test_token_rotation.py` (~2724 tok, huge) — Regression tests for the token rotation primitive (roadmap v4.0.x).
- `test_tombstone_forms_erase.py` (~970 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_tombstone_forms_recall.py` (~1127 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_tombstone_live_copy_in_another_corpus.py` (~1092 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_tombstone_row_store_ids.py` (~494 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_tombstone_scope_texts.py` (~880 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_tombstone_status_forms.py` (~1703 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_tombstone_status_spelling.py` (~1768 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_tool_output_postgres_backend.py` (~1615 tok, huge) — ``ToolOutputStore`` on the Postgres backend the module advertises.
- `test_tool_output.py` (~2168 tok, huge) — Tests for mind_mem.tool_output — the context-offload store (§5).
- `test_tool_registry_alignment.py` (~3125 tok, huge) — The MCP tool registry, its re-exports, and the docs that describe it agree.
- `test_tracking_online_trainer_wiring.py` (~1519 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_tracking_wiring.py` (~8134 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_train_corpus_cli.py` (~549 tok, large) — Corpus CLI inspection and bad arguments must never regenerate training data.
- `test_train_eval_receipt.py` (~12987 tok, huge) — Publication-gate controls for the 4B evaluation attestation.
- `test_training_readiness.py` (~2162 tok, huge) — Data-contract controls for the deterministic training corpus manifest."""
- `test_train_mind_mem_4b.py` (~962 tok, large) — Smoke tests for benchmarks/train_mind_mem_4b.py.
- `test_train_release_entrypoints.py` (~1486 tok, large) — Default-path integration for the staged training release entrypoints.
- `test_trajectory_id_claim.py` (~590 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_trajectory.py` (~2396 tok, huge) — Tests for trajectory.py — trajectory memory block operations."""
- `test_trajectory_wiring.py` (~6472 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_transcript_capture.py` (~3235 tok, huge) — Tests for transcript_capture.py — zero external deps (stdlib unittest)."""
- `test_transcript_dry_run_integrity.py` (~1867 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_transcript_entry_errors.py` (~2501 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_transcript_json_grammar.py` (~1370 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_transcript_lone_surrogate.py` (~1554 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_transcript_one_open.py` (~1377 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_transcript_read_faults.py` (~3381 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_transcript_read_parity.py` (~2778 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_transcript_reference_corpus.py` (~2891 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_transcript_second_read.py` (~2518 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_transcript_text_transforms.py` (~1670 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_trust_scores.py` (~4581 tok, huge) — Standalone trust surface — determinism, zero-regression, poisoning.
- `test_trust_signals.py` (~1433 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_truth_page_entries_are_not_forged.py` (~1003 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_truth_score.py` (~1930 tok, huge) — v3.3.0 — probabilistic truth score.
- `test_typed_edges_group_h.py` (~2946 tok, huge) — Tests for Group H typed-edge additions: supports, derived_from, edge_aware_boost.
- `test_typed_edges.py` (~3547 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_unambiguous_ids.py` (~1801 tok, huge) — Every id or key built from several fields reads back one way: a separator inside a field moves no boundary.
- `test_unanchored_blocks.py` (~4814 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_uncertainty_propagation.py` (~2158 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_uncertainty_propagation_wiring.py` (~5002 tok, huge) — ``uncertainty_propagation`` wired into the two multi-hop walks that need it.
- `test_undo_journal_crash_points.py` (~3081 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_undo_journal_rules.py` (~3161 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_undo_operator_steps.py` (~2989 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_undo_rollback_close.py` (~2591 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_unicode_edge_cases.py` (~2155 tok, huge) — Tests for Unicode and edge case handling across mind-mem modules."""
- `test_unresolved_anchor_boundary.py` (~3000 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_untyped_edge_filter.py` (~629 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_usage_meter.py` (~4753 tok, huge) — Tests for `mm usage` — local per-day model-call token counter (Group G).
- `test_usage_meter_wiring.py` (~4878 tok, huge) — Model-call token metering AT THE CALL SITES (Group G — `mm usage` wiring).
- `test_uvicorn_door_limits.py` (~1713 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_v28_completion.py` (~4803 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_v320_gaps.py` (~3257 tok, huge) — v3.2.0 gap tests — regression and edge-case coverage for new modules.
- `test_v34_features.py` (~3184 tok, huge) — Tests for v3.4.0 retrieval features.
- `test_v4_block_kinds.py` (~4158 tok, huge) — Tests for the v4 block-kind taxonomy module."""
- `test_v4_block_kinds_wiring.py` (~3522 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_v4_block_versioning.py` (~3017 tok, huge) — Tests for v4 block versioning + time-travel (Group B, ``v4.self_editing``).
- `test_v4_circuit_breaker.py` (~5198 tok, huge) — Tests for v4 circuit breaker (round 5 audit, Mistral + GLM 9.9→10)."""
- `test_v4_cognitive_kernel.py` (~2724 tok, huge) — Tests for the v4 Cognitive Mind Kernel registry + dispatcher."""
- `test_v4_concurrency.py` (~1149 tok, large) — v4 concurrency / fuzz tests.
- `test_v4_embedding_pipeline_sources.py` (~1208 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_v4_embedding_pipeline_wiring.py` (~2228 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_v4_feature_flags_config_error.py` (~1511 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_v4_federation_self_editing_close_connections.py` (~3967 tok, huge) — ``v4.federation`` and ``v4.self_editing`` must close what they open.
- `test_v4_federation_wire.py` (~2918 tok, huge) — Wire-transport tests for v4 federation.
- `test_v4_health_wiring.py` (~2471 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_v4_hnsw_kind_index.py` (~2209 tok, huge) — Tests for the HNSW kind-filtered ANN index."""
- `test_v4_hnsw_kind_index_wiring.py` (~3436 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_v4_kernels.py` (~4263 tok, huge) — Tests for the v4 kernel strategy implementations.
- `test_v4_kernels_wiring.py` (~3137 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_v4_kind_conn_close.py` (~2197 tok, huge) — Regression: ``v4.block_kinds`` / ``v4.kind_summaries`` must CLOSE connections.
- `test_v4_kind_summaries_wiring.py` (~2133 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_v4_logging_context_wiring.py` (~4272 tok, huge) — ``v4.logging_context`` is WIRED — 5.0.1 restoration slice.
- `test_v4_metadata_pq_conn_close.py` (~3168 tok, huge) — Regression: ``v4.block_metadata`` / ``v4.pq`` must CLOSE their connections.
- `test_v4_pq.py` (~3447 tok, huge) — Tests for v4 product-quantization (PQ) encoding."""
- `test_v4_pq_wiring.py` (~3102 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_v4_round2_extensions.py` (~2992 tok, huge) — Tests for round-2 audit extensions: federation, self_editing."""
- `test_v4_round3_extensions.py` (~1453 tok, large) — Tests for round-3 audit extensions: observability.
- `test_v4_round4_concurrency.py` (~7601 tok, huge) — Concurrency + adversarial-input tests for round-4 v4 modules.
- `test_v4_round4_extensions.py` (~4542 tok, huge) — Tests for round-4 audit extensions.
- `test_v4_surprise_retrieval.py` (~2282 tok, huge) — Tests for the v4 surprise-weighted retrieval scoring module."""
- `test_v4_vocabulary.py` (~4094 tok, huge) — Tests for v4 vocabulary-bound fields (Group E, ``v4.vocabulary``).
- `test_validate_py.py` (~3560 tok, huge) — Tests for validate_py.py — workspace integrity validator."""
- `test_validate_py_vacuous_crossrefs.py` (~806 tok, large) — ``_check_cross_refs`` must not report an integrity property it never tested.
- `test_validate_sh_deprecation.py` (~573 tok, large) — Pin the runtime deprecation warning on validate.sh.
- `test_validator_list_fields.py` (~1103 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_validity_gate_contradiction_list_fields.py` (~1553 tok, huge) — Regression gate: c3 must debit blocks named in a *real* CONTRADICTIONS.md.
- `test_validity_gate_extension_composition.py` (~1858 tok, huge) — Regression gate for the INDEPENDENCE of the validity gate's two opt-in
- `test_validity_gate.py` (~1253 tok, large) — Regression gate for the Phase-2 recall validity gate (Stage 2.65).
- `test_validity_gate_reaches_indexed_legs.py` (~1267 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_validity_provenance_class.py` (~2746 tok, huge) — Regression gate for the validity gate's FIFTH component (provenance class).
- `test_values_of_the_wrong_form.py` (~2117 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_vault_allowlist_separator.py` (~868 tok, large) — The vault allowlist separator, and why a Windows drive letter broke it.
- `test_vault_scan_stays_inside.py` (~1634 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_vault_wikilinks.py` (~1876 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_vault_write_cli_workspace_and_note_file.py` (~1467 tok, large) — How the CLI vault door finds its workspace, and how a note file is made.
- `test_vault_write_guard_paths.py` (~1549 tok, huge) — Each branch of the vault target guard has a cell that needs it.
- `test_vault_write_links_and_temp_file.py` (~1092 tok, large) — A vault write follows no planted link, and a store folder linked out is still the store.
- `test_vault_write_note_name_length.py` (~487 tok, medium) — The temporary name holds no part of the note's name, so a note name that the file system takes is written.
- `test_vault_write_served_dirs_and_links.py` (~2135 tok, huge) — Folders the product reads back, hidden folders, configured sources and linked root entries are store state.
- `test_vault_write_store_completeness.py` (~2760 tok, huge) — Every file a working workspace holds is refused as a vault target.
- `test_vault_write_store_folder_links.py` (~3295 tok, huge) — A link anywhere in the store's own folders is followed once, and its goal is store state.
- `test_vault_write_store_link_edges.py` (~1972 tok, huge) — The edges of the store link walk: a goal at the file system root, hidden and chained links, file goals, errors, cost.
- `test_vault_write_store_link_hops.py` (~3240 tok, huge) — A link in a store folder is followed, and each folder it leads to is searched the same way.
- `test_vault_write_store_target.py` (~2071 tok, huge) — A vault write never changes a file of a workspace's store.
- `test_vault_write_store_walk_cases.py` (~731 tok, large) — Each part of the store folder walk has a cell that needs it.
- `test_vault_write_unserved_workspace_limit.py` (~992 tok, large) — The limit of the vault door: a store folder of another workspace that a link takes into the vault.
- `test_vault_write_without_fchmod.py` (~930 tok, large) — A vault write works where the system has no ``os.fchmod``, as on Windows below Python 3.13.
- `test_vector_candidates_follow_limit.py` (~1628 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_vector_index_admission.py` (~1350 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_vector_index_provider_chain.py` (~3357 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_vector_index_shape_contract.py` (~4767 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_vector_inertness.py` (~1599 tok, huge) — The vector-leg honesty gauge.
- `test_vector_leg_of_a_filtered_recall.py` (~872 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_vector_rebuild_doors.py` (~1890 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_vector_rebuild_postgres.py` (~1770 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_vector_rebuild_sqlite.py` (~2512 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_vector_sent_writers.py` (~228 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_verify_cli.py` (~4650 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_viewer.py` (~2424 tok, huge) — Actual socket and CLI controls for the read-only local viewer."""
- `test_vocabulary_wiring.py` (~2980 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_walkthrough.py` (~2441 tok, huge) — Tests for the v3.9 dependency-ordered walkthrough."""
- `test_wal_replay_per_record.py` (~2919 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_watcher.py` (~2037 tok, huge) — Tests for watcher.py — file change detection for auto-reindex."""
- `test_wide_retrieval.py` (~346 tok, medium) — Tests for wide retrieval parameter."""
- `test_withheld_not_in_stats.py` (~8186 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_witness_pin_race.py` (~2540 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_witness_writer_receipt_truth.py` (~3052 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_workflow_node_tools.py` (~417 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_workflow_rights.py` (~1679 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_workspace_contextvar.py` (~1047 tok, large) — v3.2.1 — regression test for per-request workspace ContextVar scoping.
- `test_workspace_init.py` (~502 tok, large) — Tests for workspace initialization."""
- `test_workspace_registry.py` (~3899 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_workspace_structure.py` (~550 tok, large) — Tests for workspace directory structure."""
- `test_workspace_trust_reader.py` (~4395 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_world_staleness_config_fallbacks.py` (~1465 tok, large) — A silent fallback is a config the operator thinks is in force and is not.
- `test_world_staleness.py` (~5183 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_world_staleness_reply.py` (~402 tok, medium) — # Copyright 2026 STARGA, Inc.
- `test_write_class_doors_in_window.py` (~1420 tok, large) — # Copyright 2026 STARGA, Inc.
- `test_write_class_property.py` (~1531 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_write_class_regressions.py` (~2095 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_write_door_registry.py` (~1757 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_write_path_guarantee.py` (~1559 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_write_rule_doors.py` (~2766 tok, huge) — # Copyright 2026 STARGA, Inc.
- `test_written_forms_of_a_credential.py` (~1416 tok, large) — # Copyright 2026 STARGA, Inc.
- `_tls_certs.py` (~1957 tok, huge) — Throwaway CA, leaf certificates and a recording TLS peer for the TLS tests.
- `_toml_compat.py` (~284 tok, medium) — # Copyright 2026 STARGA, Inc.
- `_transcript_corpus.py` (~2857 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_transcript_grammar.py` (~2125 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_transcript_hook.py` (~1398 tok, large) — # Copyright 2026 STARGA, Inc.
- `_transcript_reference.py` (~913 tok, large) — # Copyright 2026 STARGA, Inc.
- `_transcript_text.py` (~1453 tok, large) — # Copyright 2026 STARGA, Inc.
- `_vector_rebuild_harness.py` (~1686 tok, huge) — # Copyright 2026 STARGA, Inc.
### `tests/write_class/`

- `crash_child.py` (~470 tok, medium) — # Copyright 2026 STARGA, Inc.
- `door_scan.py` (~1645 tok, huge) — # Copyright 2026 STARGA, Inc.
- `fixture_parts.py` (~386 tok, medium) — # Copyright 2026 STARGA, Inc.
- `harness_crash.py` (~660 tok, large) — # Copyright 2026 STARGA, Inc.
- `harness_ops.py` (~1294 tok, large) — # Copyright 2026 STARGA, Inc.
- `harness.py` (~4990 tok, huge) — # Copyright 2026 STARGA, Inc.
- `__init__.py` (~8 tok, tiny) — # Copyright 2026 STARGA, Inc.
- `lineage_oracle.py` (~1861 tok, huge) — # Copyright 2026 STARGA, Inc.
### `tests/`

- `_write_path_scan.py` (~11796 tok, huge) — # Copyright 2026 STARGA, Inc.
- `_write_workers.py` (~3129 tok, huge) — # Copyright 2026 STARGA, Inc.
### `train/`

- `audit_canonical_coverage.json` (~5300 tok, huge) — Keys: threshold, total_probes, total_weak, by_group, weak
- `audit_canonical_coverage.py` (~1479 tok, large) — Audit canonical-answer coverage on every eval probe.
- `audit_semantic_correctness.json` (~5 tok, tiny) — Keys: findings
- `audit_semantic_correctness.py` (~1971 tok, huge) — Cross-check every 'file X ships Y' claim in the corpus against src/.
- `backport_sweep.py` (~1721 tok, huge) — Backport v2.9.0 audit fixes to every prior v2.x release as .post1.
- `build_model_card.py` (~5526 tok, huge) — Generate the HuggingFace model-card README for mind-mem-4b.
- `build_source_corpus.py` (~4473 tok, huge) — Build a source-only MCP contract corpus.
- `_causal_lm_import.py` (~493 tok, medium) — Import the shared causal loader from a checkout or a deployed RunPod file."""
- `CORPUS_HASH_v3.11.0` (~21 tok, tiny) — 02b3ba6a1433e25bdbefe3cebf992ca961734850d1e3550e9496905abbadb3b7  build_corpus.p
- `CORPUS_HASH_v3.12.0-fullft` (~21 tok, tiny) — 568d1559631a590e44eeec6716081b4534a40ab5f3047feb622cc225ead9ad01  build_corpus.p
- `eval_harness.py` (~8828 tok, huge) — Eval harness for mind-mem-4b.
- `eval_holdout.py` (~2551 tok, huge) — Held-out paraphrase eval set — runs AFTER training, BEFORE ship.
- `eval_receipt.py` (~6551 tok, huge) — Content-addressed receipts binding a 4B evaluation report to its inputs.
- `export_gguf.py` (~1769 tok, huge) — Export the trained model to GGUF for Ollama / LM Studio / llama.cpp.
- `HF_MODEL_CARD_v4.md` (~3177 tok, huge) — mind-mem-4b v4.1.1
- `merge_and_eval_v4.1.0.py` (~1488 tok, large) — Post-Kaggle: pull LoRA adapter, merge with v4.0.0-base, eval 131 probes.
- `Modelfile.v3.9.0` (~389 tok, medium) — FROM /data/checkpoints/mm-workspace/train-output/mind-mem-4b-Q4_K_M.gguf
- `Modelfile.v4.0.0` (~576 tok, large) — FROM /data/checkpoints/mm-workspace/train-output/mind-mem-4b-Q4_K_M.gguf
- `Modelfile.v4.1.0` (~395 tok, medium) — FROM /data/checkpoints/mm-workspace/gguf-v4.1.0/mind-mem-4b-v4.1.0-Q4_K_M.gguf
- `Modelfile.v4.1.1` (~440 tok, medium) — FROM /data/checkpoints/mm-workspace/gguf-v4.1.1/mind-mem-4b-v4.1.1-Q4_K_M.gguf
- `pod_host_key.py` (~1004 tok, large) — Pin the SSH host keys of a training pod before the first login.
- `post_train_chain.sh` (~1325 tok, large) — Post-training chain: wait for deploy → verify scp + SHA256 + pod-destroy markers → run eval.
- `post_train_pipeline.sh` (~611 tok, large) — Post-training pipeline for mind-mem-4b v3.9.2 (augmented-corpus retrain).
- `qlora_local_3080.py` (~1176 tok, large) — Local QLoRA fallback on RTX 3080 (10GB VRAM).
- `qwen35_text_config_control.py` (~1075 tok, large) — Offline smoke control for the Qwen3.5 composite-config adapter.
- `README.md` (~1383 tok, large) — mind-mem training pipeline
- `resume_pod_train.sh` (~3815 tok, huge) — Recovery: wake the training pod, reinstall deps (the image layer is
- `RETRAIN_v3.9.0.md` (~1405 tok, large) — mind-mem-4b — v3.9.0 retrain plan
- `runpod_deploy.py` (~7170 tok, huge) — End-to-end RunPod driver for full-FT on an explicitly configured base.
- `runpod_full_ft.py` (~2677 tok, huge) — Full fine-tune of Qwen3.5-4B on RunPod (A100/H100) for mind-mem-4b.
- `ship_gguf_ollama_v4.1.0.py` (~1754 tok, huge) — GGUF + Ollama shipper for mind-mem-4b v4.1.0.
- `ship_gguf_ollama_v4.1.1.py` (~1804 tok, huge) — GGUF + Ollama shipper for mind-mem-4b v4.1.1.
- `source-corpus.md` (~485 tok, medium) — Source MCP contract corpus (preparation only)
- `spend_guard.py` (~3348 tok, huge) — spend_guard — launch approval checks and operator run records.
- `training_readiness_manifest.py` (~3424 tok, huge) — Create a deterministic, source-bound training-readiness manifest.
- `train_qlora.py` (~1433 tok, large) — QLoRA fine-tune for mind-mem-4b on the harvested corpus.
- `upload_to_hf.py` (~6912 tok, huge) — Push the retrained checkpoint + model card to star-ga/mind-mem-4b.
- `V4_RETRAIN_TODO.md` (~2361 tok, huge) — v4 Retrain — Probe Honesty TODO
### `web/app/console/`

- `page.tsx` (~1169 tok, large) — Tolerate missing endpoint — show single-tenant UI.
### `web/app/`

- `layout.tsx` (~168 tok, small)
- `page.tsx` (~1126 tok, large)
### `web/app/session/`

- `route.ts` (~279 tok, medium)
### `web/app/v1/[...path]/`

- `route.ts` (~1902 tok, huge) — 8080 matches `mm serve --port`'s default. The previous 18795 pointed at a port
### `web/components/`

- `ConsoleSignIn.tsx` (~303 tok, medium)
- `FactList.tsx` (~276 tok, medium)
- `GraphView.tsx` (~1098 tok, large) — than treating "not computed" as "no edges".
- `TenantSwitcher.tsx` (~839 tok, large) — HeadersInit can be a Headers, a [string, string][], or a Record.
- `TimelineView.tsx` (~299 tok, medium)
### `web/`

- `eslint.config.mjs` (~196 tok, small) — // Flat ESLint config for the web console.
- `.gitignore` (~24 tok, tiny) — node_modules/
### `web/lib/`

- `api.ts` (~1011 tok, large) — adapter does not derive relations, and asserting an empty graph would be a claim it
- `console-session.ts` (~770 tok, large)
### `web/`

- `next.config.ts` (~123 tok, small) — mind-mem-web is a thin client — the REST API lives on the
- `package.json` (~267 tok, medium) — Keys: name, version, private, description, license
- `README.md` (~1016 tok, large) — MIND-Mem web console
### `web/scripts/`

- `serve.mjs` (~257 tok, medium) — // Start Next.js with a console token. `package.json` names the loopback address
### `web/tests/`

- `console-proxy.test.mjs` (~1263 tok, large) — // The console proxy adds the API token to what it forwards, so a caller proves 
### `web/`

- `tsconfig.json` (~159 tok, small) — Keys: compilerOptions, include, exclude
### `web/vendor/minimatch-v3-compat/`

- `index.js` (~87 tok, small) — minimatch 3 exported a callable function; 11 exports named members. Keep the old shape, run the patched code.
- `package.json` (~86 tok, small) — Keys: name, version, private, description, main

---
*Generated by `anatomy 1.0.0`. Edit descriptions manually — re-run preserves structure.*
