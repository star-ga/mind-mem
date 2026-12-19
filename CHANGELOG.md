# Changelog

All notable changes to MIND-Mem are documented in this file.

This file is an index, written by `scripts/changelog_index.py`. Do not edit it
by hand: each change is one new file under
[`changelog/unreleased/`](changelog/unreleased/README.md), as
[docs/changelog-format.md](docs/changelog-format.md) describes.

## [Unreleased]

Entries for the next release: [changelog/unreleased/](changelog/unreleased/README.md).

## [5.0.4] - 2026-09-15

Release notes: [changelog/v5.0.4.md](changelog/v5.0.4.md).

## Older releases

| Release |
| --- |
| [\[5.0.3\] - 2026-09-14](changelog/v5.0.3.md) |
| [\[5.0.2\] - 2026-09-13](changelog/v5.0.2/part-1.md) |
| [\[5.0.1\] - 2026-09-01](changelog/v5.0.1.md) |
| [\[5.0.0\] - 2026-09-01](changelog/v5.0.0/part-1.md) |
| [\[4.10.0\] - 2026-08-27](changelog/v4.10.0.md) |
| [v4.9.1 — feedback→success bench (completes Group I recall-quality)](changelog/v4.9.1.md) |
| [v4.9.0 — self-update (`mm self-update` + opt-in auto-update)](changelog/v4.9.0.md) |
| [v4.8.0 — recall-sufficiency score (Group I)](changelog/v4.8.0.md) |
| [v4.7.0 — per-hit feedback-quality credit (Group I)](changelog/v4.7.0.md) |
| [v4.6.0 — recall validity gate (flag-gated four-criteria demotion)](changelog/v4.6.0.md) |
| [v4.5.0 — hybrid-recall noise fix + OKF v0.2 interop + OpenClaw hook repair](changelog/v4.5.0.md) |
| [v4.4.0 — Recall attestation + LoCoMo benchmark + typed knowledge-graph edges](changelog/v4.4.0.md) |
| [v4.3.1 — Honor `OLLAMA_HOST` / configurable ollama endpoint so central-ollama fleet deployments work](changelog/v4.3.1.md) |
| [v4.3.0 — Knowledge-graph wiring: corpus→KG extraction (HITL), opt-in KG-fusion recall, capability-scoped edge writes](changelog/v4.3.0.md) |
| [v4.2.4 — Roadmap batch: codepoint sanitization, provenance-rich blocks, controlled vocabularies, auto-index](changelog/v4.2.4.md) |
| [v4.2.3 — Postgres hybrid recall actually engages the pgvector leg (+ honest labels)](changelog/v4.2.3.md) |
| [v4.2.2 — release hygiene: version-string consistency + mypy typecheck](changelog/v4.2.2.md) |
| [v4.2.1 — fix a Postgres connection-pool thread leak in the MCP server](changelog/v4.2.1.md) |
| [v4.2.0 — tool-output offload store (keep giant command logs out of agent context)](changelog/v4.2.0.md) |
| [v4.1.2 — log best-effort index-rebuild failure (no silent swallow)](changelog/v4.1.2.md) |
| [v4.1.1 — docs/badges/PyPI alignment](changelog/v4.1.1.md) |
| [v4.1.0 — recall workspace resolution + agent-to-agent comm](changelog/v4.1.0.md) |
| [v4.0.18 — Postgres backend parity (out-of-the-box on any backend)](changelog/v4.0.18.md) |
| [v4.0.17 — Security hardening (crypto labeling, file perms, signing/parser/gRPC)](changelog/v4.0.17.md) |
| [v4.0.16 — Postgres correctness + governance concurrency + recall-ranking fixes](changelog/v4.0.16.md) |
| [v4.0.15 — the model project backend + token rotation + time-bounded recall + companion-tools + N-08/T-007](changelog/v4.0.15.md) |
| [v4.0.14 — ROADMAP honesty pass + audit headers + federation peer allowlist](changelog/v4.0.14.md) |
| [v4.0.13 — code-scanning alerts #191/#192 + windowed extract_facts + DX polish](changelog/v4.0.13.md) |
| [v4.0.12 — build_index perf fix (#530) + Windows CI green](changelog/v4.0.12.md) |
| [v4.0.11 — security: resolve code-scanning alerts #181–#189](changelog/v4.0.11.md) |
| [v4.0.10 — Correctness & robustness fixes](changelog/v4.0.10.md) |
| [v4.0.9 — Predicate.register() runtime API + CI matrix fully green](changelog/v4.0.9.md) |
| [v4.0.8 — Close 4 open issues (#526–#529) + CI stress markers](changelog/v4.0.8.md) |
| [v4.0.7 — Fix test_failure_increments_failure_counter (test-only)](changelog/v4.0.7.md) |
| [v4.0.6 — PyPI badge alignment + CI green (no code changes)](changelog/v4.0.6.md) |
| [v4.0.5 — Docs/badges aligned + release workflow idempotent](changelog/v4.0.5.md) |
| [v4.0.4 — PyPI README logo fix (docs-only)](changelog/v4.0.4.md) |
| [v4.0.3 — PG-backed recall pipeline fix](changelog/v4.0.3.md) |
| [v4.0.2 — Security + correctness audit (46 findings)](changelog/v4.0.2.md) |
| [v4.0.1 — Federation wire transport](changelog/v4.0.1.md) |
| [v4.0.0 — Cognitive kernel, knowledge graph, resilience suite, observability](changelog/v4.0.0.md) |
| [v3.12.1 — mind-mem-4b v3.12.0-fullft (95/95 patched eval)](changelog/v3.12.1.md) |
| [v3.12.0 — Strict quality gate, lineage staleness wiring, red-team CI](changelog/v3.12.0.md) |
| [v3.11.1 — B101 hardening + ACL whitelist backfill](changelog/v3.11.1.md) |
| [v3.11.0 — Quality Gates, Typed Lineage, Recall Explainability](changelog/v3.11.0.md) |
| [v3.10.8 — `mm doctor` SQL injection hardening (GHAS B608 #177-178)](changelog/v3.10.8.md) |
| [v3.10.7 — `mm doctor` for backend-drift diagnosis + repair](changelog/v3.10.7.md) |
| [v3.10.6 — `mm install-model` hardening (security audit findings)](changelog/v3.10.6.md) |
| [v3.10.5 — fix `# noqa` → `# nosec` for Bandit/GHAS](changelog/v3.10.5.md) |
| [v3.10.4 — `mm install-model` security hardening (GHAS alerts #165-171)](changelog/v3.10.4.md) |
| [v3.10.3 — `mm install-model` + GGUF on HuggingFace](changelog/v3.10.3.md) |
| [v3.10.2 — Canonical Memory Protocol injected on `mm install-all`](changelog/v3.10.2.md) |
| [v3.10.1 — Vibe (Mistral CLI) MCP auto-wire](changelog/v3.10.1.md) |
| [v3.10.0 — `mind-mem-4b` perfect (6/6 eval) + corpus/eval audit pipeline](changelog/v3.10.0.md) |
| [v3.9.1 — Doc alignment + retrain tooling for the v3.9 surface](changelog/v3.9.1.md) |
| [v3.9.0 — MCP wrapping for v3.9 walkthrough/persona + hash-of-code loop closure](changelog/v3.9.0.md) |
| [v3.9.0 — HTTP transport + replicated postgres routing](changelog/v3.9.0.md) |
| [3.8.14 (2026-05-03)](changelog/v3.8.14.md) |
| [3.8.13 (2026-05-03)](changelog/v3.8.13.md) |
| [3.8.12 (2026-05-03)](changelog/v3.8.12.md) |
| [3.8.11 (2026-05-02)](changelog/v3.8.11.md) |
| [3.8.10 (2026-05-02)](changelog/v3.8.10.md) |
| [3.8.9 (2026-05-02)](changelog/v3.8.9.md) |
| [3.8.8 (2026-05-02)](changelog/v3.8.8.md) |
| [3.8.7 (2026-05-02)](changelog/v3.8.7.md) |
| [3.8.6 (2026-05-02)](changelog/v3.8.6.md) |
| [3.8.5 (2026-05-02)](changelog/v3.8.5.md) |
| [3.8.4 (2026-05-02)](changelog/v3.8.4.md) |
| [3.8.3 (2026-05-02)](changelog/v3.8.3.md) |
| [3.8.2 (2026-05-02)](changelog/v3.8.2.md) |
| [3.8.1 (2026-05-02)](changelog/v3.8.1.md) |
| [3.8.0 (2026-05-02)](changelog/v3.8.0.md) |
| [3.7.0 (2026-05-01)](changelog/v3.7.0.md) |
| [3.6.9 (2026-04-22)](changelog/v3.6.9.md) |
| [3.6.5 (2026-04-22)](changelog/v3.6.5.md) |
| [3.6.4 (2026-04-22)](changelog/v3.6.4.md) |
| [3.6.3 (2026-04-22)](changelog/v3.6.3.md) |
| [3.6.2 (2026-04-22)](changelog/v3.6.2.md) |
| [3.6.1 (2026-04-22)](changelog/v3.6.1.md) |
| [3.6.0 (2026-04-22)](changelog/v3.6.0.md) |
| [3.4.2 (2026-04-22)](changelog/v3.4.2.md) |
| [3.4.1 (2026-04-22)](changelog/v3.4.1.md) |
| [3.4.0 (2026-04-22)](changelog/v3.4.0.md) |
| [3.3.0 (2026-04-21)](changelog/v3.3.0.md) |
| [3.2.1 (2026-04-20)](changelog/v3.2.1.md) |
| [3.2.0 (2026-04-20)](changelog/v3.2.0.md) |
| [3.1.9 (2026-04-18)](changelog/v3.1.9.md) |
| [3.1.8 (2026-04-18)](changelog/v3.1.8.md) |
| [3.1.7 (2026-04-18)](changelog/v3.1.7.md) |
| [3.1.6 (2026-04-18)](changelog/v3.1.6.md) |
| [3.1.5 (2026-04-18)](changelog/v3.1.5.md) |
| [3.1.4 (2026-04-18)](changelog/v3.1.4.md) |
| [3.1.3 (2026-04-18)](changelog/v3.1.3.md) |
| [3.1.2 (2026-04-18)](changelog/v3.1.2.md) |
| [3.1.1 (2026-04-15)](changelog/v3.1.1.md) |
| [3.1.0 (2026-04-14)](changelog/v3.1.0.md) |
| [3.0.0 (2026-04-13)](changelog/v3.0.0.md) |
| [2.10.0 (2026-04-13)](changelog/v2.10.0.md) |
| [2.9.0 (2026-04-13)](changelog/v2.9.0.md) |
| [2.8.2 (2026-04-13)](changelog/v2.8.2.md) |
| [2.8.1 (2026-04-13)](changelog/v2.8.1.md) |
| [2.8.0 (2026-04-13)](changelog/v2.8.0.md) |
| [2.7.0 (2026-04-13)](changelog/v2.7.0.md) |
| [2.6.0 (2026-04-13)](changelog/v2.6.0.md) |
| [2.5.0 (2026-04-13)](changelog/v2.5.0.md) |
| [2.4.0 (2026-04-13)](changelog/v2.4.0.md) |
| [2.3.0 (2026-04-13)](changelog/v2.3.0.md) |
| [2.2.0 (2026-04-13)](changelog/v2.2.0.md) |
| [2.1.0 (2026-04-13)](changelog/v2.1.0.md) |
| [2.0.0 (2026-04-13)](changelog/v2.0.0.md) |
| [2.0.0rc1 (2026-04-13)](changelog/v2.0.0rc1.md) |
| [2.0.0b1 (2026-04-13)](changelog/v2.0.0b1.md) |
| [2.0.0a3 (2026-04-13)](changelog/v2.0.0a3.md) |
| [2.0.0a2 (2026-04-13)](changelog/v2.0.0a2.md) |
| [2.0.0a1 (2026-04-05)](changelog/v2.0.0a1.md) |
| [1.9.1 (2026-03-06)](changelog/v1.9.1.md) |
| [1.9.0 (2026-03-05)](changelog/v1.9.0.md) |
| [1.8.2 (2026-03-04)](changelog/v1.8.2.md) |
| [1.8.1 (2026-02-27)](changelog/v1.8.1.md) |
| [1.8.0 (2026-02-27)](changelog/v1.8.0.md) |
| [1.7.3 (2026-02-27)](changelog/v1.7.3.md) |
| [1.7.2 (2026-02-27)](changelog/v1.7.2.md) |
| [1.7.1 (2026-02-25)](changelog/v1.7.1.md) |
| [1.7.0 (2026-02-23)](changelog/v1.7.0.md) |
| [1.6.0 (2026-02-22)](changelog/v1.6.0.md) |
| [1.5.1 (2026-02-22)](changelog/v1.5.1.md) |
| [1.5.0 (2026-02-22)](changelog/v1.5.0.md) |
| [1.4.1 (2026-02-22)](changelog/v1.4.1.md) |
| [1.4.0 (2026-02-22)](changelog/v1.4.0.md) |
| [1.3.0 (2026-02-22)](changelog/v1.3.0.md) |
| [1.2.0 (2026-02-22)](changelog/v1.2.0.md) |
| [1.1.2 (2026-02-22)](changelog/v1.1.2.md) |
| [1.1.1 (2026-02-22)](changelog/v1.1.1.md) |
| [1.1.0 (2026-02-22)](changelog/v1.1.0.md) |
| [1.0.7 (2026-02-21)](changelog/v1.0.7.md) |
| [1.0.6 (2026-02-21)](changelog/v1.0.6.md) |
| [1.0.5 (2026-02-19)](changelog/v1.0.5.md) |
| [1.0.4 (2026-02-19)](changelog/v1.0.4.md) |
| [1.0.3 (2026-02-19)](changelog/v1.0.3.md) |
| [1.0.2 (2026-02-18)](changelog/v1.0.2.md) |
| [Pre-fork History (inherited from mem-os)](changelog/pre-fork.md) |
