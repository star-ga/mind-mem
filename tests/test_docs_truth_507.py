# Copyright 2026 STARGA, Inc.
"""Public sentences that have to match the v5.0.6 tree.

Each test pins a fact in the source and the sentence that has to agree
with it. Before the edit, the sentence was false, so the test was red
on tag v5.0.6.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def between(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    stop = text.index(end, begin + len(start))
    return text[begin:stop]


def test_grpc_audit_headers_are_on_the_call_path() -> None:
    grpc = read("src/mind_mem/api/grpc_server.py")
    assert "def audit_context_from_metadata" in grpc
    assert grpc.count("with bind_call_context(context):") == 3
    federation = read("src/mind_mem/v4/federation_client.py")
    assert "outbound_audit_headers()" in federation
    group_d = between(read("ROADMAP.md"), "### Group D — Network hardening", "### Group B — Knowledge graph")
    assert "gRPC parity TODO" not in group_d
    assert "audit_context_from_metadata" in group_d
    assert "bind_call_context" in group_d


def test_sdk_publication_separates_npm_from_a_go_pseudo_version() -> None:
    package = json.loads(read("sdk/js/package.json"))
    assert package["name"] == "@star-ga/mind-mem-client"
    assert package["private"] is True
    assert "module github.com/star-ga/mind-mem/sdk/go/v5" in read("sdk/go/go.mod")
    release = read("sdk/release/README.md")
    assert "2026-09-15" in release
    assert "pseudo-version" in release
    road = read("ROADMAP.md")
    assert "are not published to npm or as a Go" not in road
    assert road.count("@star-ga/mind-mem-client") >= 2
    assert road.count("source pseudo-version") >= 2
    status = read("docs/status.md")
    assert "registry publication pending" in status
    assert "tagged SDK release pending" in status


def test_four_b_retrain_is_deferred() -> None:
    card = read("train/HF_MODEL_CARD_v4.md")
    assert "base_model: Qwen/Qwen3.5-4B" in card
    assert "83 tools" in card
    corpus = read("train/source-corpus.md")
    assert "PREPARATION_ONLY" in corpus
    assert "independent_evaluation: NOT_ESTABLISHED" in corpus
    assert "107-symbol" in corpus
    status = read("docs/status.md")
    assert "Deferred until after the Pure-MIND port" in status
    road = read("ROADMAP.md")
    assert "in progress since early October" not in road
    heading = between(road, "### Model — retrained `mind-mem-4b`", "### Governance — content-category")
    assert "deferred until after the Pure-MIND port" in heading
    assert "Qwen/Qwen3.5-4B" in heading
    assert "100% on every gate" in heading


def test_anticipation_cache_imports_the_novel_term_gate() -> None:
    prefetch = read("src/mind_mem/prefetch.py")
    assert "evaluate_stems" in prefetch
    assert "from .novel_term_gate import" in prefetch
    recall = read("src/mind_mem/mcp/tools/recall.py")
    assert "from mind_mem.prefetch import" in recall
    core = read("src/mind_mem/_recall_core.py")
    assert "from .prefetch import anticipation_generation_identity" in core
    gate = read("src/mind_mem/novel_term_gate.py")
    assert "DEFAULT_NOVEL_RATIO_THRESHOLD: Final = 0.45" in gate
    assert "DEFAULT_MIN_CORPUS_STEMS: Final = 200" in gate
    road = read("ROADMAP.md")
    assert "39 call sites" not in road
    assert "nothing\n      imports it yet" not in road
    assert "evaluate_stems" in road


def test_edge_grounded_chat_keeps_non_graph_hits() -> None:
    src = read("src/mind_mem/edge_grounded_answer.py")
    assert "GAP_SINGLE_SOURCE_CLAIM = " in src
    assert "def build_context(" in src
    assert "def answer(" in src
    assert len(src.splitlines()) == 625
    assert '"graph-answer"' in read("src/mind_mem/mm_cli.py")
    chat = read("src/mind_mem/chat_memory.py")
    assert "cite the supporting document id, not the edge id" in chat
    assert "base_hits = tuple(" in chat
    assert "graph_seed" in read("src/mind_mem/mcp/tools/chat.py")
    item = between(read("ROADMAP.md"), "- [~] **Edge-grounded recall", "- [x] **Edge confidence")
    assert "is not wired" not in item
    assert "557 lines" not in item
    assert "625 lines" in item
    assert "non-graph recall hits" in item
    assert "answer only from those" in item


def test_predicate_widening_shipped_and_backfill_stays_open() -> None:
    body = between(read("src/mind_mem/knowledge_graph.py"), "class Predicate(str, Enum):", "def from_str")
    names = [line.split("=")[0].strip() for line in body.splitlines() if '= "' in line]
    assert names[-5:] == ["MEMBER_OF", "JUSTIFIED_BY", "OWNED_BY", "EVIDENCED_BY", "SAME_AS"]
    assert len(names) == 15
    assert "gs1-9c14774a8026" in read("src/mind_mem/knowledge_graph.py")
    status = between(read("ROADMAP.md"), "- **Status:** Wiring landed", "### v3.2.x trailing")
    assert "predicate-vocabulary widening" not in status
    assert "same_as" in status
    assert "live-corpus backfill" in status
    assert "- [ ] **Run the backfill over the live corpus**" in read("ROADMAP.md")


def test_token_rotation_grace_expires_on_the_transport() -> None:
    expiry = read("src/mind_mem/token_expiry.py")
    assert 'EXPIRY_KEY = "exp"' in expiry
    assert "def active_token_values" in expiry
    cli = read("src/mind_mem/mm_cli.py")
    assert "|exp={expiry}" in cli or '"|exp="' in cli or "|exp=" in cli
    assert "active_token_values" in read("src/mind_mem/http_transport.py")
    item = between(read("ROADMAP.md"), "- [x] **Token rotation primitive**", "### Cross-cutting")
    assert "ADVISORY" not in item
    assert "never timestamps" not in item
    assert "|exp=<epoch>" in item
    assert "active_token_values" in item
    assert "shell_final" in item


def test_sizing_summary_drops_work_that_already_shipped() -> None:
    summary = between(read("ROADMAP.md"), "**Sizing summary**", "## v1.0.6 — Hybrid Retrieval")
    for shipped in ("audit headers", "peer allowlist", "token rotation", "mm view", "anticipation cache"):
        assert shipped in summary
    assert "Still open from that list" in summary
    assert "Pinecone and Weaviate" in summary
    assert "Pure-MIND port" in summary
    assert "ship-this-month" not in summary
    assert "- **Small" not in summary
    declined = read("ROADMAP.md")
    assert "~~**mTLS for service-to-service**" in declined
    assert "~~**Kubernetes operator" in declined


def test_reachability_baseline_lists_six_unwired_modules() -> None:
    lines = [line.split("#", 1)[0].strip() for line in read("scripts/reachability_baseline.txt").splitlines() if line.strip()]
    assert lines == [
        "api.grpc_server",
        "governance_raft",
        "memory_mesh",
        "storage.sharded_pg",
        "tenant_audit",
        "turbo_quant",
    ]
    note = between(read("ROADMAP.md"), "5.0.0 / 5.0.1", "Two consequences")
    assert "remaining 6 are deliberately unwired" in note
    sweep = between(read("ROADMAP.md"), "## Reachability sweep", "Three deletions were WRONG")
    assert "is now **empty**" not in sweep
    assert "lists six modules" in sweep
    for name in lines:
        assert name in sweep


def test_provenance_acceptance_stays_open() -> None:
    policy = read("src/mind_mem/compliance/provenance_policy.py")
    assert 'PROVENANCE_FIELDS: tuple[str, ...] = ("ActorId", "ActorRole", "SessionId", "ToolId", "Purpose")' in policy
    assert "POLICY_REQUIRED" in policy
    assert len(policy.splitlines()) == 196
    assert "def _check_provenance" in read("src/mind_mem/governance_gate.py")
    group_e = between(read("ROADMAP.md"), "- [~] **Provenance-rich blocks**", "- [x] **Time-bounded")
    assert "Complete transport/backend acceptance remains open" in group_e
    later = between(read("ROADMAP.md"), "### E. Compliance-sensitive", "### G. Observability")
    assert "- [~] **Provenance-rich blocks**" in later
    assert "- [x] **Provenance-rich blocks**" not in later
    assert "193 lines" not in later
    assert "transport/backend acceptance remains open" in later


def test_niah_250_cell_package_is_committed() -> None:
    manifest = json.loads(read("benchmarks/repro/niah/manifest.json"))
    assert manifest["headline"]["as_text"] == "250/250"
    assert manifest["headline_claim"] is True
    assert manifest["pinned"]["repo_commit"] == "acb5a8ba6574b70ce92f8b5c344f5ec6c928db95"
    metrics = json.loads(read("benchmarks/repro/niah/metrics.json"))
    assert metrics["headline"]["passed"] == 250
    assert metrics["integrity"]["rows"] == 250
    assert len(read("benchmarks/repro/niah/raw.ndjson").splitlines()) == 250
    road = between(read("ROADMAP.md"), "**Publish artifact-backed headline numbers**", "(b) a LoCoMo")
    assert "benchmarks/repro/niah/" in road
    assert "acb5a8ba6574b70ce92f8b5c344f5ec6c928db95" in road
    assert "the runs are not" not in road
    assert "(c) an independent third-party rerun" in read("ROADMAP.md")
    status = read("benchmarks/STATUS.md")
    assert "no full-matrix repro package has ever been committed" not in status
    assert "acb5a8ba6574b70ce92f8b5c344f5ec6c928db95" in status
    assert "headline_claim: false" in status or "headline_claim" in status


def test_block_tier_tags_are_memory_tier() -> None:
    src = read("src/mind_mem/memory_tiers.py")
    assert "WORKING = 1" in src
    assert "SHARED = 2" in src
    assert "LONG_TERM = 3" in src
    assert "VERIFIED = 4" in src
    for rel in ("src/mind_mem/tiered_memory.py", "src/mind_mem/tier_recall.py", "src/mind_mem/v4/tier_memory.py"):
        assert not (ROOT / rel).exists()
    line = between(read("ROADMAP.md"), "- [x] **Block-tier tags**", "- [x] **Cognitive Mind Kernel**")
    assert "hot/warm/cold" not in line
    assert "MemoryTier" in line
    assert "RA.0 deleted" in line
    ra0 = between(read("ROADMAP.md"), "**RA.0 — one tier axis**", "**RA.1 — served-set ledger**")
    assert "tiered_memory.py" in ra0 and "deleted" in ra0


def test_live_tier_ladder_matches_default_policies() -> None:
    src = read("src/mind_mem/memory_tiers.py")
    assert "ttl_hours=24.0 * 7" in src
    assert "max_idle_hours=24.0 * 14" in src
    assert "max_idle_hours=24.0 * 60" in src
    assert "max_idle_hours=24.0 * 180" in src
    assert "min_confidence=0.9" in src
    section = between(read("ROADMAP.md"), "### 4-Tier Memory Consolidation", "### Agent Hook Auto-Capture")
    assert "(Episodic)" not in section
    assert "(Semantic)" not in section
    assert "(Procedural)" not in section
    assert "TTL 30 days" not in section
    assert "`24 * 7`" in section
    assert "MemoryTier.VERIFIED" in section
    assert "- [ ] **Ebbinghaus strength decay**" in section


def test_vault_sync_status_and_watch_stay_open() -> None:
    cli = read("src/mind_mem/mm_cli.py")
    window = between(cli, 'sub.add_parser("vault"', "p_lineage = sub.add_parser")
    assert 'add_parser(\n        "scan"' in window or 'add_parser("scan"' in window
    assert '"write"' in window
    assert '"status"' not in window
    assert '"watch"' not in window
    assert '"sync"' not in window
    assert "def _cmd_vault_scan" in cli
    assert "def vault_sync(" in read("src/mind_mem/mcp/tools/agent.py")
    assert "conflict_policy" not in read("src/mind_mem/init_workspace.py")
    section = between(read("ROADMAP.md"), "## v2.7.0", "## v3.0.0")
    assert "all boxes checked" not in section
    assert "- [ ] **Vault scanner**" in section
    assert "- [ ] **`mm vault status`**" in section
    assert "- [ ] **`mm vault watch`**" in section
    assert "- [ ] **Obsidian plugin" in section
    assert "- [~] **`vault_sync` MCP tool**" in section
    assert "- [ ] **Post-session capture**" in section
    assert "mm capture --stdin" in section
    assert "mm hook install" not in section
    assert "--quiet" not in section
    reference = between(read("docs/cli-reference.md"), "## Vault subcommands", "## Skill subcommands")
    assert "`mm vault scan" in reference
    assert "`mm vault write" in reference
    assert "vault status" not in reference
    setup = read("docs/setup.md")
    assert '"conflict_policy"' not in setup
    assert "mm vault scan" in setup


def test_roadmap_records_source_version_5_0_6() -> None:
    assert 'version = "5.0.6"' in read("pyproject.toml")
    assert "## [5.0.5] - 2026-12-24" in read("CHANGELOG.md")
    header = between(read("ROADMAP.md"), "## Current source and publication", "The source includes, since 5.0.4")
    assert "**Source: v5.0.6.**" in header
    assert "v5.0.5 (2026-12-24, `CHANGELOG.md`)" in header
    assert "mind-mem/5.0.4" not in header
    assert "Source: v5.0.5" not in header


def test_configuration_defaults_match_init_and_the_model_pin() -> None:
    assert "2708803840" in read("src/mind_mem/model_pin.py")
    init = read("src/mind_mem/init_workspace.py")
    assert '"version": _pkg_version' in init
    assert '"backend": "bm25"' in init
    schema = read("src/mind_mem/schema_version.py")
    assert 'CURRENT_SCHEMA_VERSION = "2.1.0"' in schema
    assert 'config.get("schema_version", config.get("version", "1.0.0"))' in schema
    extractor = read("src/mind_mem/llm_extractor.py")
    assert '"model": "qwen3.5:9b"' in extractor
    assert '"backend": "auto"' in extractor
    assert '["ollama", "mindllm", "vllm", "openai-compatible", "llama-cpp", "transformers"]' in extractor
    doc = read("docs/configuration.md")
    assert '"version": "4.4.0"' not in doc
    assert '"version": "5.0.6"' in doc
    assert '"backend": "scan"' not in doc
    assert '| `version` | string | `"5.0.6"` |' in doc
    assert "| `schema_version` | string | absent |" in doc
    assert "| `extraction.enabled` | bool | `false` |" in doc
    assert '| `extraction.model` | string | `"qwen3.5:9b"` |' in doc
    assert '| `extraction.backend` | string | `"auto"` |' in doc
    assert "mindllm" in doc
    assert "2,708,803,840" in doc
    assert "2.6GB" not in doc
    cli = read("src/mind_mem/mm_cli.py")
    assert "~2.5GB" not in cli
    assert "~2.7 GB" in cli
    reference = read("docs/cli-reference.md")
    assert "~2.5GB" not in reference
    assert "~2.7 GB" in reference
    setup = read("docs/setup.md")
    assert "workspace_path" not in setup
    assert '"version": "5.0.6"' in setup
    assert "missing-key default is `auto`" in setup


def test_mcp_pages_use_the_tool_argument_names() -> None:
    recall = read("src/mind_mem/mcp/tools/recall.py")
    assert "def recall(" in recall
    assert 'backend: str = "auto"' in recall
    assert "def prefetch(" in recall
    assert "def retrieval_diagnostics(last_n: int = 50, max_age_days: int = 7)" in recall
    assert "def intent_classify(query: str)" in recall
    governance = read("src/mind_mem/mcp/tools/governance.py")
    assert "def propose_update(" in governance
    assert "block_type: str" in governance
    assert 'r"^P-\\d{8}-\\d{3}$"' in governance
    assert 'def rollback_proposal(receipt_ts: str, reason: str = "")' in governance
    assert "def category_summary(topic: str, limit: int = 3)" in read("src/mind_mem/mcp/tools/benchmark.py")
    assert "def get_mind_kernel(name:" in read("src/mind_mem/mcp/tools/kernels.py")
    assert (ROOT / "mind" / "bm25.mind").is_file()
    assert not (ROOT / "mind" / "bm25f_score.mind").exists()
    usage = read("docs/usage.md")
    assert "prefetch(signals, limit)" in usage
    assert "propose_update(block_type, statement, rationale, tags)" in usage
    assert "rollback_proposal(receipt_ts, reason)" in usage
    assert "retrieval_diagnostics(last_n, max_age_days)" in usage
    assert "category_summary(topic, limit)" in usage
    assert "mm capture" not in usage
    assert "--quiet" not in usage
    examples = read("docs/mcp-tool-examples.md")
    for gone in ("kernel_name", "prop-abc123", "bm25f_score", '"alpha"', '"operation"', "0.92"):
        assert gone not in examples
    assert '"_id"' in examples
    assert "0.25" in examples
    assert '"name": "bm25"' in examples
    assert '"receipt_ts"' in examples
    assert "P-20260215-001" in examples
    assert "fts_index_exists" in examples
    assert "include_metadata` defaults to false" in examples


def test_status_extractor_names_the_auto_backends() -> None:
    extractor = read("src/mind_mem/llm_extractor.py")
    order = '["ollama", "mindllm", "vllm", "openai-compatible", "llama-cpp", "transformers"]'
    assert order in extractor
    assert '"model": "qwen3.5:9b"' in extractor
    assert '"backend": "auto"' in extractor
    status = read("docs/status.md")
    assert "exllamav2" not in status
    assert "ollama, mindllm, vllm, openai-compatible, llama-cpp, then transformers" in status
    assert "Missing keys use `backend` `auto` and `model` `qwen3.5:9b`" in status
