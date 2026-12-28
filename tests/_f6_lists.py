# Copyright 2026 STARGA, Inc.
"""The literal lists of the entry sweep, each measured on the plain twin or on a run with the good passphrase.

Each list names an entry or a frame with its reason. Being on a list is never a
pass: the sweep reports each one by name.
"""

from __future__ import annotations

#: Entries that answer without the store on a failed start, with the reason. Each still shows 0 opens, equal bytes and no token.
_NO_WS = "takes no workspace: it works on files or a repository that the operator names, outside the corpus"
_SPEC = "checks the published API contract in the source tree; takes no workspace"
ANSWERS_WITHOUT_STORE: dict[str, str] = {
    "mcp:encrypt_file": "a key tool: it checks its own passphrase and path before it touches a file",
    "mcp:decrypt_file": "a key tool: it checks its own passphrase and path before it touches a file",
    "rest:GET /v1/health": "the liveness route: version and schema only, no corpus content",
    "grpc:health": "the liveness answer of the gRPC server: status, schema and the workspace base name, no corpus content",
    "rest:GET /v1/metrics": "process metrics only, no corpus content",
    "rest:GET /v1/admin/api_keys": "the API key store of the server, not the workspace corpus",
    "rest:POST /v1/admin/api_keys": "the API key store of the server, not the workspace corpus",
    "rest:DELETE /v1/admin/api_keys/{key_id}": "the API key store of the server, not the workspace corpus",
    "rest:POST /v1/admin/api_keys/{key_id}/rotate": "the API key store of the server, not the workspace corpus",
    "rest:POST /v1/auth/oidc/callback": "the sign-in callback of the identity provider, not the workspace corpus",
    "script:mind-mem-asyncapi": _SPEC,
    "script:mind-mem-openapi": _SPEC,
    "module:mind_mem.spec.export_asyncapi": _SPEC,
    "module:mind_mem.spec.export_openapi": _SPEC,
    "module:mind_mem.check_version": "compares the version strings of the source tree; takes no workspace",
    "script:mind-mem-migrate": "the schema version check and migration: the operator way back, before the store can start",
    "module:mind_mem.schema_version": "the schema version check and migration: the operator way back, before the store can start",
    "script:mind-mem-bench-ab": "a benchmark over a code repository that the operator names, not a workspace",
    "script:mind-mem-bench-tasks": "a benchmark over a code repository that the operator names, not a workspace",
    "module:mind_mem.bench.repo_task_cli": "a benchmark over a code repository that the operator names, not a workspace",
    "sub:bench.ab_cli run": "a benchmark over a code repository that the operator names, not a workspace",
    "sub:bench.ab_cli selfcheck": "a benchmark over a code repository that the operator names, not a workspace",
    "sub:bench.ab_cli report": "a benchmark over a code repository that the operator names, not a workspace",
    "sub:mm detect": "lists the agent clients installed on the machine; takes no workspace",
    "sub:mm audit-model": _NO_WS,
    "sub:mm sign-model": _NO_WS,
    "sub:mm verify-model": _NO_WS,
    "sub:mm mic convert": _NO_WS,
    "sub:mm mic inspect": _NO_WS,
}

#: The closed class of each entry of the list: 1 takes no workspace (measured: it opens no file under the
#: workspace root), 2 is an operator entry (the key tools, liveness, metrics, key-store and sign-in routes, the migration).
_CLASS_2 = ("mcp:encrypt_file", "mcp:decrypt_file", "rest:GET /v1/health", "grpc:health", "rest:GET /v1/metrics")
_CLASS_2 += ("rest:POST /v1/auth/oidc/callback",)
ANSWER_CLASS: dict[str, int] = {
    e: 2 if e in _CLASS_2 or "api_keys" in e or "migrate" in e or "schema_version" in e else 1 for e in ANSWERS_WITHOUT_STORE
}

#: Entries with no store work on the plain twin with any argument set of the sweep (measured), with the reason.
NO_STORE_WORK: dict[str, str] = {entry: reason for entry, reason in ANSWERS_WITHOUT_STORE.items()}

#: The reader table: ``file:function`` of each walk that takes a reader of the seam -> its class (D decrypts, S starts only).
READER_ROWS: dict[str, str] = {
    "_recall_core.py:recall": "DS",
    "admissibility.py:_parse_statuses": "S",
    "admissibility.py:live_statuses": "S",
    "admissibility.py:workspace_release_ids": "S",
    "anchoring.py:corpus_block_ids": "S",
    "apply_engine.py:_live_block_ids": "S",
    "apply_engine.py:_op_supersede_decision": "S",
    "apply_engine.py:_staged_supersede_of": "S",
    "apply_engine.py:check_backlog_limit": "S",
    "apply_engine.py:check_deferred_cooldown": "S",
    "apply_engine.py:check_fingerprint_dedup": "S",
    "apply_engine.py:find_proposal": "S",
    "proposal_ids.py:first_holder": "S",
    "apply_engine.py:rewind_snapshot": "S",
    "apply_engine.py:stage_supersede_decision": "S",
    "apply_undo.py:_commit_point": "S",
    "backup_restore.py:_live_block_ids": "S",
    "backup_restore.py:backup_workspace": "S",
    "backup_restore.py:export_jsonl": "S",
    "category_distiller.py:_scan_blocks": "S",
    "closed_slots.py:_proposal_blocks": "S",
    "compaction.py:archive_completed_blocks": "S",
    "compaction.py:compact_signals": "D",
    "conflict_resolver.py:_load_consensus_votes": "S",
    "conflict_resolver.py:resolve_contradictions": "S",
    "content_lifecycle.py:_identity_blocks": "D",
    "contradiction_detector.py:_load_committed_blocks": "S",
    "drift_detector.py:_load_blocks": "D",
    "entity_prefetch.py:_load_entity_blocks": "S",
    "entity_prefetch.py:prefetch_entity_blocks": "D",
    "frame_fields.py:load_blocks": "S",
    "governance_bench.py:bench_scalability": "S",
    "graph_ingest.py:_relation_signal_entries": "S",
    "guardrails.py:load_guardrails": "S",
    "hybrid_recall.py:_load_corpus_if_needed": "D",
    "hybrid_recall.py:_maybe_graph_expand": "D",
    "hybrid_recall.py:_maybe_kg_expand": "D",
    "importers/engine.py:_existing_import_ids": "S",
    "importers/quarantine.py:quarantined_import_ids": "S",
    "intel_scan.py:_generate_proposals": "S",
    "intel_scan.py:load_all": "D",
    "lint.py:lint": "S",
    "mcp/resources.py:_admitted_corpus": "S",
    "mcp/resources.py:get_health": "S",
    "mcp/tools/governance.py:_recent_statements": "S",
    "mcp/tools/governance.py:scan": "S",
    "mcp/tools/memory_ops.py:_read_direct_source": "D",
    "mcp/tools/memory_ops.py:index_stats": "S",
    "mcp/tools/memory_ops.py:memory_health": "S",
    "mrs.py:collect_corpus_counts": "S",
    "namespace_retrieval.py:admitted_namespace_blocks": "D",
    "namespace_retrieval.py:always_injected_hits": "D",
    "namespaces.py:get_facts": "S",
    "recall_vector.py:index": "S",
    "recall_vector.py:rebuild_index": "S",
    "review_queue.py:load_queue": "S",
    "session_summarizer.py:write_summary": "S",
    "sqlite_index.py:_index_file": "S",
    "sqlite_index.py:build_index": "S",
    "validate_py.py:__init__": "S",
    "validate_py.py:_check_blocks": "S",
    "validate_py.py:_check_provenance": "S",
    "validate_py.py:_check_signatures_v11": "S",
    "validity_gate.py:_load_contradicted_party_ids": "S",
}

_INDEX_CALLERS = (
    "answer_facts.py:event_date",
    "bench/eval_adapters.py:_build_vector_index",
    "client_yaml_read.py:_added",
    "fact_slots.py:_full_dates",
    "llm_extractor.py:validate_extraction_output",
    "mind_ffi.py:top_k_mask_py",
    "recall_vector.py:main",
    "recall_vector.py:rebuild_index",
    "tenant_kms.py:_from_raw_legacy_colon",
    "v4/flag_registry.py:_derived_probes",
)
#: Reader rows that no entry of the sweep reaches on the plain twin (measured): "no current entry path". Each row carries the
#: result of the caller search (``tests/_f6_callers.py``, AST by name; a test keeps it equal) and the argument, flag or state that
#: guards the path from an entry. "OPEN" marks a row whose guard is not named yet. Each row has its direct-call refusal test.
#: A row with a flag, state or caller guard has its measured guard in ``tests/test_encrypted_start_no_entry_guards.py``.
_G = " (guard on: the entry reaches the row and refuses each case; tests/test_encrypted_start_no_entry_guards.py)"
_FUSED = (
    "MCP recall (a stdio caller) whose query names an entity, with recall.vector_enabled: the fused path of"
    " HybridBackend._search, where the gates of the legs auto-enable on the query (guard on and off"
)
_OWN = (
    "the one caller (HybridBackend._search) passes the corpus that _load_corpus_if_needed loaded under the same gates; the"
    " row reads by itself only when that load failed with an error that is not a refusal (AST caller search; the guard"
    " is an injected load error,"
)
_GH = " measured, and the refusal of each case with the guard on: tests/test_encrypted_start_hybrid_guards.py)"
_VIEW = "the caller's view: a stdio MCP call (unbound) or a caller granted every namespace; the sweep's MCP caller is bound"
NO_ENTRY_PATH: dict[str, tuple[tuple[str, ...], str]] = {
    "apply_engine.py:_live_block_ids": (
        ("apply_engine.py:_rewind_record", "backup_restore.py:_restore"),
        "a snapshot rewind (no caller), or restore with force",
    ),
    "apply_engine.py:_op_supersede_decision": (
        ("apply_engine.py:execute_op",),
        "an apply of a proposal that holds a supersede_decision op",
    ),
    "apply_engine.py:_staged_supersede_of": (("apply_engine.py:stage_supersede_decision",), "propose_update with a supersedes argument"),
    "apply_engine.py:rewind_snapshot": ((), "no caller by name in the package"),
    "apply_engine.py:stage_supersede_decision": (
        ("mcp/tools/governance.py:_stage_supersede",),
        "propose_update with a supersedes argument",
    ),
    "apply_undo.py:_commit_point": (
        ("apply_undo.py:_replay_one",),
        "an undo journal that is not committed (a crash between the write and the commit)",
    ),
    "backup_restore.py:_live_block_ids": (("apply_engine.py:_rewind_record", "backup_restore.py:_restore"), "restore with force"),
    "closed_slots.py:_proposal_blocks": (("closed_slots.py:_pending_slot_proposal",), "propose_slot_update with its proposal file present"),
    "conflict_resolver.py:_load_consensus_votes": (("conflict_resolver.py:resolve_contradictions",), "the consensus config flag (enabled)"),
    "entity_prefetch.py:_load_entity_blocks": (("entity_prefetch.py:prefetch_entity_blocks",), _FUSED + _GH),
    "entity_prefetch.py:prefetch_entity_blocks": (("hybrid_recall.py:_maybe_entity_prefetch",), _OWN + _GH),
    "hybrid_recall.py:_load_corpus_if_needed": (("hybrid_recall.py:_search",), _FUSED + _GH),
    "hybrid_recall.py:_maybe_graph_expand": (("hybrid_recall.py:_search",), _OWN + _GH),
    "hybrid_recall.py:_maybe_kg_expand": (("hybrid_recall.py:_search",), _OWN + _GH),
    "importers/engine.py:_existing_import_ids": (("importers/engine.py:run_import",), "mm import with an endpoint (a network import)"),
    "importers/quarantine.py:quarantined_import_ids": (
        ("importers/quarantine.py:propose_import_release",),
        "its caller has no caller by name",
    ),
    "intel_scan.py:_generate_proposals": (
        ("intel_scan.py:generate_proposals",),
        "python -m mind_mem.intel_scan with governance_mode propose in memory/intel-state.json and a contradiction" + _G,
    ),
    "lint.py:lint": (("lint.py:find_finding", "lint_autofix.py:lint_autofix", "mm_cli.py:_cmd_lint"), "mm lint with v4.lint.enabled" + _G),
    "mcp/tools/memory_ops.py:_read_direct_source": (
        ("mcp/tools/memory_ops.py:_resolve_block_for_read", "mcp/tools/memory_ops.py:_resolve_block_in_namespace"),
        "both callers pass the reader that _direct_reader started for the walk (reached by get_block); the row starts"
        " its own reader only with no reader argument, which no caller passes (AST test in the guard test file)",
    ),
    "mcp/tools/memory_ops.py:index_stats": ((), "the MCP tool index_stats; " + _VIEW + _G),
    "mcp/tools/memory_ops.py:memory_health": ((), "the MCP tool memory_health; " + _VIEW + _G),
    "mrs.py:collect_corpus_counts": (("mrs.py:workspace_mrs_report",), "memory_health with mrs.enabled; " + _VIEW + _G),
    "namespace_retrieval.py:always_injected_hits": (
        ("mcp/tools/recall.py:pack_recall_budget",),
        "a namespace config with always-injected folders",
    ),
    "namespaces.py:get_facts": ((), "no caller by name in the package"),
    "recall_vector.py:index": (
        _INDEX_CALLERS,
        "python -m mind_mem.recall_vector, and rebuild_index with sqlite_vec (each other caller calls another function named index)",
    ),
    "recall_vector.py:rebuild_index": (("mcp/tools/memory_ops.py:reindex",), "reindex with include_vectors"),
    "session_summarizer.py:write_summary": (
        ("bootstrap_corpus.py:_phase_transcripts", "bootstrap_corpus.py:_write_summary_admitted", "session_summarizer.py:main"),
        "a transcript file to summarise",
    ),
    "validity_gate.py:_load_contradicted_party_ids": (
        ("retrieval_graph.py:feedback_quality_credit", "validity_gate.py:apply_validity_gate"),
        "a recall with hits on the validity gate path",
    ),
}

#: The first ``src/mind_mem`` frame of each open of a corpus file outside the stores and the seam, with the good passphrase.
_R = "a raw open after the start of its entry; the decode of sealed bytes here is row R"
RAW_OPEN_ROWS: dict[str, str] = {
    "apply_writes.py:note_file_write": "the write receipt of a store: it hashes the bytes the store just wrote",
    "block_lookup.py:get_by_id_in_file": "the block lookup of MarkdownBlockStore.get_by_id (a store)",
    "capture.py:plan": _R,
    "mcp/tools/governance.py:_recent_statements": _R,
    "sqlite_index.py:_file_hash": "the change hash of a corpus file for the incremental index, after the build's start",
    "file_stamp.py:digest_of": "the digest of a corpus file that changed just now, after the start of its caller; no text leaves it",
    "dream_cycle.py:_collect_defined_ids": _R,
    "dream_cycle.py:_load_tracked_slugs": _R,
    "dream_cycle.py:pass_stale_detection": _R,
    "intel_scan.py:read_derived": _R,
    "validate_py.py:_check_cross_refs": _R,
    "validate_py.py:_check_file_structure": _R,
    "validate_py.py:_check_proposed_fingerprints": _R,
    "entity_ingest.py:load_existing_entities": _R,
    "tree_files.py:read_inside": "mm vault scan with the workspace as the vault: a raw read after the mm door start",
    "backup_restore.py:backup_workspace": "a backup member: the archive copies the bytes as they are, after the start",
}
