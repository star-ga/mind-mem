"""ACL tables: the tool and resource names each scope may call.

Data only. ``mind_mem.mcp.infra.acl`` imports the three names, so tests patch them
as ``acl.USER_TOOLS`` and the lookup resolves at call time.
"""

from __future__ import annotations

# ACL COVERAGE INVARIANT (pinned by tests/test_acl_tool_coverage.py):
# ``ADMIN_TOOLS | USER_TOOLS`` must equal exactly the set of tool names
# registered on the FastMCP instance in ``mind_mem.mcp.server``.
#
#   • A registered tool in NEITHER set is unreachable, not merely
#     unprivileged: ``mcp_tool_observe``'s terminal ``not in USER_TOOLS``
#     branch rejects the call with "is not in ACL policy" before the body
#     runs, and the ``MIND_MEM_ACL_DISABLED`` escape re-applies the same
#     unknown-tool rejection, so no configuration can reach it.
#   • A name in either set with no registered tool is a stale grant that
#     would silently pre-authorise a future tool of that name at that
#     scope, with no review.
#
# So: classify every tool into exactly one set in the same change that
# registers it. (The stale entries ``write_memory``, ``apply_proposal``,
# ``reindex_vectors``, ``search_memory`` and ``list_memory`` were dropped
# for the second reason — no tool of those names is registered.)
# The four read-only arch-mind wrappers are ADMIN, not USER. Classifying the
# 13 unclassified tools was the fix; granting user scope a NEW capability was
# not. These shell out to the arch-mind binary against any ABSOLUTE path on the
# host, and arch_check_rules reports path:line findings and distinguishes a
# missing rules file — a directory-listing and file-existence oracle outside the
# workspace. They were unreachable at every scope before, so admin-scoping keeps
# the ACL complete without widening anything.
ADMIN_TOOLS = frozenset(
    {
        "approve_apply",
        "reject_proposal",
        "rollback_proposal",
        "delete_memory_item",
        "propose_update",
        "propose_slot_update",
        "reindex",
        "export_memory",
        "verify_chain",
        # anchor_root APPENDS to the workspace anchor trail, so it is a write
        # even though it reads the Merkle root to do it. Admin, like the rest
        # of the chain-mutating surface.
        "anchor_root",
        "compact",
        "encrypt_file",
        "decrypt_file",
        # Direct typed-knowledge-graph edge writes bypass the HITL
        # proposal gate, so they require the admin scope. User-scope
        # ingestion routes through graph_ingest signal staging +
        # operator approval instead.
        "graph_add_edge",
        # HITL typed-edge proposal flow: approving / rejecting a proposal
        # is an operator governance decision. approve_edge is the SOLE
        # committer of the propose→approve path (it mutates the
        # source-of-truth edges table); reject_edge changes proposal state.
        # Both are admin-scoped. (propose_edge / list_edge_proposals are
        # user-scope — staging + read never touch the graph.)
        "approve_edge",
        "reject_edge",
        "approve_entity_merge",
        "reverse_entity_merge",
        # Entity observation writes mutate the entity registry.
        "entity_add_observation",
        # lint_autofix STAGES a repair proposal in intelligence/proposed/ —
        # it never writes the corpus, but putting an item in front of the
        # operator's approval gate is the same class of act as
        # propose_update, which is admin here. Its read-only twin ``lint``
        # is user-scope; see USER_TOOLS.
        "lint_autofix",
        # Consolidated dispatchers that can reach an admin capability.
        # Both invoke their callee through ``__wrapped__``, which strips
        # ``@mcp_tool_observe`` — the only place per-tool ACL runs — so
        # the DISPATCHER name is the sole remaining gate and must carry
        # the scope of its most privileged branch:
        #   staged_change → propose_update / approve_apply /
        #                   rollback_proposal (all admin).
        #   memory_verify → verify_chain (admin), plus verify_merkle and
        #                   mind_mem_verify (user); admin wins.
        # ``graph`` is user-scope by contrast because its one admin
        # branch calls ``enforce_capability_acl("graph_add_edge")``
        # itself before dispatching.
        "staged_change",
        "memory_verify",
        # arch-mind wrappers that MUTATE the evidence store of arch-mind at
        # a caller-supplied repository path — baseline.json for
        # arch_baseline, chained session_start / session_end evidence
        # nodes for the session pair. The read-only arch_* wrappers are
        # user-scope; see USER_TOOLS.
        "arch_baseline",
        "arch_history",
        "arch_delta",
        "arch_check_rules",
        "arch_metric_explain",
        "arch_session_start",
        "arch_session_end",
        # F14 (architecture review): a tool that writes in ANY argument
        # combination is admin. Each of these was user-scope and was measured
        # writing at user scope (tests/test_acl_user_scope_read_only.py):
        #   add_block_edge             lineage edge + evidence-chain entry
        #   compiled_truth_add_evidence  entities/compiled/*.md + evidence chain
        #   ontology_load              the PROCESS-GLOBAL ontology registry, so
        #                              on HTTP one client changed what every
        #                              other client's ontology_validate used
        #                              (make_active=False still replaces a
        #                              loaded version of the same name)
        #   vault_sync                 writes a file into an allow-listed vault
        #   sign_model_tool            writes key material + manifest sidecars
        #                              at a caller-chosen host path
        #   build_core / export_core   .mmcore bundle / export artifact files
        #   load_core / unload_core    the process-global core registry
        #   governance_health_bench    its drift probe writes signals into the
        #                              workspace drift store
        # Their read-only neighbours (ontology_validate, vault_scan,
        # verify_model_tool, audit_model_tool, list_cores, block_lineage,
        # compiled_truth_load) stay user-scope.
        "add_block_edge",
        "compiled_truth_add_evidence",
        "ontology_load",
        "vault_sync",
        # calibration_feedback writes the calibration_feedback table, which
        # recall reads on EVERY query (CalibrationManager in _recall_core)
        # to reweight served scores -- there is no admin step between the
        # row and every client's ranking, so it is not a staging write.
        "calibration_feedback",
        # report_outcome appends to recall_outcome, which the validity gate
        # serves to every client under the supported opt-in
        # recall.validity_gate.outcome_attribution. Every row counts (no actor
        # or scope filter), so a row written while the opt-in is off is served
        # the moment it turns on: no config read at write time can make the
        # write staging. Derived from STAGING_STORE_READERS and held there by
        # tests/test_acl_staging_readers.py.
        "report_outcome",
        "sign_model_tool",
        "build_core",
        "export_core",
        "load_core",
        "unload_core",
        "governance_health_bench",
    }
)

USER_TOOLS = frozenset(
    {
        "recall",
        "recall_with_axis",
        # Deterministic corpus lint — reads the corpus, writes nothing and
        # proposes nothing. The repair half (lint_autofix) is admin-scoped.
        "lint",
        "verify_merkle",
        "mind_mem_verify",
        "observe_signal",
        "signal_stats",
        "graph_query",
        "graph_stats",
        # HITL typed-edge proposal flow — staging + read only, never a
        # source-of-truth write (approve_edge/reject_edge are admin-scoped).
        "propose_edge",
        "list_edge_proposals",
        "propose_entity_merge",
        "list_entity_merge_proposals",
        # Entity observations — read-only view of accreted per-entity facts.
        "entity_observations",
        "list_cores",
        "plan_consolidation",
        "consolidate",
        "pack_recall_budget",
        "ontology_validate",
        "stream_status",
        "propagate_staleness",
        "project_profile",
        "vault_scan",
        "agent_inject",
        "list_contradictions",
        "scan",
        "hybrid_search",
        "find_similar",
        "intent_classify",
        "index_stats",
        "retrieval_diagnostics",
        "memory_evolution",
        "category_summary",
        "prefetch",
        "list_mind_kernels",
        "get_mind_kernel",
        "calibration_stats",
        "outcome_stats",
        # similar_trajectories READS the trajectories/ sidecar that the admin
        # tool report_outcome writes, through admit_corpus. It writes nothing,
        # proposes nothing, and never reaches the corpus.
        "similar_trajectories",
        "list_evidence",
        # Read-only view of the anchor trail (and its integrity problems).
        "anchor_history",
        "get_block",
        "memory_health",
        "traverse_graph",
        "stale_blocks",
        "dream_cycle",
        "compiled_truth_load",
        "compiled_truth_contradictions",
        # v3.11.0 — quality gate + typed lineage edges.
        "validate_block",
        "block_lineage",
        # v3.11.1 — backfill ACL gaps surfaced by the v3.11.0 audit.
        # These tools were registered in v3.8.x/v3.9.0 but never added
        # to the whitelist; the security-hardening commit that enforced
        # ACL didn't catch them. Tests that exercise them have been
        # silently failing on `acl_unknown_tool` since v3.8.4.
        "audit_model_tool",
        "verify_model_tool",
        "compile_truth_walkthrough",
        "recall_with_persona",
        "mic_convert_tool",
        "mic_inspect_tool",
        "pipeline_status",
        "reindex_dirty",
        # v4.9.2 — conversational chat layer. Read-only: recalls
        # evidence and returns a cited answer; never writes.
        "chat_with_memory",
        # GUARDRAIL blocks — read-only trigger evaluation + guardrail-first
        # recall. Never writes: guardrails are authored through
        # propose_update -> HITL like every other block kind.
        "check_guardrails",
        "recall_with_guardrails",
        # TASK-FRAME / DEAD-END blocks — read-only session continuity and
        # negative action-space memory. Never writes: frames and dead ends
        # are authored through propose_update -> HITL like every other
        # block kind, and a dead end warns without ever blocking.
        "resume_brief",
        "check_dead_ends",
        # v3.2.0 consolidated dispatchers. These are registered in
        # ``mcp.tools.public`` but were never classified, so the
        # unknown-tool branch rejected every call to them — the
        # consolidated surface was advertised and unreachable. Their READ
        # branches are user-scope; every branch that writes is denied at
        # user scope by WRITE_MODE_GATES below (graph add_edge, core
        # build/load/unload, compiled_truth add_evidence) — ``graph`` also
        # enforces its admin branch itself. ``staged_change`` and
        # ``memory_verify`` have no read branch worth splitting out and are
        # in ADMIN_TOOLS instead.
        "graph",
        "core",
        "kernels",
        "compiled_truth",
        # arch-mind wrappers — read-only analysis only: list the evidence
        # store, diff two baselines, apply rules to a fixture, explain one
        # metric. Nothing here writes an evidence node; the three that do
        # are admin-scoped above.
    }
)

#: MCP resources (``@mcp.resource``) carry a scope too. Every one is a
#: read-only, admission-filtered view, so all are user-scope; the set exists
#: so a resource reaches the same gate a tool does (fail-closed ``deny``
#: sentinel, per-client rate limit, unknown-name rejection) and so a new
#: resource is classified in the change that registers it. Pinned against the
#: live registration by tests/test_resource_acl_rate_limit.py.
USER_RESOURCES = frozenset(
    {
        "get_decisions",
        "get_tasks",
        "get_entities",
        "get_signals",
        "get_contradictions",
        "get_health",
        "get_recall",
        "get_ledger",
        "get_mesh_status",
    }
)
