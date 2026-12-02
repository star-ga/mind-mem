"""Positive-control tool names for tests/test_acl_user_scope_read_only.py (data only)."""

#: Tools whose positive control (admin scope) must show a change. Every tool
#: moved out of USER_TOOLS and every gated write mode is here.
WRITE_CONTROLS = (
    "add_block_edge",
    "build_core",
    "calibration_feedback",
    "compiled_truth",
    "compiled_truth_add_evidence",
    "core",
    "dream_cycle",
    "export_core",
    "governance_health_bench",
    "graph",
    "load_core",
    "memory_evolution",
    "ontology_load",
    "reindex_dirty",
    "report_outcome",
    "sign_model_tool",
    "stale_blocks",
    "unload_core",
    "vault_sync",
)
