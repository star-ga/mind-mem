# Copyright 2026 STARGA, Inc.
"""Reviewed pins of the public-text gates. Every pin has a reason.

A pin is ``(path glob, rule id) -> (max hits, reason)``. More hits than the
pin fail the gate. A pin that no longer matches any hit is stale and fails the
gate, so pins only go down.
"""

from __future__ import annotations

_COMPARE = "comparison or client-registry documentation: the link names a product of the comparison, it credits no idea"
_FIXTURE = "positive-control fixture of an existing gate rule; synthetic text; the stale check keeps it honest"

_BACKEND_ID = "backend value or function name that users type or call (public API); a renamed identifier breaks user configuration, which a text change must not do"

ALLOW: dict[tuple[str, str], tuple[int, str]] = {
    ("README.md", "citation-repo-url"): (16, _COMPARE),
    ("docs/client-integrations.md", "citation-repo-url"): (14, _COMPARE),
    ("docs/companion-tools.md", "citation-repo-url"): (2, "install documentation of a third-party companion tool the user installs"),
    ("docs/competitive-analysis-persistent-memory-2026.md", "citation-repo-url"): (13, _COMPARE),
    ("docs/mind-mem-4b-setup.md", "citation-repo-url"): (1, "install step that clones the tool the setup needs"),
    ("benchmarks/locomo_harness.py", "citation-repo-url"): (1, "reference to the public benchmark dataset that the harness reads"),
    ("benchmarks/public_release/README.md", "citation-repo-url"): (
        1,
        "licence attribution of the public benchmark dataset that the change records quote; licence notices stay",
    ),
    ("docs/benchmarks.md", "citation-repo-url"): (1, "pinned revision of the public benchmark dataset that the results use"),
    (".pre-commit-config.yaml", "citation-repo-url"): (4, "hook repositories that pre-commit must fetch"),
    ("SPEC.md", "citation-repo-url"): (1, "reference to the file format that the export feature writes"),
    ("src/mind_mem/core_export.py", "citation-repo-url"): (1, "reference to the file format that the export feature writes"),
    ("train/export_gguf.py", "citation-repo-url"): (1, "error text that tells the user where to get the converter"),
    ("security/threat-model-2026-04-28.md", "citation-repo-url"): (
        1,
        "licence attribution of a tool that the threat model names; licence notices stay",
    ),
    ("tests/test_docs_alignment.py", "citation-repo-url"): (2, "mirrors a README comparison row that the test checks"),
    ("tests/test_readme_client_tables.py", "citation-repo-url"): (1, "comment that names the client registry sources"),
    ("tests/test_roadmap_hygiene.py", "attribution-phrase"): (1, _FIXTURE),
    ("tests/test_roadmap_hygiene.py", "attribution-worth"): (1, _FIXTURE),
    ("tests/test_no_prior_art_attribution_repo_wide.py", "attribution-phrase"): (
        3,
        "the matcher source of the rule and the comments that explain it",
    ),
    ("tests/test_roadmap_public_text.py", "queue-code"): (10, _FIXTURE),
    ("tests/test_roadmap_public_text.py", "process-word"): (3, _FIXTURE),
    ("train/*", "machine-path-data"): (
        38,
        "default of a training tool; replacing it with an environment variable changes run behaviour, which a text change must not do",
    ),
    ("mind/cognitive.mind", "private-name"): (
        3,
        "default keyword list of the intent router; a changed list changes routing, which a text change must not do",
    ),
    ("src/mind_mem/skill_opt/config.py", "private-name"): (
        1,
        "default install path of an optional tool; a changed default changes behaviour, which a text change must not do",
    ),
    ("src/mind_mem/mind_ffi.py", "private-name"): (
        3,
        "exported symbol of the native library that the loader binds by name; a renamed symbol breaks loading, "
        "which a text change must not do",
    ),
    ("train/build_corpus.py", "private-name"): (
        1,
        "instruction text of the training corpus that the builder writes; a changed string changes the training data, "
        "which a text change must not do",
    ),
    ("src/mind_mem/llm_extractor.py", "private-name"): (11, _BACKEND_ID),
    ("src/mind_mem/pipeline_hash.py", "private-name"): (1, _BACKEND_ID),
    ("docs/companion-tools.md", "private-name"): (5, "setup text that shows the backend value and the environment variable that users type"),
    ("README.md", "private-name"): (1, "client-table row that shows the backend value and the environment variable that users type"),
    ("CHANGELOG.md", "private-name"): (5, "history entry that records the backend value and the environment variable that users type"),
    ("tests/test_mindllm_backend.py", "private-name"): (15, "tests of the public backend value, environment variable and function; test names and comments use the role word"),
    ("generate_mind7b_training.py", "private-name"): (
        1,
        "project-name pool of the training-data generator; a changed pool changes the generated data, which a text change must not do",
    ),
    ("docs/specs/retrieval-receipt-contract.md", "source-by-role"): (
        1,
        "says that a source review exists; it gives no result or design of the source",
    ),
    ("ROADMAP.md", "dangling-reference"): (
        6,
        "named by requirements before the file exists (session modules, margins file), runtime files of a workspace, "
        "and one ticked item whose module was removed (reported for the tick-truth gate)",
    ),
}

ALLOW_NAMES: dict[tuple[str, str], tuple[int, str]] = {
    ("docs/claude-desktop-setup.md", "file-name-assistant"): (1, "setup guide of a client that the product supports"),
    (".cursorrules", "file-name-assistant"): (1, "file that the named client reads by this name; generated by the installer"),
    (".github/copilot-instructions.md", "file-name-assistant"): (
        1,
        "file that the named client reads by this name; generated by the installer",
    ),
}

ALLOW_TRACKED: dict[tuple[str, str], tuple[int, str]] = {
    (".mind-mem-audit/drift.db", "tracked-data-file"): (
        1,
        "tracked before the gate; removal is a separate decision (no tracked file is deleted by a text change)",
    ),
    ("libmindmem.so", "tracked-data-file"): (1, "tracked before the gate; the release build reads it; removal is a separate decision"),
    (".run-ledger.jsonl", "tracked-data-file"): (
        1,
        "tracked before the gate; append-only ledger that the spend check reads; removal is a separate decision",
    ),
}
