# Copyright 2026 STARGA, Inc.
"""The defaults, arguments and backends that the pages name are the ones of the code."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import tomllib

from scripts.doc_join import document_text

ROOT = Path(__file__).resolve().parents[1]


def read(rel: str) -> str:
    return document_text(ROOT, rel)


VERSION = tomllib.loads(read("pyproject.toml"))["project"]["version"]


def _auto_order(extractor: str) -> list[str]:
    """The backends that ``auto`` tries, in their order, as the dispatcher holds them."""
    found = re.search(r'if backend != "auto" else (\[[^\]]+\])', extractor)
    assert found, "the dispatcher holds its order in another form"
    return list(ast.literal_eval(found[1]))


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
    assert _auto_order(extractor)[0] == "ollama"
    doc = read("docs/configuration.md")
    assert '"version": "4.4.0"' not in doc
    assert f'"version": "{VERSION}"' in doc
    assert '"backend": "scan"' not in doc
    assert f'| `version` | string | `"{VERSION}"` |' in doc
    assert "| `schema_version` | string | absent |" in doc
    assert "| `extraction.enabled` | bool | `false` |" in doc
    assert '| `extraction.model` | string | `"qwen3.5:9b"` |' in doc
    assert '| `extraction.backend` | string | `"auto"` |' in doc
    assert "Try ollama, then each local model server that answers" in doc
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
    assert f'"version": "{VERSION}"' in setup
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
    assert "`_id`" in examples
    assert "0.25" in examples
    assert '"name": "bm25"' in examples
    assert '"receipt_ts"' in examples
    assert "P-20260215-001" in examples
    assert "fts_index_exists" in examples
    assert "include_metadata` defaults to false" in examples


def test_status_extractor_names_the_auto_backends() -> None:
    extractor = read("src/mind_mem/llm_extractor.py")
    order = _auto_order(extractor)
    assert (order[0], order[-2:], len(order)) == ("ollama", ["llama-cpp", "transformers"], 6)
    assert {"vllm", "openai-compatible"} < set(order)
    assert '"model": "qwen3.5:9b"' in extractor
    assert '"backend": "auto"' in extractor
    status = read("docs/status.md")
    assert "exllamav2" not in status
    assert "tries ollama, then each local model server that answers, then llama-cpp, then transformers" in status
    assert "Missing keys use `backend` `auto` and `model` `qwen3.5:9b`" in status
