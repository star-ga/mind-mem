# Copyright 2026 STARGA, Inc.
"""Program checks for the reference pages.

Compares names, defaults, and parser children with the code. It does not
pin prose.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "docs" / "configuration.md"

UNREAD = (
    "cache.lru_max_entries",
    "prompts.observation_compress",
    "prompts.entity_extract",
    "prompts.category_distill",
    "observability.otel_endpoint",
    "observability.prom_port",
)

READ_ADDED = (
    "quality_gate.mode",
    "recall.llm_rerank",
    "recall.llm_rerank_url",
    "recall.llm_rerank_model",
    "recall.llm_rerank_weight",
    "recall.rerank_depth",
    "recall.namespace_properties",
    "recall.cross_encoder.top_k",
    "recall.strict_hybrid",
    "recall.auto_build_index",
    "recall.query_expansion.enabled",
    "recall.query_expansion.auto_enable",
    "recall.query_expansion.llm.enabled",
    "recall.retrieval.query_decomposition.enabled",
    "recall.retrieval.query_decomposition.auto_enable",
    "recall.retrieval.query_decomposition.max_subqueries",
    "extraction.enrich_on_recall",
    "v4.bootstrap_corpus.enabled",
)


def _cells(text: str) -> dict[str, tuple[str, str]]:
    """Map each table key to its default cell and its description cell."""
    rows: dict[str, tuple[str, str]] = {}
    for line in text.splitlines():
        if not line.startswith("| `"):
            continue
        parts = [part.strip() for part in re.split(r"(?<!\\)\|", line)]
        if len(parts) < 5:
            continue
        name = parts[1].strip("`")
        if not re.fullmatch(r"[a-z_0-9]+(?:\.[a-z_0-9]+)*", name):
            continue
        rows[name] = (parts[3], parts[4])
    return rows


def test_ttl_cell_matches_the_cache_constant() -> None:
    from mind_mem.recall_cache import _DEFAULT_TTL_SECONDS

    default, _desc = _cells(CONFIG.read_text(encoding="utf-8"))["cache.ttl_seconds"]
    assert default == f"`{_DEFAULT_TTL_SECONDS}`"


def test_unread_keys_are_marked_and_owed() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    rows = _cells(text)
    owed = text.split("## code owed", 1)[1]
    for name in UNREAD:
        assert rows[name][0] == "not read yet", name
        assert f"`{name}`" in owed


def test_code_read_settings_have_rows() -> None:
    rows = _cells(CONFIG.read_text(encoding="utf-8"))
    missing = [name for name in READ_ADDED if name not in rows]
    assert not missing, missing


def test_onnx_row_names_the_selecting_literal() -> None:
    source = (ROOT / "src" / "mind_mem" / "recall_vector.py").read_text(encoding="utf-8")
    assert 'get("onnx_backend", True)' in source
    _default, desc = _cells(CONFIG.read_text(encoding="utf-8"))["recall.onnx_backend"]
    assert "llama_cpp" in desc


def test_declared_flags_except_the_encryption_key_are_named() -> None:
    from mind_mem.v4.feature_flags import ALL_V4_FLAGS

    text = CONFIG.read_text(encoding="utf-8")
    missing = [name for name in ALL_V4_FLAGS if name != "tenant_kms" and f"v4.{name}" not in text]
    assert not missing, missing


def _parsers_with_children():
    """Yield ``(dotted name, help, child names)`` for every nested command."""
    import argparse

    from mind_mem.mm_cli import build_parser

    found: list[tuple[str, str, list[str]]] = []

    def walk(parser: argparse.ArgumentParser, path: list[str]) -> None:
        for action in parser._actions:
            if not isinstance(action, argparse._SubParsersAction):
                continue
            helps = {choice.dest: choice.help or "" for choice in action._choices_actions}
            for name, child in action.choices.items():
                kids = _child_names(child)
                found.append((" ".join([*path, name]), helps.get(name, ""), kids))
                walk(child, [*path, name])

    walk(build_parser(), [])
    return found


def _child_names(parser: object) -> list[str]:
    import argparse

    for action in parser._actions:  # type: ignore[attr-defined]
        if isinstance(action, argparse._SubParsersAction):
            return list(action.choices)
    return []


def _listed_subcommands(help_text: str) -> list[str]:
    if "Subcommands:" not in help_text:
        return []
    tail = help_text.split("Subcommands:", 1)[1]
    clause = tail.split(".", 1)[0]
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", clause)


def test_subcommand_help_lists_every_child() -> None:
    gaps = []
    for name, help_text, children in _parsers_with_children():
        if not children or "Subcommands:" not in help_text:
            continue
        listed = _listed_subcommands(help_text)
        if set(listed) != set(children):
            gaps.append((name, listed, children))
    assert not gaps, gaps


def test_chain_section_names_every_child() -> None:
    doc = (ROOT / "docs" / "cli-reference.md").read_text(encoding="utf-8")
    section = doc.split("## Evidence-chain subcommands", 1)[1].split("\n## ", 1)[0]
    children = [kids for name, _help, kids in _parsers_with_children() if name == "chain"][0]
    missing = [name for name in children if name not in section]
    assert not missing, missing


def _registered_tools() -> set[str]:
    """Names passed to ``mcp.tool(...)`` under the tool package."""
    import ast

    names: set[str] = set()
    root = ROOT / "src" / "mind_mem"
    files = sorted((root / "mcp" / "tools").glob("*.py"))
    monolith = root / "mcp_server.py"
    if monolith.exists():
        files.append(monolith)
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            call = isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            if call and node.func.attr == "tool" and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Name):
                    names.add(arg.id)
                elif isinstance(arg, ast.Attribute):
                    names.add(arg.attr)
    return names


def _tool_table_rows(text: str) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    in_table = False
    for line in text.splitlines():
        if line.startswith("| Tool |"):
            in_table = True
            continue
        if not in_table:
            continue
        if line.startswith("| `"):
            rows.append((line.split("`", 2)[1], line))
        elif not line.startswith("|"):
            in_table = False
    return rows


def test_tool_rows_are_registered_or_marked() -> None:
    registered = _registered_tools()
    assert registered, "the tool walk saw nothing"
    text = (ROOT / "docs" / "mcp-integration.md").read_text(encoding="utf-8")
    unmarked = [name for name, row in _tool_table_rows(text) if name not in registered and "not registered" not in row]
    assert not unmarked, unmarked


def test_link_predicates_match_the_enum() -> None:
    from mind_mem.knowledge_graph import Predicate

    text = (ROOT / "docs" / "mcp-integration.md").read_text(encoding="utf-8")
    section = text.split("### KG edge types rendered", 1)[1].split("### ", 1)[0]
    missing = [item.value for item in Predicate if f"`{item.value}`" not in section]
    assert not missing, missing


def test_vault_link_path_matches_the_helper() -> None:
    helper = (ROOT / "src" / "mind_mem" / "mcp" / "tools" / "_helpers.py").read_text(encoding="utf-8")
    assert 'os.path.join(ws, "memory", "knowledge_graph.db")' in helper
    text = (ROOT / "docs" / "mcp-integration.md").read_text(encoding="utf-8")
    assert "memory/knowledge_graph.db" in text


def test_status_stemmer_matches_the_tokenizer() -> None:
    source = (ROOT / "src" / "mind_mem" / "_recall_tokenization.py").read_text(encoding="utf-8")
    assert "Not a full Porter" in source
    text = (ROOT / "docs" / "status.md").read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if "_recall_tokenization.py" in line)
    assert "simplified" in row
    assert "Not a full Porter" in row


def test_hybrid_row_follows_the_module_line() -> None:
    opening = (ROOT / "src" / "mind_mem" / "hybrid_recall.py").read_text(encoding="utf-8").splitlines()[1]
    assert "sqlite-vec" not in opening
    assert "RRF" in opening
    text = (ROOT / "docs" / "status.md").read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if "hybrid_recall.py" in line)
    assert "sqlite-vec" not in row
    assert "RRF" in row


def test_client_split_matches_the_registry() -> None:
    from mind_mem.client_registry import AGENT_REGISTRY

    auto = manual = other = 0
    for spec in AGENT_REGISTRY.values():
        if spec.mcp_fmt:
            auto += 1
        elif spec.manual:
            manual += 1
        else:
            other += 1
    text = (ROOT / "docs" / "status.md").read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if "registry clients" in line)
    numbers = [int(item) for item in re.findall(r"\b(\d+)\b", row)]
    assert numbers[-4:] == [len(AGENT_REGISTRY), auto, manual, other]
