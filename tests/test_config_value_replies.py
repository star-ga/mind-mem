# Copyright 2026 STARGA, Inc.
"""No reply of any MCP tool or resource shows a value of ``mind-mem.json`` that is no plain name.

An operator can put a key or a DSN with its password into the wrong field. The
fields come from the tables of ``docs/configuration.md`` (a new documented field
is covered with no edit here) and from :data:`MORE_FIELDS`. Each one gets a
key-shaped value and a DSN, and every registered tool and resource is called
through the server. A field that ends a call early is set alone, so it hides no
other field.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator

import pytest
from _reply_sweep import replies_of

from mind_mem import init_workspace
from mind_mem.governance_gate import evict_gate
from mind_mem.path_redact import VALUE_NOT_SHOWN, config_value
from scripts.doc_join import document_text

ROOT = Path(__file__).resolve().parents[1]
_ROW = re.compile(r"^\| `([a-z_0-9]+(?:\.[a-z_0-9<>]+)*)` \| (string|int|integer|float|bool|boolean|object|number)\b", re.MULTILINE)

PASSWORD = "canary-" + "pw" * 6
VALUES = {
    "key": "ghp_" + "aB3dE5fG7h" * 4,  # built here: no such text in the source
    "dsn": f"postgresql://operator:{PASSWORD}@127.0.0.1:1/memory",
}
#: What a reply may not hold: the key itself, or the password of the DSN.
SECRETS = (VALUES["key"], PASSWORD)

#: Fields that the tables name without their section, or not at all.
MORE_FIELDS = (
    "contradiction.threshold",
    "recall.abstention.default_use",
    "recall.abstention.bands.answer.act",
    "recall.llm_rerank_weight",
    "recall.rerank_depth",
    "recall.namespace_properties.shared.reachability",
    "extraction.prompt_template",
    "intel_scan.mode",
    "v4.provenance.policy",
    "v4.redaction.mode",
    "v4.slo.latency_metric",
)
#: Fields that take a list.
LIST_FIELDS = ("v4.redaction.detectors", "v4.redaction.plugins", "v4.provenance.fields", "v4.world_staleness.roots", "block_store.replicas")
#: Fields whose bad value ends most calls: each is set alone.
ALONE = (
    "block_store.backend",
    "block_store.dsn",
    "governance_mode",
    "recall.backend",
    "recall.llm_rerank",
    "recall.abstention.default_use",
    "v4.provenance.fields",
    "v4.provenance.policy",
    "v4.redaction.detectors",
    "v4.redaction.mode",
    "v4.redaction.plugins",
)
#: What a field needs beside it to be read at all.
BESIDE: dict[str, Any] = {
    "block_store.dsn": {"block_store": {"backend": "postgres"}},
    "block_store.schema": {"block_store": {"backend": "markdown"}},
    "recall.model": {"v4": {"pq": {"enabled": True}}},
    "recall.abstention": {"recall": {"abstention": {"enabled": True}}},
    "v4.provenance": {"v4": {"provenance": {"enabled": True}}},
    "v4.redaction": {"v4": {"redaction": {"enabled": True}}},
    "v4.slo": {"v4": {"slo": {"enabled": True}}},
    "v4.world_staleness": {"v4": {"world_staleness": {"enabled": True}}},
}


def documented_fields() -> list[str]:
    found = [name.replace("<agent_id>", "agent-alice") for name, _kind in _ROW.findall(document_text(ROOT, "docs/configuration.md"))]
    top = {"auto_capture", "auto_recall", "governance_mode", "schema_version", "version"}
    return sorted({name for name in found if "." in name or name in top})


def groups() -> dict[str, tuple[str, ...]]:
    """The fields that are set together: the rest of each section, and each field of :data:`ALONE` by itself."""
    out: dict[str, list[str]] = {name: [name] for name in ALONE}
    for name in (*documented_fields(), *MORE_FIELDS, *LIST_FIELDS):
        if name not in ALONE:
            out.setdefault(name.split(".")[0], []).append(name)
    return {name: tuple(fields) for name, fields in out.items()}


def _merged(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        out[key] = _merged(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def with_values(config: dict[str, Any], fields: tuple[str, ...], value: str) -> dict[str, Any]:
    for field in fields:
        for prefix, beside in BESIDE.items():
            if field == prefix or field.startswith(prefix + "."):
                config = _merged(config, beside)
        nested: Any = [value] if field in LIST_FIELDS else value
        for part in reversed(field.split(".")):
            nested = {part: nested}
        config = _merged(config, nested)
    return config


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    path = str(tmp_path / "ws")
    init_workspace.init(path)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    monkeypatch.delenv("MIND_MEM_CONFIG", raising=False)
    monkeypatch.chdir(path)
    try:
        yield path
    finally:
        evict_gate(path)


def _shown(ws: str, fields: tuple[str, ...], value: str) -> dict[str, str]:
    """``{name: the reply around the value}`` of each reply that holds a secret with *fields* set to *value*."""
    config = Path(ws, "mind-mem.json")
    config.write_text(json.dumps(with_values(json.loads(config.read_text(encoding="utf-8")), fields, value)), encoding="utf-8")
    replies = list(replies_of(ws))
    assert len(replies) > 100 and not any("Rate limit exceeded" in text for _name, text in replies)
    return {name: text[max(0, text.find(secret) - 200) :][:300] for name, text in replies for secret in SECRETS if secret in text}


@pytest.mark.parametrize("kind", sorted(VALUES))
@pytest.mark.parametrize("group", sorted(groups()))
def test_no_reply_shows_a_value_of_the_configuration(ws: str, monkeypatch: pytest.MonkeyPatch, group: str, kind: str) -> None:
    monkeypatch.setenv("MIND_MEM_SCOPE", "user")
    assert _shown(ws, groups()[group], VALUES[kind]) == {}


@pytest.mark.parametrize("group", sorted(groups()))
def test_no_reply_to_an_admin_shows_one_either(ws: str, monkeypatch: pytest.MonkeyPatch, group: str) -> None:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    assert _shown(ws, groups()[group], VALUES["dsn"]) == {}


def test_the_sweep_sees_a_value_when_the_helper_shows_it(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.infra import workspace

    monkeypatch.setenv("MIND_MEM_SCOPE", "user")
    monkeypatch.setattr(workspace, "config_value", str)
    monkeypatch.setattr(workspace, "_door_refusal", lambda _name, _roots=(): None)
    assert len(_shown(ws, ("block_store.backend",), VALUES["dsn"])) > 20


def test_the_documented_fields_are_found() -> None:
    fields = documented_fields()
    assert {"block_store.dsn", "governance_mode", "recall.vector_weight", "recall.rrf_k", "extraction.backend"} <= set(fields)
    assert len(fields) > 70, "the tables of docs/configuration.md changed their form"


@pytest.mark.parametrize("value", ["postgres", "all-MiniLM-L6-v2"[:7], "a_b-9", "x" * 40, 60])
def test_a_plain_name_is_shown(value: object) -> None:
    assert config_value(value) == str(value)


@pytest.mark.parametrize("value", ["", "x" * 41, "a b", "a.b", "a:b", "é", "a\n", [], *VALUES.values(), "AKIA" + "ABCDEFGH2345WXYZ"])
def test_any_other_value_is_not_shown(value: object) -> None:
    assert config_value(value) == VALUE_NOT_SHOWN
