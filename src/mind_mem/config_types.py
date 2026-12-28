# Copyright 2026 STARGA, Inc.
"""The settings of ``mind-mem.json`` with a value of the right type, so that a wrong one never stops a recall or a chat.

The loaders of the recall and the tools give what they read to :func:`typed`. A
section that is no object, a number that is none and a switch that is not true
or false are left out, so the reader takes its default, and one warning names
the field. A number written as a text (``"60"``) is that number. ``null`` for a
section or a number is a setting that is not there, with no warning.

Three settings are not in the tables. A wrong ``block_store`` and a wrong
``recall.namespace_properties`` are refused by their readers with the cause: a
default there would read another store, or show a namespace that the operator
took out. The flags of ``v4`` have readers of their own.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Final

from .observability import get_logger

__all__ = ["forget_warnings", "switch", "typed"]

_log = get_logger("config")


def _below(section: str, names: str) -> tuple[str, ...]:
    return tuple(f"{section}.{name}" for name in names.split())


_SECTIONS: Final = (
    *("cache", "categories", "extraction", "limits", "observability", "quality_gate", "recall", "streaming"),
    *_below("recall", "cross_encoder query_expansion query_expansion.llm retrieval retrieval.query_decomposition rm3"),
    *("cache.anticipation", "retrieval.smart_chunking", "streaming.rate_limit"),
)
#: Sections with features that start by themselves: off means that they do not.
_STARTS_ITSELF: Final = frozenset({"recall.cross_encoder", "recall.query_expansion", "recall.retrieval.query_decomposition"})
#: Sections of a wrong type that count as not there: a list of names, and the ledger, which only ``false`` turns off.
_LEFT_OUT: Final = ("categories.extra_categories", "served_ledger")
# ``retrieval`` stays as it is: its features ask for an object, and are off without one. The warning names it.
_NUMBERS: Final = (
    *_below("limits", "max_recall_results max_similar_results max_prefetch_results max_category_results query_timeout_seconds"),
    *("limits.rate_limit_calls_per_minute", "cache.ttl_seconds", "cache.lru_max_entries"),
    *_below("cache.anticipation", "novel_ratio_threshold min_corpus_stems"),
    *_below("recall", "rrf_k bm25_weight vector_weight min_score dimension llm_rerank_weight rerank_depth"),
    *_below("recall", "rm3.alpha rm3.fb_terms rm3.fb_docs rm3.min_idf cross_encoder.blend_weight cross_encoder.top_k"),
    "recall.retrieval.query_decomposition.max_subqueries",
    *_below("retrieval.smart_chunking", "max_chunk_size soft_max_chunk_size soft_max_boundary_score min_chunk_size overlap_sentences"),
    *_below("streaming.rate_limit", "tokens_per_second burst max_clients"),
)
_SWITCHES: Final = (
    *_below("recall", "knee_cutoff vector_enabled llm_rerank strict_hybrid auto_build_index rm3.enabled cross_encoder.enabled"),
    *_below("recall.query_expansion", "enabled auto_enable llm.enabled"),
    *_below("recall.retrieval.query_decomposition", "enabled auto_enable"),
    *("cache.enabled", "cache.anticipation.enabled", "categories.enabled", "extraction.enabled", "extraction.enrich_on_recall"),
    *("observability.audit_agent_attribution", "streaming.enabled"),
)
_STRICT_SWITCHES: Final = ("retrieval.smart_chunking.enabled",)
_KINDS: Final = {
    "object": _SECTIONS,
    "left out": _LEFT_OUT,
    "named": ("retrieval",),
    "number": _NUMBERS,
    "switch": _SWITCHES,
    "strict switch": _STRICT_SWITCHES,
}
_TABLE: Final = tuple(
    (tuple(name.split(".")), "starts itself" if name in _STARTS_ITSELF else kind) for kind, names in _KINDS.items() for name in names
)

_ABSENT: Final = object()
_warned: set[tuple[str, str, str]] = set()


def forget_warnings() -> None:
    """Each field may be named again. For a test."""
    _warned.clear()


def switch(value: Any) -> Any:
    """The switch that the text ``true`` or ``false`` names, in any case of its letters; any other *value* as it is."""
    return {"true": True, "false": False}.get(value.strip().lower(), value) if isinstance(value, str) else value


def _right(value: Any, kind: str) -> Any:
    """*value* when it fits *kind*, the number or the switch that a text names, else :data:`_ABSENT`.

    A section that is no object turns its features off: nobody knows what it asked for, and a default could start one.
    """
    if kind in ("object", "starts itself", "left out"):
        if isinstance(value, dict) or value is None or kind == "left out":
            return value if isinstance(value, dict) else _ABSENT
        return {"enabled": False, "auto_enable": False} if kind == "starts itself" else {"enabled": False}
    if kind == "strict switch":  # a feature that changes the ranking: only a real true turns it on
        return value if value is None or isinstance(value, bool) else _ABSENT
    value = switch(value) if kind == "switch" else value
    if kind == "switch":
        return value if value is None or isinstance(value, bool) or (type(value) is int and value in (0, 1)) else _ABSENT
    if isinstance(value, bool):
        return _ABSENT
    if isinstance(value, str):
        try:
            value = float(value) if set(value) & set(".eE") else int(value)
        except ValueError:
            return _ABSENT
    return value if isinstance(value, (int, float)) and math.isfinite(value) else _ABSENT


def _with(section: Mapping[str, Any], path: tuple[str, ...], value: Any) -> dict[str, Any]:
    """A copy of *section* with *value* at *path*, or without that key for :data:`_ABSENT`."""
    name, *rest = path
    if rest:
        return {**section, name: _with(section[name], tuple(rest), value)}
    return {key: old for key, old in section.items() if key != name} | ({} if value is _ABSENT else {name: value})


def typed(config: Any, workspace: str, *, quiet: bool = False) -> dict[str, Any]:
    """*config* without the values of a wrong type; the same object when there is none. Never raises; *quiet* warns of nothing."""
    if not isinstance(config, dict):
        if not quiet:
            _name_once(workspace, "mind-mem.json", config)
        return {}
    out = config
    for path, kind in _TABLE:
        found: Any = out
        for name in path:
            found = found.get(name, _ABSENT) if isinstance(found, dict) else _ABSENT
            if found is _ABSENT:
                break
        if found is _ABSENT:
            continue
        right = found if kind == "named" else _right(found, kind)
        if right is found and not (kind == "named" and not isinstance(found, dict)):
            continue
        out = out if right is found else _with(out, path, right)
        section = kind not in ("number", "switch", "strict switch")
        if found is not None and not (section and found is False) and (section or right is _ABSENT) and not quiet:
            _name_once(workspace, ".".join(path), found)
    return out


def _name_once(workspace: str, field: str, value: Any) -> None:
    key = (str(workspace), field, type(value).__name__)
    if key not in _warned:
        _warned.add(key)
        _log.warning(
            "config_field_ignored",
            field=field,
            found=type(value).__name__,
            effect="the default is used, and the features of a section are off",
        )
