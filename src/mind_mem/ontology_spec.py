# Copyright 2026 STARGA, Inc.
"""The written form of an ontology, checked before anything is built from it.

A wrong form is refused with the place and the reason: a text where a list belongs would otherwise become the list
of its letters, and a misspelled key would be a rule that nobody applies.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["check_relations", "check_spec"]

_TOP = ("version", "types", "predicates")
_TYPE = ("name", "required", "optional", "parent", "property_types")
_PREDICATE = ("predicate", "domain", "range")


def _object(value: Any, place: str, keys: Iterable[str] | None = None) -> Mapping[str, Any]:
    """*value* as an object that holds only *keys*."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{place} must be an object, got {type(value).__name__}")
    unknown = sorted(str(key) for key in value if keys is not None and key not in keys)
    if unknown:
        raise ValueError(f"{place} has unknown keys {unknown}: known are {sorted(keys or ())}")
    return value


def _texts(value: Any, place: str) -> None:
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"{place} must be a list of texts")


def check_spec(data: Mapping[str, Any], labels: Iterable[str]) -> None:
    """Refuse a spec whose shape is wrong. *labels* are the known property types.

    Raises:
        KeyError: no ``version``.
        ValueError: an unknown key, a value of the wrong type, no entity type, an unknown type name.
    """
    data["version"]
    _object(data, "the ontology", _TOP)
    if not isinstance(data["version"], str):
        raise ValueError("version must be a text")
    types = _object(data.get("types", {}), "types")
    if not types:
        raise ValueError("types must declare at least one entity type")
    for name, raw in types.items():
        _check_type(f"types.{name}", raw, frozenset(labels))
    known = {str(raw["name"]) for raw in types.values()}
    for name, raw in _object(data.get("predicates", {}), "predicates").items():
        _check_predicate(str(name), raw, known)


def _check_type(place: str, raw: Any, labels: frozenset[str]) -> None:
    _object(raw, place, _TYPE)
    if not isinstance(raw.get("name"), str):
        raise ValueError(f"{place}.name must be a text")
    if raw.get("parent") is not None and not isinstance(raw["parent"], str):
        raise ValueError(f"{place}.parent must be a text")
    for key in ("required", "optional"):
        _texts(raw.get(key, ()), f"{place}.{key}")
    for prop, label in _object(raw.get("property_types", {}), f"{place}.property_types").items():
        if not isinstance(label, str) or label not in labels:
            raise ValueError(f"{place}.property_types.{prop} must be one of {sorted(labels)}")


def check_relations(data: Mapping[str, Any]) -> None:
    """Refuse a constraint for a relation that the graph does not know: no edge could ever meet it.

    For the door that makes an ontology active. The library reads one with other relations, because a program can
    register its own (``Predicate.register``) after it read the ontology.

    Raises:
        ValueError: it names the relation and the known ones.
    """
    from .knowledge_graph import Predicate

    for name in data.get("predicates", {}):
        try:
            Predicate.from_str(name)
        except ValueError:
            known = ", ".join(sorted(relation.value for relation in Predicate))
            raise ValueError(f"predicates.{name} is no relation of the graph: known are {known}") from None


def _check_predicate(name: str, raw: Any, known: set[str]) -> None:
    place = f"predicates.{name}"
    _object(raw, place, _PREDICATE)
    if raw.get("predicate", name) != name:
        raise ValueError(f"{place} does not match its predicate {raw['predicate']!r}")
    for side in ("domain", "range"):
        _texts(raw.get(side, ()), f"{place}.{side}")
        if strange := sorted(set(raw.get(side, ())) - known):
            raise ValueError(f"{place}.{side} names unknown types {strange}")
