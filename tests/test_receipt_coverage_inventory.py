# Copyright 2026 STARGA, Inc.
"""The receipt contract's serving-path inventory equals the swept serving surface (RE.1).

``docs/specs/retrieval-receipt-coverage-v1.json`` names every module that reaches the
recall engine and every registered content tool, with its role. The serving-surface
sweep pins the same sets; this test holds the two equal, so a new door, leg, residual
or tool cannot land in one and not the other.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "docs" / "specs" / "retrieval-receipt-coverage-v1.json"


@pytest.fixture(scope="module")
def sweep():
    spec = importlib.util.spec_from_file_location("_serving_sweep", ROOT / "tests" / "test_every_serving_surface_attests.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _inventory() -> dict:
    return json.loads(INVENTORY.read_text(encoding="utf-8"))


def _differences(inventory: dict, roles: dict, engine: frozenset, store: frozenset) -> list[str]:
    out = []
    if inventory["modules"] != dict(roles):
        out.append(f"modules differ: {sorted(set(inventory['modules'].items()) ^ set(roles.items()))}")
    if set(inventory["engine_served_tools"]) != set(engine):
        out.append(f"engine-served tools differ: {sorted(set(inventory['engine_served_tools']) ^ set(engine))}")
    if set(inventory["store_served_tools"]["tools"]) != set(store):
        out.append(f"store-served tools differ: {sorted(set(inventory['store_served_tools']['tools']) ^ set(store))}")
    return out


def test_inventory_equals_the_swept_surface(sweep) -> None:
    assert _differences(_inventory(), sweep.ROLES, sweep.ENGINE_SERVED, sweep.STORE_SERVED) == []


def test_every_role_is_defined_and_the_residual_is_named(sweep) -> None:
    inventory = _inventory()
    assert inventory["schema"] == "mind-mem/retrieval-receipt-coverage/1"
    assert set(inventory["modules"].values()) <= set(inventory["roles"])
    residual = sorted(k for k, v in inventory["modules"].items() if v == "unattested")
    assert residual == sorted(k for k, v in sweep.ROLES.items() if v == sweep.UNATTESTED)
    assert "must not read its absence of rows as proof" in inventory["receipt_reach"]


@pytest.mark.parametrize(
    "plant",
    [
        lambda r, e, s: ({**r, "mind_mem.new_door": "door"}, e, s),
        lambda r, e, s: ({k: v for k, v in r.items() if v != "unattested"}, e, s),
        lambda r, e, s: (r, e | {"new_tool"}, s),
        lambda r, e, s: (r, e, s - {"get_block"}),
    ],
)
def test_positive_control_a_drift_on_either_side_is_seen(sweep, plant) -> None:
    roles, engine, store = plant(dict(sweep.ROLES), sweep.ENGINE_SERVED, sweep.STORE_SERVED)
    assert _differences(_inventory(), roles, engine, store)
