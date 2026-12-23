# Copyright 2026 STARGA, Inc.
"""A sweep that calls a tool or a resource in this process gives the environment back as it was.

Three sweeps set ``MIND_MEM_WORKSPACE`` and ``MIND_MEM_CONFIG`` for their own workspace and left them set. A later test
then read its feature flags from a folder that was gone, so its result depended on the order of the files.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

pytest.importorskip("fastmcp")

import test_every_serving_surface_attests as attests  # noqa: E402
import test_read_surface_admission as admission  # noqa: E402
import test_read_surface_resources as resources  # noqa: E402

CALLS: dict[str, Callable[[str], object]] = {
    "served ledger sweep": lambda ws: attests._invoke("index_stats", {}, ws),
    "admission sweep": lambda ws: admission._call("index_stats", {}, ws, "admin"),
    "resource sweep": lambda ws: resources._read("get_health", ws),
}


@pytest.mark.parametrize("sweep", CALLS)
def test_the_call_leaves_the_environment_as_it_was(sweep: str, tmp_path: Path) -> None:
    from mind_mem.init_workspace import init

    init(str(tmp_path / "ws"))
    before = dict(os.environ)
    CALLS[sweep](str(tmp_path / "ws"))
    now = {key: value for key, value in os.environ.items() if key != "PYTEST_CURRENT_TEST"}
    assert now == {key: value for key, value in before.items() if key != "PYTEST_CURRENT_TEST"}
