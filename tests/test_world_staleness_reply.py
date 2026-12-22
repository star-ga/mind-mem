# Copyright 2026 STARGA, Inc.
"""``scan`` names a root of the world-staleness check by its folder, never by its path."""

from __future__ import annotations

import json
from pathlib import Path

from test_world_staleness import _block, _workspace, project, use_workspace  # noqa: F401 - project is a fixture

from mind_mem.mcp.tools import governance


def test_scan_names_each_root_by_its_folder_and_shows_no_path(tmp_path: Path, project: Path) -> None:  # noqa: F811 - the fixture
    corpus = _block("D-85", "The loader is defined in src/app.py.", ["symbol:src/app.py#gone_name"])
    absent = tmp_path / "absent"
    ws = _workspace(tmp_path, corpus, v4={"world_staleness": {"enabled": True, "roots": [str(project), str(absent)]}})
    with use_workspace(str(ws)):
        world = json.loads(governance.scan())["checks"]["world_staleness"]
    assert (world["roots"], world["missing_roots"]) == ([project.name], ["absent"])
    assert [row["root"] for row in world["dead_anchors"]] == [project.name]
    assert str(tmp_path) not in json.dumps(world)
