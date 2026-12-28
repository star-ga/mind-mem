# Copyright 2026 STARGA, Inc.
"""An erase reads the lineage edges of a workspace whose path holds a character that a SQLite URI treats as syntax.

The edge database is opened by a ``file:`` URI. In a URI ``#`` starts a fragment, ``?`` starts the options and
``%23`` is ``#``, so a path that is not escaped names another file: the walk then reads no edge, and a block that
only an edge joins to the source stays active after the source is gone.

* The block that only a ``derived_from`` edge joins to the source is tombstoned (a plain name is the control).
* The read makes no file beside the workspace.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from test_erase_reaches_derived_blocks import S, _status, erase
from test_read_surface_acl_tools import _blk, _w

from mind_mem.block_lineage import add_block_edge
from mind_mem.derivation_closure import RELATION_EDGE, derivation_closure
from mind_mem.init_workspace import init

L = "IMP-D6U-L1"
NAMES = [
    "plain",
    "ws#notes",
    "ws%23notes",
    pytest.param("ws?notes", marks=pytest.mark.skipif(os.name == "nt", reason="Windows refuses '?' in a file name (OSError 22)")),
]


def _seed(parent: Path, name: str) -> Path:
    root = parent / name
    init(str(root))
    _w(root, "decisions/DECISIONS.md", _blk(S, "zqU1SRCcanary"))
    _w(root, "memory/IMPORTED.md", _blk(L, "zqU1canary"))
    add_block_edge(str(root), L, S, "derived_from")
    return root


@pytest.mark.parametrize("name", NAMES)
def test_a_block_that_only_an_edge_joins_to_the_source_is_tombstoned(tmp_path: Path, name: str) -> None:
    root = _seed(tmp_path, name)
    assert _status(root, L) == "active"
    assert '"status": "deleted"' in erase(root)
    assert (_status(root, S), _status(root, L)) == (None, "tombstoned")


@pytest.mark.parametrize("name", NAMES)
def test_the_edge_read_makes_no_file_beside_the_workspace(tmp_path: Path, name: str) -> None:
    parent = tmp_path / "parent"
    root = _seed(parent, name)
    before = sorted(os.listdir(parent))
    assert derivation_closure(str(root), [S], []) == {L: RELATION_EDGE}
    assert sorted(os.listdir(parent)) == before
