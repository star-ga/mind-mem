# Copyright 2026 STARGA, Inc.
"""A walk of the causal graph for a reader: only blocks that he may see, and an end to each list.

A dense graph has more paths than any answer can hold: 512 edges in layers give tens of thousands of chains. A walk
stops at the limits below, and :meth:`Walk.report` names each limit that it met, so that a cut list is not read as a
whole one. A block that the reader may not see, or that a person deleted or withdrew, is left out before it is walked.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from functools import cached_property
from typing import Any

from . import causal_graph, graph_sources
from .causal_graph import CausalEdge

__all__ = ["MAX_ANSWER_CHARS", "MAX_BLOCKS", "MAX_CHAINS", "MAX_STEPS", "Walk", "fit"]

#: The most chains of one answer.
MAX_CHAINS = 256
#: The most blocks of one list: direct neighbours, and what is reachable.
MAX_BLOCKS = 1_000
#: The most edges that one walk reads.
MAX_STEPS = 20_000
#: The most characters of one answer.
MAX_ANSWER_CHARS = 262_144


class Walk:
    """The reads of one answer about the causal graph of *workspace*.

    Args:
        allows: May the reader see this block id? By default each block that is not deleted or withdrawn: an id that no
            corpus ever held can be a node too, and stays.
    """

    def __init__(self, workspace: str, allows: Callable[[str], bool] | None = None) -> None:
        self.graph = causal_graph.CausalGraph(workspace)
        self._allows = allows
        self._steps = {"source_id": 0, "target_id": 0}  # one budget for each direction
        self._seen: dict[tuple[str, str], list[CausalEdge]] = {}
        self._met: dict[str, int] = {}

    @cached_property
    def _withdrawn(self) -> frozenset[str]:
        return graph_sources.withdrawn_ids(self.graph.workspace)

    def allows(self, block_id: str) -> bool:
        return self._allows(block_id) if self._allows is not None else block_id not in self._withdrawn

    def report(self) -> dict[str, dict[str, int]]:
        """``{"limits_met": {name: limit}}``, empty for a whole answer."""
        return {"limits_met": dict(self._met)} if self._met else {}

    def _edges(self, near: str, far: str, block_id: str) -> list[CausalEdge]:
        """The edges whose *near* end is *block_id* and whose *far* end the reader may see. The steps are counted here."""
        key = (near, block_id)
        if key not in self._seen:
            left = MAX_STEPS - self._steps[near]
            conn = causal_graph._connect(self.graph.workspace)
            try:
                rows: list[sqlite3.Row] = conn.execute(
                    f"SELECT * FROM causal_edges WHERE {near} = ? LIMIT ?",  # nosec B608 — one of two fixed column names
                    (block_id, left + 1),
                ).fetchall()
            finally:
                conn.close()
            if len(rows) > left:
                self._met["steps"] = MAX_STEPS
                rows = rows[:left]
            self._steps[near] += len(rows)
            names = ("source_id", "target_id", "edge_type", "weight", "created_at", "updated_at")
            self._seen[key] = [CausalEdge(*(row[name] for name in names)) for row in rows if self.allows(row[far])]
        return self._seen[key]

    def _short(self, rows: list[Any], name: str, most: int = MAX_BLOCKS) -> list[Any]:
        if len(rows) > most:
            self._met[name] = most
        return rows[:most]

    def dependencies(self, block_id: str) -> list[dict[str, Any]]:
        """The edges from *block_id* to the blocks that it depends on."""
        if not self.allows_root(block_id):
            return []
        return [edge.to_dict() for edge in self._short(self._edges("source_id", "target_id", block_id), "direct_dependencies")]

    def dependents(self, block_id: str) -> list[dict[str, Any]]:
        """The edges to *block_id* from the blocks that depend on it."""
        if not self.allows_root(block_id):
            return []
        return [edge.to_dict() for edge in self._short(self._edges("target_id", "source_id", block_id), "direct_dependents")]

    def allows_root(self, block_id: str) -> bool:
        """A root that the reader may not see is a root with no edge: it answers as an id that does not exist.

        The withdrawn ids are read only for a root that has an edge.
        """
        if self._allows is not None:
            return self._allows(block_id)
        conn = causal_graph._connect(self.graph.workspace)
        try:
            held = conn.execute("SELECT 1 FROM causal_edges WHERE source_id = ? OR target_id = ? LIMIT 1", (block_id, block_id)).fetchone()
        finally:
            conn.close()
        return held is None or self.allows(block_id)

    def chains(self, block_id: str, max_depth: int) -> list[list[str]]:
        """The paths from *block_id* back to a block with no dependency, the depth-first order of the graph, at most :data:`MAX_CHAINS`."""
        found: list[list[str]] = []
        if not self.allows_root(block_id):
            return [[block_id]]
        # Each entry is a path that is still to be walked: a stack, so the order is that of a recursive walk.
        waiting: list[tuple[list[str], bool]] = [([block_id], False)]
        while waiting:
            path, closed = waiting.pop()
            targets = [] if closed or len(path) > max_depth + 1 else [e.target_id for e in self._edges("source_id", "target_id", path[-1])]
            if targets:
                # a target that the path holds closes a circle: the path so far is a chain
                waiting.extend((path, True) if target in path else ([*path, target], False) for target in reversed(targets))
                if len(waiting) > MAX_STEPS:
                    self._met["steps"] = MAX_STEPS
                    del waiting[: len(waiting) - MAX_STEPS]
                continue
            if len(found) >= MAX_CHAINS:
                self._met["causal_chains"] = MAX_CHAINS
                break
            found.append(path)
        return found

    def reachable(self, block_id: str, depth: int) -> list[dict[str, Any]]:
        """The blocks that depend on *block_id*, directly or through others, the near ones first."""
        if not self.allows_root(block_id):
            return []
        nodes: list[dict[str, Any]] = []
        visited, layer = {block_id}, [block_id]
        for level in range(1, depth + 1):
            following: list[str] = []
            for node in layer:
                for edge in self._edges("target_id", "source_id", node):
                    if edge.source_id in visited:
                        continue
                    if len(nodes) >= MAX_BLOCKS:
                        self._met["reachable_nodes"] = MAX_BLOCKS
                        return nodes
                    visited.add(edge.source_id)
                    following.append(edge.source_id)
                    nodes.append({"block_id": edge.source_id, "depends_on": node, "edge_type": edge.edge_type, "depth": level})
            if not following:
                break
            layer = following
        return nodes


def fit(answer: dict[str, Any], parts: tuple[str, ...] = ("upstream", "downstream")) -> str:
    """*answer* as text of at most :data:`MAX_ANSWER_CHARS` characters: the longest list of *parts* is halved until it fits."""
    text = json.dumps(answer, indent=2, default=str)
    while len(text) > MAX_ANSWER_CHARS:
        lists = [(len(json.dumps(rows, indent=2)), part, name) for part in parts for name, rows in answer.get(part, {}).items()]
        size, part, name = max(lists, default=(0, "", ""))
        rows = answer[part][name] if name else []
        if len(rows) < 2:  # one id alone is longer than the answer may be
            answer = {key: value for key, value in answer.items() if key not in parts}
        else:
            answer = {**answer, part: {**answer[part], name: rows[: len(rows) // 2]}}
        answer["limits_met"] = {**answer.get("limits_met", {}), "answer_chars": MAX_ANSWER_CHARS}
        text = json.dumps(answer, indent=2, default=str)
    return text
