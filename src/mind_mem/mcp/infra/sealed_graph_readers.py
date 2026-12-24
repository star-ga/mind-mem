# Copyright 2026 STARGA, Inc.
"""The functions that open the graph of a sealed workspace and serve nothing themselves, for the reader list of ``acl``."""

from __future__ import annotations

#: Sealing a corpus file moves its staged graph rows into its sealed record first: an operator step.
SEALERS = (
    "mind_mem.block_store_encrypted.encrypt_workspace",
    "mind_mem.sealed_graph_rows._collect",
    "mind_mem.sealed_graph_rows._delete_rows",
    "mind_mem.sealed_graph_rows.move_graph_rows",
    "mind_mem.sealed_purge.last_pass",
    "mind_mem.sealed_purge.remove_derived",
    "mind_mem.sealed_purge.seal_workspace",
)
#: The graph file and its sealed record as one graph. The graph doors that open it are listed in ``acl`` themselves.
VIEWERS = tuple(
    f"mind_mem.sealed_graph_view.{name}"
    for name in (
        "_held",
        "_newer",
        "_read",
        "_Registry.add_observation",
        "not_in_the_record",
        "write_graph",
        "SealedGraph.__init__",
        "SealedGraph._append",
        "SealedGraph._load",
        "SealedGraph.add_edge",
        "SealedGraph.approve_edge",
        "SealedGraph.approve_entity_merge",
        "SealedGraph.close",
        "SealedGraph.propose_edge_ex",
        "SealedGraph.reject_edge",
        "SealedGraph.reverse_entity_merge",
        "SealedGraph.writing",
    )
)
