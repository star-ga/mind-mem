### Fixed — Claim corroboration counts lineages

- Claim corroboration counts lineages, not derived copies. `Corroboration.from_edges`
  deduplicated only by `source_block_id`, so a block derived from another block
  (`derived_from`, directly or through a chain) counted as a second independent
  source. Blocks in one `derived_from` lineage now count as ONE source and keep the
  strongest confidence of the group; a cycle is one group and never loops; the result
  stays sorted and deterministic. A lineage edge asserted by a block outside the
  admitted source set does not move a visible score. The combiner moved to
  `mind_mem.corroboration` (still importable from `mind_mem.knowledge_graph`).
  Lineage also includes `derived_from` edges recorded through
  `block_lineage.add_block_edge`, read read-only when the graph sits at its
  workspace path (`KnowledgeGraph.workspace`); a graph opened elsewhere reads only
  its own `derived_from` edges.
