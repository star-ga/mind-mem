### Fixed — Every explicit lineage kind of a block pair is kept

- Every explicit lineage kind of a block pair is kept. `co_retrieval` holds one row
  and one kind per pair, so a `derived_from` written after a `cites` on the same pair
  was dropped and corroboration counted the derived block as a second source. A new
  `lineage_kinds` table (seeded from the existing rows) keeps each kind of a pair;
  corroboration, `block_lineage` with a kind filter, `lineage_adjacency` with a kind
  filter, the contradicts-first kernel and the consolidation contradiction reader
  read it.
