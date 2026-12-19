### Added — Abstention is a prediction the existing calibration loop scores (`mind_mem.abstention_store`)

- Abstention is a prediction the existing calibration loop scores (`mind_mem.abstention_store`).
  A returned verdict is recorded in a sibling table of `recall.db` against the run identity
  the response already publishes (`attestation.query_id`); `report_outcome` then joins it,
  and `outcome_stats` gains an `abstention` section (only once a verdict was recorded) with
  per-band success rates, a `discriminating` / `not_discriminating` / `inverted` /
  `insufficient_evidence` verdict, a `silent` flag for failures accumulating while the
  abstention never fires, and strata by use and score basis. One reporter is one vote per
  (run, verdict); the scoring is pure arithmetic over stored counts. The table is created by
  the first prediction, a replayed (run, use) is detected by a read (`recall.db` is part of
  the cache's corpus stamp), and nothing recall does reads it.
