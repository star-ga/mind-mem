### Fixed — Outcome corroboration counts distinct VERIFIED reporters

- Outcome corroboration counts distinct VERIFIED reporters. Three success reports
  by one `actor_id` could mark a block `corroborated`, and one unauthenticated caller
  could declare three `actor_id` values. The outcome signals and the `outcome_stats`
  health report now count distinct verified actors (success and failure sides alike):
  a report is verified only when its `actor_id` is the principal the transport bound
  (new `recall_outcome.actor_verified` column, added in place to an older table, whose
  rows stay unverified). Every other report counts as the one anonymous actor, and so
  does its calibration-projection vote; the declared value stays in the row for audit.
  Identities fold after strip and casefold, also in the calibration-projection vote
  key, so one reporter is one vote whatever its spelling (vote rows written before this
  release keep their old spelling). Row counts and the utility factor are
  unchanged (`mind_mem.outcome_actors`). The MCP `report_outcome` tool refuses a bound
  caller's `actor_id` that names another identity.
