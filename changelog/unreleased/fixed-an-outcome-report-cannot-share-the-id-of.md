### Fixed — An outcome report cannot share the id of another actor's report

- An outcome report cannot share the id of another actor's report. The id of a report
  without a run binding joined its fields on a separator that a field could hold, so
  two reports by two actors could get one id, and a verified replay then marked the
  other actor's row verified. Every outcome id is now the SHA-256 of one JSON array.
  Every provenance field (`query_id`, `run_id`, `task_id`, `actor_id`, `session_id`,
  `tool_id`, `evidence`) refuses a control character (C0, DEL, C1), and a verified
  replay upgrades a row only when the stored `actor_id` is the verified reporter.
