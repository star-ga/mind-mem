### Fixed — v4 self-edits take the same two-key rule

- v4 self-edits take the same two-key rule. `propose_edit` stamps the bound principal
  (or the unattributed identity) in a new `block_edits.proposed_by` column, added in
  place to an older table whose rows stay unstamped; `approve_edit` refuses its
  proposer, and an unstamped row outside the operator door, before any write. Its
  `approver` argument now defaults to the resolved approver instead of `"system"`.
