### Fixed — A staged proposal keeps the stamp it was staged with

- A staged proposal keeps the stamp it was staged with. `reject_proposal` wrote its
  reason into the proposal block, and a reason with a carriage return gave the file
  reader new `Status` and `ProposedBy` lines, so a proposer could re-stage its own
  proposal under another stamp and approve it. Every later change of a proposal file
  (apply, reject, rollback, defer) now passes one rewrite,
  `proposal_sink.write_proposal_status`: it refuses a carriage return or line feed in
  every value it writes, may not set `Status`, `ProposalId` or `ProposedBy` as an
  annotation, and reads the result back (same blocks, the target changed only in
  `Status` and its annotations); otherwise it writes nothing. The approval rule
  refuses a proposal that holds a second `ProposedBy` value at every door.
  `apply_proposal` reads the proposal again under the workspace lock and refuses it,
  before any write, when its `ProposedBy` changed since the first check. The
  rollback annotation key is now `RolledBack:` (it was `Rolled_back:`, which the
  block parser did not read as a field).
