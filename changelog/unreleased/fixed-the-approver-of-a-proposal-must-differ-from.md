### Fixed — The approver of a proposal must differ from its proposer

- The approver of a proposal must differ from its proposer. Each staging store now
  has one writer that stamps the principal the transport bound, or the unattributed
  identity: `mind_mem.proposal_sink` writes `ProposedBy` on every staged proposal
  (`propose_update` with `supersedes`, `propose_slot_update`, `lint_autofix`, scan
  proposals, import releases) and on relation signals, and reads its own output back
  before a byte lands, the way the file reader reads it (one block, one `ProposalId`,
  one `ProposedBy`, no replaced value). No stamp writer stores a principal that holds
  a line separator (CR, LF, VT, FF, FS, GS, RS, NEL, LS, PS) or any other control
  character, and an approver or a stored stamp that holds one is refused at every
  door; the graph store writes `metadata.proposer` on edge and entity-merge
  proposals. A CI test walks the live tool registry, so a new staging or approval
  door without its driver fails. A bound caller that declares a different
  `actor_id` is refused before any write. `apply_proposal`, `approve_apply`,
  `KnowledgeGraph.approve_edge`, `KnowledgeGraph.approve_entity_merge` (new
  `approver` argument on each) and `graph_ingest.approve_relation_signals` refuse
  an approval by the stamped identity (compared after strip and casefold) with an
  explicit `Self-approval refused` error, before any write; the caller-declared
  `ActorId` is never read. An approval needs a named approver: a blank approver is
  refused for every record, at every door. A record with no stamp (legacy or hand-written) is approved
  only through an operator door granted by name (`mind_mem.approval_identity.approving_as`:
  `mm review`, the apply CLI, `mm graph-backfill --approve`). Inside a transport
  tool call the approver is the bound identity only, never the server's OS account
  or a name the caller passed. A refused `derived_from` edge never reaches the
  lineage rule above.
