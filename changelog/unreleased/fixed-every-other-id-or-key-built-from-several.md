### Fixed — Every other id or key built from several fields reads back one way

- Every other id or key built from several fields reads back one way. Ids that other
  records keep (graph edge and proposal ids, lineage and causal edge ids, import block
  and batch ids, the skill mutation fingerprint, the graph schema and pipeline hashes,
  release-set and id-set digests, tool-output handles) keep their join and their
  values, and refuse a separator inside any field before the last one
  (`mind_mem.preimage.checked_join`). The interaction signal id, the structured
  capture signal key and the read-back record digest are now JSON arrays. The corpus
  stamp bypasses the recall cache for a file name that holds its separator, and the
  extraction statistics key refuses a colon in the operation or content type.
- Upgrade note: with no bound identity (the default stdio transport), no caller
  approves an unattributed proposal over MCP or REST (use `mm review`), and all
  outcome reports count as one actor. Proposals and relation signals staged before
  this release carry no stamp: approve them through `mm review`, the apply CLI or
  `mm graph-backfill --approve`. An edge or entity-merge proposal staged before it by
  an unbound caller has no `metadata.proposer`: stage it again, or approve it from a
  library call inside `approving_as`. The id of an outcome report with no run binding
  changed format (the SHA-256 of one JSON array, no longer of a separator join): a
  report filed before this release and filed again after it gets a new id, so it
  stores one more row. Row counts change; the corroboration counts do not, because
  they count distinct verified actors. A structured capture signal
  landed before this release and captured again after it is not matched as a duplicate.
  A blank approver approves nothing: unauthenticated gRPC, stdio MCP and the
  loopback opt-in of REST and MCP HTTP refuse every approval (use `mm review`).
  REST and the stdlib HTTP transport now name the static tokens as MCP HTTP does:
  `MIND_MEM_ADMIN_TOKEN` is `mind-mem-admin` and `MIND_MEM_TOKEN` is
  `mind-mem-user` (REST said `admin` and `user`, the stdlib HTTP transport a token
  digest), so REST audit records, `ActorId` and the stdlib HTTP audit actor show the
  canonical names. The older names `admin` and `user` are the same approval
  identity, so an API key or OIDC subject named `admin` or `user` is the static
  token for the self-approval rule. A static-token caller with no ACL entry for its
  canonical name uses the entry of its older name before the pattern step; an
  entry named `admin` or `user` that was written for another subject now applies to
  the static token on MCP HTTP too.
