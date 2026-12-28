- A transcript read now ends at the first end of file, and a dry run creates
  nothing. `read_transcript` asked the file for more bytes after its end, so bytes
  that a writer appended at that moment joined a line the read had already ended,
  or added an empty line, and the line numbers moved. A dry run of the summary CLI
  or the corpus bootstrap created the `summaries/daily` folder in a workspace that
  had none. A seeded corpus of 320 generated transcripts (encoded surrogates and
  other invalid UTF-8 at random offsets, decomposed and composed accents, lines over
  1 MiB, files over 2 MiB with the messages at the end, 1 to 500 messages, LF, CRLF,
  lone CR, a byte order mark, empty lines) now holds `read_transcript`,
  `parse_transcript`, the summary CLI and the bootstrap to an independent reference
  reader: the same messages, count and digest, or the same decode error. A read hook
  renames, rewrites, appends to, truncates or unlinks the file during each read, and
  the result must still be the reference result for the bytes of that one read.
  Integrity tests hash every file and folder before and after each dry run of the
  summary CLI, the capture CLI and the bootstrap, for a new and for an already
  summarised transcript. Error tests require each of them to raise for a missing
  transcript, a folder, invalid UTF-8 and an I/O error in the middle of the read,
  also when the bad transcript is the second of three. Nine more corpus files test
  the JSON grammar of one line: a raw control character inside a string (strict
  JSON skips the line), a repeated `content`, `role` or `message` key (the last
  value wins), `NaN`, `Infinity` and `-Infinity` outside the content, big integers
  and floats with exponents, escaped and raw non-ASCII, nested objects and arrays
  in the content, white space around the line, and a top-level value that is not
  an object. A planted fault in the line parse, one for each `json.loads` option
  and one for each of these cases, must make the read differ from the reference.
- A lone surrogate in a transcript no longer stops a summary or a capture. A
  transcript line can hold a JSON-escaped lone surrogate (`\ud800`) in its content
  or role, and a transcript file name an undecodable byte. UTF-8 cannot encode
  either, so the summary CLI, the capture CLI and the corpus bootstrap raised
  `UnicodeEncodeError`, in a dry run too. The rule now: `parse_transcript` and
  `read_transcript` give each lone surrogate as its six-character escape, the text
  the transcript itself holds, and every writer of a transcript path does the same
  (`encodable_text`). Every other character is unchanged. The rule has one known
  ambiguity: a line that holds the six characters `\ud800` as text (the JSON
  `\\ud800`) and a line that holds the lone surrogate itself read the same after
  the write, so the written text does not tell them apart. The corpus now holds
  escaped lone surrogates and two files over 16 MiB with messages after 8 MiB and
  at the very end, one in over 16,000 lines, and the error tests add a transcript
  with mode 000 and a file as a folder of the path; each raise must have the exact
  type, and no entry has an exception handler in its transcript loop.
- A failed check or read on the summary and bootstrap paths now reaches the
  caller. The bootstrap summary door logged a gate that it could not build and
  skipped the summary; it now raises that error and still writes nothing.
  `file_hash` gave the digest of the path for a transcript it could not read, and
  `write_summary` with no `transcript_hash` recorded that digest as the
  `TranscriptHash`; it now raises the `OSError`. The bootstrap ignored a read error
  of a daily log, `CLAUDE.md` or `MEMORY.md` when it collected entity text, and
  `find_recent_transcripts` ignored every stat error; the first now raises, and the
  second skips only a transcript removed after the folder walk listed it. A test
  holds `write_summary`, the summary CLI and the bootstrap to raise when the
  read-after-write check of the summary block fails. Upgrade note: a bootstrap run
  with no governance gate now stops with the gate error. Two more corpus files hold
  role and content text that a reader keeps as written: roles with compatibility
  characters, composed and decomposed accents and other scripts, and escaped and
  raw control characters inside the content. A planted fault for each transform of
  the role or the content (each Unicode normal form, case change, removal or edge
  strip of a character class, replacement of a control character, and cut at a
  length up to 1 MiB) must make the read differ from the reference. The dry-run
  integrity tests also compare the modification time of every file and folder, and
  run again with a read-only summary folder: a dry run takes no lock.
- A file that cannot be read on the summary, capture and bootstrap paths now stops
  the run; only a missing file or folder reads as empty. The summary dedup read of
  the day file, the transcript folder walk, the daily log folder, `CLAUDE.md` and
  `MEMORY.md`, the entities folder and `SIGNALS.md` were checked with `os.path`
  tests that report a permission error as "no file". So a day file that held the
  digest but could not be read gave a dry run that printed "Would write", and a
  transcript folder that could not be listed was left out of the scan. Each now
  raises the `OSError`. An empty day file now gets the day header. A table test
  makes one read fail for each reader on these paths (a file with mode 000 or 200,
  a folder that cannot be searched, a symbolic link loop) and requires the error
  at the caller with no summary or signal block written; an inventory test fails
  when a reader on these paths has no case. Upgrade note: a scan of
  `~/.claude/projects` with a folder the user cannot list now stops with
  `PermissionError`.
- `write_summary` with no `transcript_hash` now takes the digest from
  `read_transcript`: the same buffered reader, the full 64 KB prefix across short
  reads, and the same strict UTF-8 decoding of the whole file. `file_hash` made one
  plain read of the first 64 KB, so a pipe that paused before byte 65,536 gave the
  digest of fewer bytes, and a file that `read_transcript` refuses still got a
  digest. Upgrade note: `file_hash` now raises `UnicodeDecodeError` for a file that
  is not UTF-8 text. An audit hook now counts the opens of each transcript in the
  tests, so every way to open a file counts (`open`, `io.open`, `os.open`,
  `io.FileIO`, `pathlib`, `os.fdopen`): every entry opens each transcript exactly
  once. A transcript hash with a non-ASCII digit or letter (each Unicode digit
  class, full-width forms) raises `ValueError`. A JSON line with more digits than
  `int()` takes (`ValueError`) or nested deeper than the recursion limit
  (`RecursionError`) reaches the caller of every entry, and a day file that is a
  folder stops the summary.
- An ACL file that exists but is invalid now fails closed. `mind-mem-acl.json`
  that is truncated, empty, not valid UTF-8, unreadable, a dangling link, a
  directory, not an object, or that has an `agents` field or an agent policy
  that is not an object, a `read` / `write` / `namespaces` field that is not a
  list of strings, or a `default_policy` other than `read` or `deny` used to
  give every bound agent the shared-read default (or raise). Now a bound agent,
  the admin-token principal included, reads nothing, writes nothing and has no
  namespace until the file is repaired; one bad entry invalidates the whole
  file. The unbound stdio caller is unchanged. The workspace counts as
  configured, so the stdlib HTTP and gRPC reads and the anonymous REST loopback
  opt-in are refused; liveness answers and no transport refuses to start. The
  REST launcher logs `namespace_acl_invalid`. One loader
  (`mind_mem.acl_file`) serves both `NamespaceManager` and
  `namespace_acl_configured`. `init_multi_agent_workspace` creates the ACL
  only when its path is free: a temp file is hard-linked into place, so a
  reader never sees a torn file and a file that another process creates first
  is kept. The new file is created owner-only (mode 0600, narrowed by the process umask). An
  operator who runs the server under another account grants that account read access.
  `DEFAULT_ACL` (also exported by `mind_mem.namespaces`) is now a read-only
  mapping with tuple lists, so no caller can change the shared default;
  `mind_mem.acl_file.default_acl()` returns a fresh mutable copy. The
  `acl_invalid` warning is logged once per distinct invalid state, not on
  every `NamespaceManager` construction. An empty `MIND_MEM_ADMIN_TOKEN`
  grants nothing.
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
- v4 self-edits take the same two-key rule. `propose_edit` stamps the bound principal
  (or the unattributed identity) in a new `block_edits.proposed_by` column, added in
  place to an older table whose rows stay unstamped; `approve_edit` refuses its
  proposer, and an unstamped row outside the operator door, before any write. Its
  `approver` argument now defaults to the resolved approver instead of `"system"`.
- Every explicit lineage kind of a block pair is kept. `co_retrieval` holds one row
  and one kind per pair, so a `derived_from` written after a `cites` on the same pair
  was dropped and corroboration counted the derived block as a second source. A new
  `lineage_kinds` table (seeded from the existing rows) keeps each kind of a pair;
  corroboration, `block_lineage` with a kind filter, `lineage_adjacency` with a kind
  filter, the contradicts-first kernel and the consolidation contradiction reader
  read it.
- An outcome report cannot share the id of another actor's report. The id of a report
  without a run binding joined its fields on a separator that a field could hold, so
  two reports by two actors could get one id, and a verified replay then marked the
  other actor's row verified. Every outcome id is now the SHA-256 of one JSON array.
  Every provenance field (`query_id`, `run_id`, `task_id`, `actor_id`, `session_id`,
  `tool_id`, `evidence`) refuses a control character (C0, DEL, C1), and a verified
  replay upgrades a row only when the stored `actor_id` is the verified reporter.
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
- An erase now reaches every block derived from what it erases. A governed delete
  removed the named block only, so a summary or a re-compression written from it kept
  serving the erased text. The gate's delete scope now computes the full reverse
  derivation closure (a derived block's `DerivedFrom` field, united with typed
  `derived_from` lineage edges; iterative, cycle-safe, no depth cap) and writes
  `Status: tombstoned` on every block in it, after the delete's authorisation row (which
  names the frozen closure ids and the relation that reached each) and before the source
  is removed. The shared admission predicate refuses a tombstone ahead of the per-call
  allow-list and the release set. A closure larger than `derivation_closure.max_closure`
  (default 1000) refuses the whole delete and removes nothing. Gate-owned code sets the
  class per door: the expiry sweep of resolved signals retires (no propagation), every
  other door erases; the class is keyed on the code of the door that enters the delete
  scope, so no caller argument or metadata key sets it. A block derived while the delete
  scope is open is tombstoned when the door body is done. The SQLite index (searchable
  rows, released withheld rows, the served block count) also refuses a tombstone that a
  release decision names. Typed lineage edges of every kind are exempt from the 30-day
  retention prune, which drops only old co-occurrence rows. Only a `derived_from` edge
  reaches a derived block: a co-occurrence row or a typed edge of another kind never
  enters the closure. A pending or quarantined derived block is in the frozen closure, in
  the ceiling count and in the late pass, so `include_pending` recall serves none.
  The walk goes on past every block it reaches, by either relation. `DerivedFrom` is read
  in every form the Markdown parser gives: a scalar, a comma list, a `- <id>` list (also
  after a scalar), ids split by spaces, tabs or a continuation line, an inline `[a, b]`
  list with or without quotes, and the earlier value of a repeated key.
  The closure reads every corpus a user tool or resource serves: the root corpus and,
  on a Markdown-family backend, `shared/`, each `agents/<id>/` and each declared custom
  namespace. Each tombstone is written through the store of the namespace that holds
  the block. The erase fails closed: a corpus that cannot be read, or a held copy that
  cannot be tombstoned (ciphertext under a namespace root, a copy outside the canonical
  file a write reaches, two copies in one corpus), refuses the delete before its
  authorisation row, and a copy that cannot be read or written when the tombstones are
  written stops the scope before the source delete. The authorisation row names the
  namespace of each tombstone, and names apart an id that only an edge reaches and no
  corpus holds. A failed late tombstone pass still records the removal of the source.
  No apply op removes a block today, so no apply reaches the delete scope; a tombstone
  write made inside an apply's op span would be in its undo journal.
  Every derivation producer names its sources in `DerivedFrom` inside the governed write:
  a recompaction proposal (every source, instead of 14 source tags), relation signals,
  contradiction and drift findings, dream-cycle entity stubs and entity-ingest signals.
  Entity ingest and the intel scan no longer mine a withheld or tombstoned block, so its
  text is not derived again under a new id, and an entity stub keeps its mined excerpt on
  one line so a newline in mined text cannot open a field.
  The MCP edge door `add_block_edge` is admin scope; the other edge writers are the
  operator CLI and the importer's wikilink pass (kind `cites` only), so no USER-scope
  caller can change a closure. The door document names the operator remedy for each
  refusal. An undo withdraws the records an apply created and does not reach their
  derived blocks yet.
  A `derived_from` edge now reaches the closure when its pair first held another kind
  (`supports`, `cites`, `contradicts`): a set-once `derives` column records the call and
  the first kind stays. The closure also reads every kind the `lineage_kinds` table
  kept, so a `derived_from` call made before the `derives` column existed is reached
  too. The edge read escapes the workspace path in its database URI, so the edges of a
  workspace whose path holds `#`, `?` or `%` are read too. The intel scan reads its
  sources through the shared admission filter, so it no longer mines a block with an
  unadmitted or unrecognised status or a revoked credential.
  With `block_store.replicas` configured, the erase plan and its late pass read the
  corpus from the primary, so a derived block a replica has not received yet is still
  tombstoned. The late pass tombstones a new copy of a planned id that a writer made in
  any namespace while the delete scope was open. Released withheld rows are matched with
  tombstones excluded in the query, before its result limit, so tombstones named by a
  release can no longer fill the window and hide a released pending match.
  Erasing a derived block never reaches its source: each place a `derived_from` link
  is kept (the `DerivedFrom` field, the row kind, `lineage_kinds`, the `derives` flag)
  is read from the derived block to its source. On a row store the closure reads
  pending, quarantined and tombstoned rows too, from the primary or from a single
  store, so a block derived from an inactive block is reached. Every tombstone check
  reads the status in any spelling (`Tombstoned`, `TOMBSTONED`), and a derived block
  that is already a tombstone stays in the frozen closure and in the ceiling count.
  A tombstoned copy never hides a live copy of the same id in its corpus: every copy
  counts, so two copies in one corpus refuse the erase, and a tombstoned copy in another
  corpus refuses nothing. After the tombstone writes, a new read of each corpus they
  touched (the root corpus and each namespace) stops the erase before the source goes
  when a copy of a planned id is still live; this read runs also when no tombstone was
  written. The encrypted root is read file by file, so the check of the canonical file
  runs there too. The erase plan reads a Postgres store as its schema stands and runs no
  schema bootstrap on the store, its primary or any replica (that bootstrap created a
  dropped deletion journal again, so a delete with no journal removed its row); only a
  schema that cannot be read is bootstrapped, and the read after that bootstrap keeps
  the inactive rows too. The released withheld rows of the strongest match fill the
  result window, ahead of weaker rows. The date bound (`since`, `until`) and the
  caller's readable root files narrow the released rows in the same query, before its
  limit. The read after the tombstone writes reads a namespace whose only planned copy
  is the twin of an id whose first copy is in the root corpus. Tests also pin that a block
  whose status is not text is withheld under a per-call allow-list without an error, that a
  typed lineage edge keeps its weight as a real number and refuses a weight that is not a
  number, and that a landed signal names every source its producer gave, in order, as text.
  An erase plan is frozen, compares and shows only its closure (not the copies it holds),
  stamps its closure in id order, and its default ceiling is 1000.
  `mind_mem.read_own_write` gives the primary read and the fallback read their own typed
  names, and the hard-negative summary of `mind_mem.retrieval_graph` is typed as a map of
  numbers, so the type check passes on mypy 2.5 too.
  The index binds a status that holds the tombstone word in a list, tuple, set or dict
  into its `status` cell as the word itself, so a release no longer readmits it at the
  FTS door, the graph boost or the admitted counts. The index admission filter admits
  no empty id, so a hand-made index row with an empty id is not served as a graph
  neighbour.
  The digest that a single-block delete expects (`If-Match`, else the door's own read) is
  compared before the first tombstone, so a refused delete changes nothing. An erase that
  stops after its first write is told, not undone: the MCP and HTTP doors answer with
  `erase_incomplete` (HTTP 409), which holds `source_removed`, `tombstoned` and
  `still_live`, and `error` says how to finish the erase. A second call that the same cause
  stops gives the same state, not a plain server error. A delete removes the block of the
  workspace store only: `other_copies` names each namespace that still holds a live block of
  the id, an id that only a namespace holds is not found (404) and changes nothing, and a
  reply says `verified: false` when the corpora were not read or the plan of the erase was
  refused. A store that refuses to start answers with its refusal body and nothing else. A
  missing file is no longer
  told as a missing block while the block is stored. On an encrypted store the erase derives
  its key one time, for every namespace; the MCP tool derives it one more time at its door.
  `POST /clear` also names what it removed, what is left and each block that an error kept, and it answers `ok: false` for
  such a block. No reply of a delete door holds a server path or the text of an error. The
  removal record and the late tombstone pass no longer depend on each other, and a delete
  with no rationale is refused before any corpus is read.
  A tombstone is a valid status in every corpus, and the ids that a tombstoned block still
  names need not resolve, so the validators pass and a governed apply runs after an erase.
  Entity ingest names each scanned file from the workspace root, so with the content
  lifecycle policy on it mines admitted blocks again, and it parses each text one time. An
  erase reads its edges in a workspace whose path is not valid UTF-8, and a source given to a
  producer as one text is one source. A mined entity whose text is outside every block names
  no source, so no erase reaches it, and it is logged.
  Known limit: a `derived_from` edge recorded before the `lineage_kinds` table existed, on a
  pair that already held another typed kind, was never stored, so an erase does not reach
  that derived block. Remedy: record the edge again, before the erase.
- A read replica is now read. A replica store ran its own schema step on its first
  read, a hot standby refuses DDL, and every read fell back to the primary, so
  `block_store.replicas` served nothing. The primary now owns the schema step.
- A write door no longer refuses a good write while the replica is behind. The
  read-after-write check (`create_block`, apply create, inbox write, migrate copy,
  `land_batch`), the digest a governed update or delete expects, the holder of a
  taken id and `stored_digest` read the primary through `get_by_id_primary`
  (`mind_mem.read_own_write`). Measured on a streaming replica: with replay paused,
  create, apply create, inbox, migrate copy and `land_batch` refused 5 of 5 good
  writes before and 0 of 5 after; a dropped or changed write is still refused.
  `get_by_id` and `get_all` on the replicated store still serve the replica, so a
  reader with no write of its own can see a copy older than the last write.
  Test cover: each reader that decides a write (`stored_digest`, the apply create
  precheck and `taken_new_ids`, the inbox same-drop check, the migrate copy
  exists branch, the closed-slot list of supersede) has a test on a fake replica
  store that fails when the reader goes back to the replica copy; the doors
  (create, land batch, migrate copy, apply create, update, delete, inbox) also run
  on a live primary with a streaming replica, with replay paused.
- An update or delete is now read back from the primary after the write. `write_unchanged`
  refuses (`WriteVerificationError`) a write the primary dropped or changed, and
  `delete_unchanged` refuses a delete that left the row. Before, a dropped update or
  delete returned ok. The closed-slot check of append and supersede lists the active
  blocks from the primary (`get_all_current`), so a record that just landed is seen.
  On Postgres that read-back runs outside the row lock. A write that another door
  replaced a moment later (its row is stamped after ours) is not refused as lost;
  a write that left the row as it was, or an older one, still is. A delete is
  judged the same way against a record another door made again. A dropped delete
  inside `POST /clear` now answers 409 with `erase_incomplete` and names the ids
  it removed before it stopped, or 500 when it removed none (it was reported
  `ok`), and a dropped re-stamp of `reindex_dirty` stops the run instead of counting as a skip. A failure of the primary schema
  step is no longer counted against the replica's circuit breaker.

- `train/resume_pod_train.sh` starts the training pod with `POST /v2/pods/{id}/action`
  and body `{"action":"start"}`. It does not call REST v1 `POST /pods/{id}/start`.
  A non-2xx response prints the problem `title`, `detail` and `errors`, and the
  script stops. If this run leaves the pod in `PROVISIONING`, `STARTING`,
  `RUNNING` or `ERROR`, and training launch is not confirmed, the script sends
  `{"action":"stop"}` and waits for `EXITED` or `TERMINATED`. If that status
  does not appear, the script exits non-zero and reports that compute may still
  be billed. A pod that is already `RUNNING` is not stopped. The script does
  not send `terminate`.
- Code-scanning findings closed at the cause: rollback confines the receipt
  timestamp to the applied-snapshots directory before any filesystem call; `scan`
  reports a generic world-staleness error (detail stays in the server log) instead of
  the exception text; two install-path `assert`s that guard runtime behaviour are now
  explicit exceptions, so they hold under `python -O`.
