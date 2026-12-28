- Exception text no longer reaches API callers (code-scanning #294). On a
  non-Markdown backend the workspace check formatted the block-store exception (a
  DSN, host, user or path) into the error that every ws-gated MCP tool returns and
  that `GET /v1/scan`, `GET /v1/block/{id}` and `POST /v1/recall` forwarded. It now
  names the backend and the failing step, and the detail goes to the server log. The
  same applies to the recall warnings (abstention verdict and sidecar write, explain
  annotation, hybrid fallback) and to the `approve_apply` message (precondition
  errors, workspace lock). The REST layer no longer echoes non-JSON tool output.
- `mm install` / `mm install-all` no longer overwrite a client config they
  cannot parse. A Cursor, Windsurf, Zed, Gemini, Continue, Cline, Roo,
  Copilot CLI, Claude Code or OpenClaw config that is JSONC, invalid JSON,
  not a JSON object, or unreadable used to be replaced by a file holding
  only the mind-mem entry. Such a file is now left byte-identical and the
  result is `skipped` with a `reason` and the stanza to paste by hand.
  Every change to an existing config takes a timestamped
  `.bak-mind-mem-*` copy first and is written atomically.
- The temporal hard filter no longer empties recall: when the resolved window ("last month")
  excludes every candidate, the unfiltered ranking is kept. Blocks are dated by when they were
  recorded, so an event mentioned later used to become unanswerable ("no record").
- Hybrid fusion no longer erases a leg's metadata: the fused hit is still a copy of the
  freshest leg's dict, but fields only another leg returned (the lexical leg's `speaker`,
  `DiaID`, `tags`) are now kept, so evidence packers render the speaker and source id of
  every fused hit.
- The single-model cross-encoder (hybrid post-fusion and the recall core) now loads the
  configured `cross_encoder.model` / `cross_encoder.device`; it previously always loaded
  the default MiniLM cross-encoder whatever was configured.
- Hybrid retrieval applies lifecycle validity once across direct, CLI and MCP
  calls, before the final result limit. Indexed BM25 uses bounded additional
  candidates when validity is enabled so expired top hits can yield to fresh
  results; disabled behavior is preserved.
- Graph backfill reads the configured storage backend and admits its source
  corpus before extraction. Quarantined sources, revoked credentials and
  ambiguous source IDs cannot feed proposed graph edges; unavailable backends
  no longer appear as a successful empty backfill.
- Native top-k validates integer and C-ABI bounds and matches the reference
  behavior on boundary inputs.
- Runpod launch requires an approval bound to the exact selected training
  configuration; changing the configuration invalidates that approval.
- PostgreSQL recall warnings describe the selected backend accurately.
- MCP initialization reports the MIND-Mem package version independently of
  the FastMCP dependency version.
- Release SBOM generation derives package contents and dependencies from the
  built wheel, with artifact identity checks. The published 5.0.3 archives and
  their original release records are unchanged.
- PyPI publication waits for successful SBOM generation and validation, so a
  failed SBOM job blocks the package upload as well as the GitHub release.
- Wheel validation checks original ZIP member names before platform
  normalization. Malformed-name tests preserve the original archive bytes
  and cover Windows separators, NUL truncation and duplicate names.
- Model-card alignment checks use the canonical Hugging Face card and preserve
  the distinction between runtime tooling and the existing trained checkpoint.
- Roadmap publication status distinguishes the published 5.0.3 release from
  subsequent integration work.
- Governed records keep their own identity when many writers share one store.
  Proposals from `propose_update`, `propose_edge` and `propose_entity_merge`,
  captured signals, contradiction and drift findings, session summaries, skill
  mutations, inbox drops (text, PDF, image, audio) and dream-cycle entities
  claim an id with a create-only write (or under the file lock that serialises
  the id counter): a writer that finds its id taken moves to the next id, or is
  told the id is taken, and never replaces the record that is there, across
  processes and threads, and for the Postgres store across workspace folders
  and hosts that share one database. A retry of an inbox drop that finds its id
  taken by the same drop returns that id instead of storing the drop again, also
  when several processes send the same drop at once: the create-only write is
  the claim, and the holder is read again past the Markdown store's cached file
  list. The first switch of the audit chain database to WAL mode by several
  processes at once is tried again instead of failing with "database is
  locked". An
  agent message is written with the create-only write: a message id that
  another record holds is refused with an error. When a day has no free signal
  id left, the write fails with an error instead of reporting success.
  `mm migrate-store` creates each row only under a free id: a destination id
  that holds the same content (every field, lists included) is left as it is,
  and one that holds other content is skipped, named in the receipt, and the
  command exits 1.
- An ingest event (`ingest-serve`, also a WAL replay) and an imported record
  take an id derived from their content. When a record already holds that id,
  it is kept as it is, fields an operator added since included: the drain
  result lists the id under `duplicates`, and a re-import does not count it as
  imported. The inbox archive moves a processed drop under a name no other file
  holds (`notes.txt`, then `notes-2.txt` ...), so two drops with one name in
  one second keep both originals and both error notes.
- An applied decision is created the same way. Applies on one Postgres database
  run one at a time (an advisory lock), and
  applies in one workspace folder run one at a time (the workspace lock), so
  when two workspace folders stage the same decision id, the second apply is
  refused before any snapshot, names the id, and changes nothing. Each apply's
  snapshot takes an id that no other apply holds, in its folder and on its
  Postgres schema (`<UTC second>`, or `<UTC second>-<n>` for a later apply in
  the same second); `rollback` and `rollback_proposal` accept both forms. A
  failed apply, its retry, a crash replay and an operator rollback undo an
  apply in one way on both stores. Each record goes back to the state it had
  just before the apply first wrote it, and only if it still holds exactly what
  the apply wrote, with no other write since the apply's first write of it.
  Every other record stays as it is. The reply and the RESTORE record name each
  record that was kept, with the reason (`changed`, `removed`,
  `rewritten_same_content`, `foreign_between`, `wid_unknown`); the RESTORE
  record has the same form on both stores. The apply journals each record as
  it stood at its first write of it, under that write's lock (on Markdown a
  line written and synced before the file is replaced; on Postgres a row in the
  write's own transaction). A record write gets a new write id (on Postgres
  the row's transaction id, on Markdown a random id kept beside the file), so a
  write of the same content is a new write. The undo never copies a file and
  never takes a record from a snapshot copy. The orphan sweeps of a failed
  apply remove only a file that the apply itself created and that then holds
  no record, and never a lock file or the deletion journal.
  When a failed apply cannot take its locks in time, nothing is restored. The
  undo stays pending and runs again at the next apply in the workspace or with
  `mm apply-undo <workspace> <snapshot>`. It keeps every write made after the
  failure. The receipt reads `restore_pending` and the proposal `deferred`
  until it ran.
  `restore_snapshot` now undoes only an apply that its snapshot records (a
  pending undo); for any other snapshot it refuses and names the explicit
  rewind (`rewind_snapshot`, or `store.restore` under a RESTORE admission).
  The commit point of an apply is its proposal's `applied` status line: a
  crash after it keeps the apply, a crash before it is undone by the replay.
  `mm wal-replay` takes the workspace and database apply locks, or refuses.
  A pending write-ahead entry written by 5.0.3 is never written back
  automatically. It closes with no write when its file still equals its copy
  record by record. Otherwise it stays pending with the differing records
  named, and `mm wal-status` and `mm wal-resolve` show and settle it
  (`--keep-live`, or `--restore <id>=<live digest>`, a compare-and-set).
  `mm record-integrity` and every apply reply name each such entry and each
  pending undo until it is settled.
- An operator rollback (`rollback`, MCP `rollback_proposal`, REST
  `/v1/rollback_proposal`) is all or nothing. If any record that the apply
  wrote has changed since, also to the same content, the rollback is refused,
  names the records and changes nothing. It is also refused when the apply
  changed nothing and when the snapshot does not record its apply (a snapshot
  taken before 5.0.4). An unrelated record in the same file no longer blocks a
  rollback. A rollback waits for the same workspace and database locks as an
  apply, and from its check through its writes it holds the locks that a write
  of those records takes (on Markdown the file locks; on Postgres a write gate
  that every row write and delete waits for), so no door writes in between.
  A rollback that stops after its undo and before its receipt and proposal
  status are written stays pending: `mm wal-status` and `mm record-integrity`
  name it, and the next replay or `mm apply-undo <workspace> <snapshot>` writes
  the receipt and the proposal status (`rolled_back`) once. A rollback refused
  because a record changed between its check and its write writes nothing and
  leaves no undo pending, and its reply says so. On Postgres an undo also puts
  back the created and updated times of each row, so `mm record-integrity`
  finds no rewrite after a correct undo when no other writer wrote a row after
  the apply. A row that another writer rewrote is kept, and the survey still
  shows it as rewritten, because it was.
- The status write of a proposal (apply, reject, rollback) takes the lock that
  staging takes. Before, it took another lock file, and a proposal staged
  during a status write was lost while its caller was told it was staged. The
  rollback receipt and the deletion journal also take the lock their other
  writers take. The Postgres deletion journal keeps every deletion of an id
  (key `(block_id, deleted_at)`); an existing journal moves to the new key in
  place and no row changes. A Postgres delete whose journal write fails now
  fails, and the row stays; before, the error was dropped and the deleted
  content was journaled nowhere.
- Every door of mind-mem that changes a record writes create-only or
  compare-and-set. The check runs inside the store's write, under the write's
  own lock (the file lock on Markdown, the row lock on Postgres). A door whose
  read is out of date gets a refusal that names the record: re-extract lists it
  under `refused`, `DELETE /memories/{id}` answers 409, `POST /clear` and the
  MCP `delete_memory_item` tool name it, and the signal and archive sweeps keep
  and name it. `write_block` and `delete_block` called directly with no
  expectation keep their documented replace and remove behavior.
- `update_field`, `append_list_item` and `supersede_decision` inside an apply,
  the `mm anchor` re-stamp and the relation-signal approval write a block only
  while the stored record still has the digest (every field, lists included)
  of the record they read. When another writer changed it in between, the write
  is refused: the apply fails and rolls back, the re-stamp skips the id, and
  the approval reports an error for that signal. `supersede_decision` checks
  its target before it creates the successor, so a stale read stops it before
  any write. The rollback of that apply keeps the other writer's record as that
  writer left it, also when the apply had written the record earlier. On
  Postgres the check runs on the locked row inside the write's own transaction.
  On Markdown it runs inside the write, under the file lock the write holds, so
  a door that read a record while a failed apply's restore held that lock is
  refused after the restore; before, it passed the check, waited for the lock
  and wrote the failed apply's version back over the restore.
- The doors that create the records above (except ingest events and agent
  messages), the new decisions of an apply and `mm migrate-store` read each
  record back by its id before they report success (one shared check of every
  scalar field; `mm migrate-store` compares every field). Slot proposals
  (`propose_slot_update`), `lint_autofix`, quarantine release proposals and an
  operator rollback are not read back. The
  `propose_update`, `propose_edge` and `propose_entity_merge` replies name the
  record with its digest (`block_id` or `proposal_id`, `record_digest`,
  `verified`), and the `approve_apply` reply names each record the apply
  created. The same proposal sent twice stores one record and the second
  reply says `duplicate`; a retry with a different rationale, or a statement
  that differs within its first 500 characters, is a new record. The same holds
  for typed-edge proposals (another confidence or validity window is a new
  proposal). An entity-merge pair has one proposal: the insert itself decides,
  so of processes that send one pair at once, one creates it, a caller with the
  same rationale is told `duplicate`, and a caller with another rationale is
  refused with a reason. A claim that finds its id taken is not listed as
  landed in the audit trail. The scan takes the proposal-file lock the other
  proposal doors already hold. New read-only command `mm record-integrity`
  lists the days and ids in a store that show signs of an earlier replaced
  record, from the audit trail and from the store's stored created and updated
  times. Existing stores open unchanged and no id is reused.

### Benchmarks

- LoCoMo workspaces include what a turn shared: the image description is stored with the
  turn text as `[shared image: ...]`.
- The LoCoMo evidence budget scales with `top_k` (500 characters per block, never below the
  historical 6,000; `MIND_MEM_EVIDENCE_MAX_CHARS` overrides), so raising `top_k` no longer
  silently drops retrieved blocks from the prompt.

