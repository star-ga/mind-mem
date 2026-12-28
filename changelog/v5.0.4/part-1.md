## [5.0.4] - 2026-12-23

### Security

- The repository holds no compiled file any more. `libmindmem.so` lay in its root, where the
  loader never looks (it reads `lib/`), so nothing changes for a user. No wheel and no sdist on
  PyPI held a compiled file. `scripts/public_text_gates.py` now refuses a tracked
  library, object file, program, byte code file or archive, by its name or by its first bytes and
  with no exception list, and `scripts/check_built_integrity.py` refuses a wheel or an sdist that
  holds one. `scripts/native_code.py` lists the formats.
- A search no longer shows the text of a block that was erased, tombstoned or
  quarantined after the index was built. The rows of an index are copies, and
  `mind-mem-recall` (with `recall.backend` `sqlite` or `vector`),
  `python -m mind_mem.sqlite_index query`,
  `python -m mind_mem.recall_vector --query`, `HybridBackend.search` and
  `recall_vector.search_batch` gave them out as stored. With a vector index this
  was so after a rebuild of the text index too. Now each of them keeps a row only
  while its source file holds the block and the read admission serves it, and
  takes the id, type, excerpt, file, line, date, status, tags and speaker from the
  block as it is now. A row that names no source file, or whose file no longer
  holds the block, is not shown. In a database store these searches
  ask the database and no local file: each row is checked by its block id against
  the status and the releases that the database holds, and it is shown only while
  the block is in the namespace that the index names. An error withholds the rows
  that it leaves unchecked and is logged. An edited block is shown with its current
  text and the score of the index. `recall()` with `recall.backend` `sqlite` or
  `vector` withheld erased and quarantined blocks before, but showed the old text of
  an edited one, and now shows the current text too. A withheld row is dropped after
  the index applied the limit, so a command can print fewer rows than `--limit`
  until the index is built again. A search over an index reads the source files of
  its hits again; the default scan reads no more files than before and gives the
  same results
  (`tests/test_search_exits_serve_current_blocks.py`,
  `tests/test_search_exit_rows.py`).
- The reason of a rollback and of a rejection passes the workspace's
  `v4.redaction` policy before any state change. `apply_engine.rollback` (and
  `rollback_proposal` over MCP, REST, gRPC and `staged_change`) wrote the
  operator's reason into `APPLY_RECEIPT.md` and the proposal file as given, and
  `reject_proposal` (and `mm review --reject`) wrote it into the proposal file
  as given, so a credential pasted into a reason was stored in clear under an
  active policy. Now `flag` stores the reason as written with one audit entry,
  `redact` stores `[REDACTED:<detector>]` in each file, and `reject`, a
  malformed policy or a configured detector that fails refuse the rollback or
  the rejection with nothing changed, with the reply keys of `propose_update`
  (`redaction_refused`, `compliance_config_invalid`,
  `compliance_detector_failed`). The workspace's detector subset and plugins
  decide. A rollback runs the screen after its read-only refusal checks, so a
  refused snapshot leaves no audit entry. `reject_proposal` reports
  `reason_preserved` only when the stored text is the supplied text, with no
  redaction and no escaped line, and its refusal carries `_schema_version`. Text that
  crash recovery writes is not screened. With the policy off (the default) the
  reason is stored as written. A ledger that does not take the audit entry of the
  screen refuses with `redaction_refused` too, with nothing changed; the error
  left the door before (`tests/test_rollback_reason_screened.py`,
  `tests/test_reject_reason_screened.py`, `tests/test_reason_screen_adapters.py`,
  `tests/test_reason_door_registry.py`, `tests/test_reason_program_text.py`).
- A multi-line reason whose later lines start with `-` (a PEM armour line, a
  list item) no longer makes the proposal status write refuse after a rollback
  restored its records, under `off` and `flag`: the reason sanitizer escapes
  each such line with the block reader's own continuation rule
  (`tests/test_reason_multiline.py`).
- The reason of `mm chain recover --reason` (and of
  `EvidenceChain.recover_by_reanchor`) and the reason of a model revert
  (`WeightRegistry.revert`, `model_gate.revert_weights`) pass the `v4.redaction`
  policy before any state change. The recovery wrote the reason into the anchor
  record of the new evidence segment as given, and the revert wrote it as the
  `detail` of a promotion-ledger event as given. The recovery takes the policy of
  its workspace (with no workspace named, the folder that holds `memory/`; for a
  store in another folder, the folder above it if that holds a `mind-mem.json`,
  else its own folder; `mm chain recover --store` with no workspace argument
  follows the same rule, not the current folder) and
  screens after its read-only checks, before the archive is made. The promotion
  ledger (`model_promotions.json` beside the gate registry, in `~/.mind-mem` by
  default) is no workspace file, so the `mind-mem.json` of the folder that holds
  it decides (`~/.mind-mem/mind-mem.json` by default, else the ambient config),
  and the audit entry goes to that folder. `flag` stores the reason as written
  with one audit entry, `redact` stores `[REDACTED:<detector>]`, and `reject`, a
  malformed policy or a configured detector that fails refuse with nothing
  changed. With the policy off (the default) the reason is stored as written.
  A failing detector plugin through `mm chain recover --reason` and through `WeightRegistry.revert` /
  `revert_weights` refuses with `compliance_detector_failed` and leaves the
  files and both ledgers as they were (`tests/test_chain_recover_reason_screened.py`,
  `tests/test_model_revert_reason_screened.py`).
- `delete_memory_item` (MCP) gives a failed delete a fixed key and message, and the
  facts of the erase beside them. A refusal of the governance gate answers
  `{"error": "governance_refused", "message": ...}` with the command that repairs the
  usual cause (`mm bind`), and `detail` names what refused. An error that the door does
  not expect (a damaged binding file, a failed removal) answers `{"error":
  "delete_failed", "message": ...}`, and the message names the Markdown corpus or the
  block store. When the erase got as far as its plan, both hold `other_copies`, or
  `verified: false` if the plan was refused; a refusal before the plan holds `detail`
  only. A store that does not start answers with the refusal of its backend. A partial erase, a record that changed after the read, a file that is not
  UTF-8 and a block that is not found have their own replies, and a missing corpus file
  is named from the workspace root. The tool returned the exception text
  (`Delete failed: <text>`), which can name a server path or a stored value. The local
  log line of every delete door (MCP, `DELETE /memories/{id}`, `POST /clear`) now holds the
  cause and the errors behind it, with each secret-shaped value replaced and the paths of
  the workspace relative to it. Other log lines, such as the failed start of an encrypted
  store, can name the workspace folder (`tests/test_mcp_delete_reply_table.py`,
  `tests/test_delete_failure_reply.py`).
- No MCP tool answers a failure with a server path. The four graph doors
  (`graph_add_edge`, `approve_edge`, `approve_entity_merge`,
  `reverse_entity_merge`) returned the text of a refusal of the governance gate,
  which names the workspace. They now answer with the `governance_refused` key and
  a fixed message that names their own act. The broad handlers of the other tools
  (`verify_chain`, `list_evidence`, the anchor, calibration, truth-page, core,
  compaction, health and staleness tools, `dream_cycle`, `chat_with_memory`,
  `traverse_graph`, `sign_model_tool` and others) name what failed and the error
  type; the local log holds the cause. `encrypt_file`, `decrypt_file` and the
  vector state of `memory_health` keep an error text that holds no host path and
  no secret-shaped value. The `ledger_error` of `recall`, `prefetch`,
  `recall_with_axis` and `chat_with_memory` and the `errors` of a dream cycle
  follow the same rule, and a feature that is off for a broken config names that
  file, not its folder. One middleware at the edge of the server covers every
  tool and resource. An error that leaves a tool: an OS error, a refusal of the
  gate and any text with a host path or a secret-shaped value get a fixed text,
  and a refused argument is still named. The text that Python writes for a value
  that is no number is withheld as well, because it repeats the value. A returned reply: in its diagnostic
  values (`error`, `message`, `log`, `stderr` and the other keys of
  `reply_edge.DIAGNOSTIC_KEYS`) the workspace reads `<workspace>`, and the
  package, interpreter, home and temp folders of the server read `<server>`, and
  so do the folder of the arch tool (`ARCH_MIND_BIN`, or `arch-mind` on `PATH`)
  and the folder above it; a path that the caller passed comes back in the
  caller's spelling, up to 64 paths of a call. This covers the
  printed log of `approve_apply` and `rollback_proposal` and the `stderr` of the
  arch tools. A check or a benchmark below a tool gives its error by the same
  rule: `governance_health_bench` showed the path of a corpus file that it could
  not read in `contradiction_detection.error`. `index_stats` names the workspace
  of the kind index by its folder name, not its path, and so do
  `mind_mem_verify` and `governance_health_bench` in `workspace`. Recall results,
  block text and exports are not changed
  (`tests/test_delete_failure_reply.py`, `tests/test_mcp_failure_replies.py`,
  `tests/test_mcp_reply_edge.py`, which calls every registered tool and resource
  in seven workspace states, `tests/test_published_error_text.py`,
  `tests/test_mcp_exception_text_registry.py`, which lists each remaining use of
  an exception's text in the tools and in every module below them).
- No MCP reply shows a value of `mind-mem.json` that is no plain name (letters,
  digits, `_` and `-`, at most 40 characters) or that has the shape of a secret.
  A key or a DSN in the wrong field came back in an error: an unknown
  `block_store.backend` in the reply of about 55 tools, `governance_mode` in the
  log of `approve_apply`, `recall.vector_weight` and `recall.rrf_k` in
  `config_warnings`, the redaction, provenance and vocabulary settings in a
  refusal, `recall.model` in the codebook of `index_stats`, and the folders of
  `v4.world_staleness.roots` in `scan`. A refusal of the store now names the
  field in `field`, and where a reply shows a value of the config it reads
  `<value not shown>`. A root of the staleness
  check is named by its folder, and a root that is not there is only counted.
  `pipeline_status` follows the rule for `inputs.backend` and `inputs.model`, so
  a model name with a `:`, a `.` or a `/` is not shown there
  (`tests/test_config_value_replies.py`, which sets each field that
  `docs/configuration.md` documents to a key and to a DSN and calls every tool).
- `recall` names the cause when its attestation cannot be made. It answered
  `ledger_error: "KeyError: 'config_hash'"`, the error of the next step
  (`tests/test_published_error_text.py`).
- A reason that passed the redaction screen and was then not stored leaves a
  second audit entry that says so. The entry of a `flag` or `redact` pass is
  written before the state change; when the recovery, the rollback, the rejection
  or the model revert failed after it, that entry read as a done act. For a
  rollback this covers every step up to its end, the checks after the undo and
  the write of the receipt too; when the receipt or the proposal file already
  holds the text, there is no second entry (`tests/test_late_refusal_recorded.py`).
- On Windows a write of the store no longer fails because another process reads
  the file, and a read no longer fails because another process replaces it.
  Windows refuses `os.replace` while any handle is open on the target
  (`PermissionError: [WinError 5]`), and refuses an open while the replace
  holds the file; the corpus readers take no lock, so a delete or a write that
  held its file lock was refused. A refused read was reported as something
  else: a chain seal as absent, `memory/intel-state.json` as the defaults
  (`governance_mode: detect_only`), an encrypted corpus as not encrypted.
  `mind_mem.file_share` now waits, with a bound (5 s for a replace, 1 s for an
  open), at each write and read of the corpus files, the write-id map, the
  proposal status, the two chain seals, `intel-state.json` and the evidence
  store that a recovery replaces; a refusal that
  does not end is raised, and a chain seal that cannot be read fails its check
  instead of counting as absent. The encrypted store no longer takes a corpus file
  whose open stays refused for a plaintext one: the write of a new file is refused,
  where it could land in plaintext beside sealed files. Measured on Windows with
  three readers in a loop: 1693 of 1977 writes were refused before, none after;
  `test_each_write_lands_while_three_readers_loop` in
  `tests/test_file_share_reads.py` is a short form of that run. POSIX behaves as
  before (`tests/test_file_share.py`).
- The same wait now covers the state files outside the corpus that are replaced
  while a reader without a lock may hold them open: the config, its binding, the
  usage ledger, the model registry and the promotion ledger, the extraction
  feedback, the category pages, the vector metadata, the write-ahead entries, the
  sealed apply journal, the ingest checkpoint, the encryption salt, the harvest
  cursor, the noise profile, the update state, vault notes and client configs. On
  Windows a refused read of the usage ledger or of the model registry counted as
  an empty file, and the next write replaced the history. A feedback file whose
  open stays refused is no longer moved away as corrupt or overwritten: its
  history is joined at the next save. Every reader of `mind-mem.json` uses this
  wait, and a ranked recall whose config stays unreadable writes one log line per
  file, not one per call (`tests/test_config_read_door.py`, `tests/test_file_share_reads.py`,
  `tests/test_file_share_state_files.py`, which also lists each other replace
  with its reason).
- On Windows the lock of a process that exited is broken even while another
  process (a parent, a monitor, a security agent) still holds a handle to it.
  The stale check read "the pid opens" as "the owner runs", so after a crashed
  apply every later apply, rollback and `mm wal-replay` of the workspace ended
  in a lock timeout (`tests/test_filelock_exited_owner.py`).
- `rollback_proposal` takes the refusal key of the reason screen from a returned
  value (`apply_engine.rollback_outcome` returns the outcome and the key), never
  from the words the engine prints (`tests/test_rollback_refusal_returned.py`).
- `lineage_kinds` builds no SQL from a value: every statement is a fixed
  literal, and the neighbour query of each of the two tables comes from a
  fixed allow-list (`tests/test_lineage_kinds.py`). The retention prune of
  `co_retrieval` is a fixed literal too (`tests/test_untyped_edge_filter.py`).
- The new-id probe of an apply (`apply_create.taken_new_ids`) no longer skips
  an op in silence. It catches only `BlockTextError`, the one error type that
  `parse_blocks` now raises for a text that is no block text (it gave
  `AttributeError` or `RuntimeError`), logs
  `taken_new_ids_unparsed` with the op name, its index and the error type
  (never the block text), and leaves the op to the apply, which reports the
  failure. Any other error propagates (`tests/test_apply_create_unparsed_op.py`).
- Web console: the minimatch shim runs minimatch 11.0.19 and declares that
  base version (`11.0.19-v3shape.1`); it declared 11.0.3, inside the ranges of
  GHSA-cf2h-pxjq-68xw and GHSA-c859-jr93-m5j4. semver moves to 6.3.2 and 7.8.6
  (GHSA-rfgr-cjwv-66j6). `npm audit` reports 0; lint, typecheck and build pass.
- A failed start of the encrypted store now refuses and never opens the plain
  store. Before, `block_store_encrypted.get_block_store` caught every start
  error and returned a plain `MarkdownBlockStore`, and `apply_engine._store_for`
  turned every factory error into a plain store with no log. On a sealed
  workspace that store read ciphertext as text and wrote plaintext. Now each
  start failure (a passphrase under 8 characters, a damaged salt file, a key
  directory that cannot be written, the `encrypted` backend with no passphrase)
  raises `BlockStoreError` that names the cause (with its exception type) and
  the workspace; the passphrase is kept out of the message and the log.
  `MIND_MEM_ENCRYPTION_PASSPHRASE` set on its own now selects the encrypted
  store in `storage.get_block_store` too, as the `encrypted` backend does: on a
  workspace that was never sealed, that store reads and writes plaintext as
  before, and it creates the key folder. With no passphrase and no `encrypted`
  backend the plain store opens as before. The corpus reader starts the store
  before it reads any corpus file, also when no ciphertext is on disk yet; the
  `encrypted` backend with no passphrase gave `ValueError` there, or read the
  plaintext corpus, before. The apply engine, the `approve_apply` tool and the
  `get_block` tool and route start the store before any check reads a corpus
  file, so a refused start reads and writes no corpus file. Every reader takes
  the passphrase through one function, with the same strip of spaces at its ends.
- The corpus readers that built the plain `MarkdownBlockStore` themselves (signal
  compaction, relation-signal approval, `mm migrate-store`, `mm inspect`, the
  graph, knowledge-graph and entity legs of hybrid recall, always-injected
  namespaces, and the review excerpt and preview) now take their store from
  `storage.corpus_store`, the branch of `storage.get_block_store`. On a failed
  encrypted start each one refuses before it opens a corpus file; before, they
  read ciphertext as text, and compaction wrote `SIGNALS.md` back in plaintext.
  A namespace folder and the review sandbox use the keys of the workspace root
  and make no key folder of their own. The broad handlers on these paths pass
  the refusal on, and do not turn it into an empty result or a note. On the
  `postgres` backend these readers read the local files as before.
- The entries that read the corpus start the store first: the MCP workspace
  check (so every tool that calls it), `governance_health_bench`,
  `reject_proposal`, `compiled_truth_add_evidence`, `verify_chain`, the serving
  `recall`, the dream cycle, `mind-mem-scan`, `mind-mem-compact`,
  `mind-mem-validate`, `mind-mem-resolve`, the recall, category, contradiction
  and entity-ingest command lines. On a failed start each one gives the
  refusal with its cause and writes no report, derived file or state file.
- Every reader of a corpus file in the package now takes its reader from a
  started store: `storage.corpus_files.start_reader` for a walk whose blocks go
  to a derived file or a report, or the decrypting reader of the store. So a
  failed encrypted start refuses before any corpus file is opened on every
  entry: each MCP tool (also `propose_update`, `staged_change` and
  `propose_slot_update` with a rationale or a declared closed slot, which read
  `SIGNALS.md` and the staged proposals first before), each REST and HTTP route,
  every `mm` verb that serves a workspace (`mm anchor` read the corpus before),
  and `python -m mind_mem.sqlite_index` (`build` copied a plaintext corpus into
  the index before). An index or vector builder refuses before it makes or
  changes its file. The index build, the vector build and `reindex` still get no
  block from a sealed file. `mm index` and the undo records of an apply do write
  its text in the clear: see the known limits of the encrypted backend in
  `docs/configuration.md`.
  `category_distiller` lost its fallback reader, which reported an empty corpus.
  `apply_engine.rewind_snapshot` starts the store before it reads the
  snapshot's `MANIFEST.json` or a copy in the snapshot.
- A network door (any REST route too) answers a refusal with status 500 and exactly the body
  `{"error": "encrypted store cannot start", "code": "encrypted_store_refused",
  "cause": "<cause>", "workspace": "<base name>"}`, never the path, the error
  text or the passphrase. The cause is one of `passphrase_missing`,
  `passphrase_too_short`, `salt_damaged`, `key_dir_unwritable`, `start_failed`
  and `decrypt_failed`. A single-block delete that meets a sealed file that does not
  open adds the block id and `verified: false`. The MCP tools give the same body, and `GET /status` of
  the HTTP transport answers `ok: false` with it. A command line prints
  `ERROR:`, the full message, the cause and the workspace on stderr and exits 1.
- A command line starts the store of each folder it serves: each folder
  argument (`--workspace`, a workspace or vault path), or `MIND_MEM_WORKSPACE`
  or the current folder only when the command names no folder. So an `mm` verb
  that names a workspace writes no key folder into the current folder, and a
  damaged salt there does not refuse it. A folder inside a workspace
  (`mm vault scan <workspace>/decisions`) starts that workspace, also when the
  workspace has no `mind-mem.json` (a folder with a corpus folder is a
  workspace). A refusal prints nothing on stdout before it. Before, the door
  started only the variable or the current folder, so `mm vault scan <workspace>`
  run from another folder read and printed the corpus on a failed start. A
  refusal at any depth of a command is the one `ERROR:` line and exit status 1,
  never a traceback (`mind-mem-chat` gave a traceback before).
  `mind-mem-baseline`, `python -m mind_mem.compiled_truth` and
  `python -m mind_mem.apply_engine` now refuse a failed start too.
- `mm inbox-watch`, `mm daemon` and `mm ingest-serve` start the store first, in
  the one-shot form (`--once`, `--replay-only`) and as a running process. `mm install`
  and `mm install-all`, which can write a client file such as `AGENTS.md` into
  the workspace, do so too. A failed start is the one `ERROR:` line and exit
  status 1, and every pending drop stays in the inbox. Before,
  `mm inbox-watch --once` moved each drop into `_failed/`, and `mm daemon --once`
  printed the failure of its task on stdout. A store that refuses later, while
  the inbox is watched, leaves the drops in place, and the next pass tries them again.
- `apply_engine.rollback` called directly starts the store before it takes the
  apply lock, so a failed start raises its cause. Before, in a workspace folder
  that cannot be written, it answered that an apply holds the lock.
- An MCP tool starts the store of each folder argument (`repo`, `path`,
  `vault_root`), read by its name: no other argument of a call, such as a field
  of a REST body, reaches a path check. It starts the server's workspace only when the call names no
  folder or the tool also reads that workspace (`vault_sync`), so a damaged
  salt there does not refuse a call on a good folder. The MCP resources give
  the refusal body; before, a
  resource answered with the workspace path and the error text. A
  `block_store.backend` name that the factory does not know (`"Encrypted"`, a
  misspelling), and a `block_store` section that is not an object
  (`"block_store": "encrypted"`), now refuse with the cause `start_failed` in
  every corpus reader, at every network door and at every command line, with
  or without a passphrase; before, those readers read the corpus in plain.
  `postgres` keeps the plain store of the local files.
- `GET /status` of the HTTP transport answers 500 with `ok: false` for a
  `block_store` section that is not an object or that names an unknown backend.
  Before, it answered 200 with `ok: true` and `memory_count: -1`, so a monitor
  that reads the status code now sees such a workspace as down. In a refusal for
  such a section the body also holds `field`, the name of the setting. With a
  namespace ACL configured the route opens no store and still answers 200.
- `block_store_encrypted.get_block_store` now starts by the same path as
  `storage.corpus_store`: it reads the backend of the workspace config, so the
  `encrypted` backend with no passphrase refuses with the cause
  `passphrase_missing`; before, it returned the plain `MarkdownBlockStore`.
- Known limit of this release: with encryption selected, one call can derive the
  key (600,000 rounds of PBKDF2-HMAC-SHA256) more than one time. One search asks
  one time if the store can open (`tests/test_starts_once.py`), and a start that
  fails is never remembered; a step that decrypts starts for itself. On the test
  workspaces of the suite, on calls that did their work, we measured up to
  11 derivations for an MCP `recall` (8 for a question that it does not split
  into parts), 9 for a `propose_update`, 15 for one with `supersedes`, 21 for
  an applied `approve_apply`, 3 for `scan`, 3 for one index build
  (`python -m mind_mem.sqlite_index build`) and 2 for `mm anchor`
  (`tests/test_encrypted_start_work_counts.py`). These counts are of one
  process: the child processes of an apply add their own. Another workspace can
  count another number. A plain workspace (no passphrase and no `encrypted`
  backend) derives no key.
- Known limit of this release: no command seals the files of an existing
  workspace, and the encrypted backend leaves a plaintext file in plaintext when
  it writes it. So with the documented setup (the passphrase and the `encrypted`
  backend) the corpus files of a new workspace are plaintext, also after an
  apply. The backend seals a new file only when the corpus already holds a
  sealed one. Two ways seal a file: the library call
  `block_store_encrypted.encrypt_workspace` (each Markdown file under
  `decisions/`, `tasks/`, `entities/` and `intelligence/`) and the admin tool
  `encrypt_file` (one named file). After either one `get_block` still reads the
  blocks, but recall finds nothing in the sealed files (an index built before
  the seal still answers, from its own plaintext copy, until the next build),
  `scan` counts no decision, `approve_apply` does not find a staged proposal and
  `propose_update` refuses with an error.
- Known limit of this release: when a proposal file is sealed, each door that
  stages a proposal refuses with an error and writes nothing. Measured on
  `propose_slot_update`, `lint_autofix`, `propose_update` with `supersedes`, the
  release proposal of an import and the proposal step of the intelligence scan.
  `mind-mem-compact` does not refuse: it adds an old daily log in plaintext to
  `memory/archive-<year>.md`, and when that archive was sealed with
  `encrypt_file`, `decrypt_file` can no longer open it. Do not seal that file.
- A key folder (`.mind-mem-keys/`) that a test run wrote into the repo root
  left the tree, and `.gitignore` now covers it. The test session fails when a
  run leaves a key folder in the repo root.
- The block parser reads a `Key: value` line with patterns that try one split
  between the white space and the value, not every split. The parsed values are
  the same (`tests/test_block_parser_value_space.py`).
- A named pipe, a socket or a device at `mind-mem-acl.json`, or behind a link
  there, is an invalid ACL file at once. The loader waited for a writer on a
  pipe, so a server start did not end. A second multi-agent init of a
  workspace whose root is read-only passes when the ACL file exists, and
  writes nothing (`tests/test_acl_file_special_entries.py`).
