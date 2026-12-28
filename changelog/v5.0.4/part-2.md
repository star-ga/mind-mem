- A child interpreter that mind-mem starts to run a module (the auto-update
  refresh worker, both pip upgrade commands, the validator and the
  intelligence scan of a governed apply, each scheduled job) now runs as
  `python -P -m <module>`, with `PYTHONPATH` led by the folder that holds the
  imported `mind_mem` package and then only the absolute entries of the
  inherited `PYTHONPATH` (an empty entry is the working directory, and `.` or
  any other relative entry is read from it). Before, the working directory came first on
  `sys.path`, so a `mind_mem/` or `pip/` folder in the directory where `mm`
  ran, or where a server was started, ran as the user (for example a cloned
  repository whose `mind-mem.json` turns auto-update on). The working
  directory is not changed. One helper, `mind_mem.module_spawn`, builds each
  such command, and `tests/test_module_spawn_pin.py` fails on each of these
  forms outside it: an argv list led by a Python interpreter (also a module
  constant that names one, a path joined from parts that end in one such as
  `os.path.join(d, "python3")`, the `py` launcher with a version flag, and
  also after a launcher such as `env`, `nice -n 5` or `uv run`) or by
  `sys.executable` or `sys.orig_argv`; a `-m` or `-c` flag, also
  joined or combined (`-mmod`, `-Bc`, `-Em`, `-cimport x`), anywhere in an
  argv; a script on stdin (`-`) after the interpreter, past the values of
  `-X`, `-W` and `-Q`; an argv built with `+` or `*` from literal lists or a
  module constant; a command string for `shell=True` or `shlex.split` in
  which an interpreter, or a placeholder of an f-string, a `.format` or `%`
  template or a `+` concatenation, comes before such a flag; and a call of
  `os.exec*`, `os.spawn*`, `os.system`, `os.popen` or
  `asyncio.create_subprocess_*` (also through `getattr` with a literal name).
  It resolves import aliases, and it also fails on `multiprocessing`,
  `ProcessPoolExecutor` (also from `concurrent.futures.process`), `pty` and
  `runpy`, which `src` does not use, on a dynamic import of a literal name of
  a module that starts a process (`__import__("os")`,
  `importlib.import_module("subprocess")`), and on a star import of one
  (`from os import *`). It does not find an argv built step by step
  (`append`, `+=`), a flag or an interpreter name kept in a local variable or
  passed in as an argument (`[py, *flags]`), a module or function name that
  is not a literal (`importlib.import_module(name)`, `getattr(os, name)`,
  `os.__dict__`), code run by `exec` or `eval`, the `py` launcher with no
  version flag, an interpreter path with no interpreter name in it (a
  `sysconfig` variable alone), or a script file run by an interpreter.
- Each shell file that starts a Python child does the same: the `validate.sh`
  shim that each workspace holds, the session hooks, `bin/mm-run`, the
  installers, the Docker images, and the crontab lines that
  `cron_runner --install-cron` prints. Each call runs `python -P` (also a
  `-c` code and a script on stdin), and each bash file first keeps only the
  absolute `PYTHONPATH` entries, because an empty entry is the working
  directory too, and `.` or any other relative entry is read from it.
  The crontab lines name this interpreter, and their `PYTHONPATH` is only the
  folder of this package: no entry of the shell that printed them.
  The `validate.sh` shim puts the folder above itself on `PYTHONPATH` only when
  it sits in a `mind_mem` package folder. Before, the copy in a workspace put
  the workspace on `PYTHONPATH` when no interpreter could import mind-mem, so
  a planted `<workspace>/mind_mem/` ran and could fake a passing validation.
  `tests/test_shell_spawn_pin.py` (it also finds joined flags such as `-Bc`,
  a call split by a backslash line continuation, any `$var` interpreter where
  a command starts, a stdin script after `-X`, `-W` or `-Q` and their values,
  and a `-c` whose code is a variable or calls `__import__`) and
  `tests/test_shell_spawn.py` pin them, and `tests/test_shell_pythonpath_rule.py`
  runs `smoke_test.sh`, `validate.sh.pre-forwarder`, `install.sh`,
  `uninstall.sh` and `install-bootstrap.sh` with `.`, `rel` or `./rel` first
  on `PYTHONPATH` and checks that each child gets only absolute entries and
  imports no planted `pip`. The pin does not find a script file run
  by an interpreter, or a command that comes whole from a variable
  (`exec "$@"`).
- A field value can no longer add a field, a block or an end of block to the
  Markdown store. Each line break form that a read path splits on (`\r\n`,
  `\r`, `\v`, `\f`, `\x1c` to `\x1e`, `\x85`, `\u2028`, `\u2029`) becomes
  `\n`, and each later line of a value that the block parser reads as a field,
  a list item, a block header or a separator is escaped: one leading space, or
  a backslash for an item line inside a list item. The test of a line is the
  parser itself. Before, a webhook text with `\r[ID]`, or an inbox file name or
  `propose_update` tags with a `Status: active` line, could land an active
  block under a chosen id or change a field of its own block. A value whose
  first line is empty is tested as the empty list that its field line opens.
  A later line that starts with `[` now keeps its bracket and gets one leading
  space (the bracket was dropped). A list item whose first line is empty
  keeps its place in its list (it was dropped, and its later lines stayed as
  text). The escape keeps the payload: nothing is
  refused, and the read-after-write check asks the parser how it reads the
  escaped value. Every reader that finds a block header (the delete and
  update path, the undo journal, compaction, the proposal status writer, and
  the `insert_after_block`, `replace_range` and `supersede_decision` ops) uses
  the parser's header rule on the raw line, so an indented `  [<id>]` line or
  a `[<id>] text` line is text to all of them, as it is to the parser: a
  delete of `<id>` no longer cuts another block, and an id that is a prefix
  of another id (`D-20260101-100`, `D-20260101-1000`) names only its own
  block. The
  session summary escapes each value that comes from the transcript. A value
  with no such line, other than an empty list item, renders byte for byte as
  before (`tests/test_field_value_escape.py`,
  `tests/test_block_boundary_rule.py`, `tests/test_block_id_prefix.py`).
- A list, set, dict or other non-text `Status` no longer stops the index build, and
  the index never serves or counts a block that admission withholds. A `- item` line
  below `Status:`, a bare `Status:` line (parsed as `[]`) or a store row with a dict
  status made `build_index` raise `ProgrammingError`, leave its write transaction open
  (a second writer got `database is locked`) and skip every later corpus file.
  Admission still reads the raw value. The `status` column now holds the raw text of a
  text status, and for any other value its admission class: `""` when the raw value is
  admissible, `!unreadable` when it is not. So the graph boost, the admitted and
  withheld counts, the chain-head fetch, the fact-parent injection and the Merkle leaf
  set give the same verdict as admission: a `Status:` plus `- active` block stays
  withheld on each of them, and a store row with an empty set stays served. This is the
  same mapping the live-status map uses for a stale index. A list `DiaID` is stored one
  item per line. `build_index` rolls back the open transaction, under the write lock,
  before any error (an interrupt too) leaves it. The scan leg no longer raises
  `TypeError` when a served block has a list status, and `todo` and `doing` keep their
  status boost.
- `mm doctor --rebuild-cache` on a Postgres workspace now rebuilds the SQLite recall cache
  with the index builder, the build that reindex runs, and no longer has its own copy of
  the store rows. The copy skipped admission, so a quarantined block whose store `active`
  column still read true was written to the cache and served by recall. A store row with
  a list status raised `ProgrammingError` inside the copy: no row was committed, earlier
  rows were lost, the write transaction stayed open (a second writer got `database is
  locked`) and the command still exited 0. Now the rebuild is a full rebuild (a cache row
  with no admitted store row goes), and a failed rebuild exits non-zero, reports the error
  class and text with any connection string removed, and keeps the cache it had.
  **`mm doctor --rebuild-cache` now exits 0 only when the rebuild completed and every check
  after it passes, else 1.** Before, it exited 0 whatever the checks found, on a Markdown
  workspace too. The new report field `failed_checks` names what failed (`rebuild_cache`,
  `in_sync`, `fts_index_empty`, `cache_rows_without_index_meta`, `vocabularies`), with and
  without the flag. The
  rebuild also works when `recall.db` holds only the tables of another writer
  (calibration, the retrieval log, the graph tables). The checks run after the rebuild, so
  the report of `--rebuild-cache` describes the rebuilt cache. The read-only `mm doctor`
  compares the cache with the blocks admission admits (not the `active` column), reports the
  count of withheld store rows, and counts cache rows that have no `index_meta` row: those
  come from the old copy and can hold a withheld block. With and without the flag,
  `mm doctor` sends no DDL and no write to Postgres: its reads do not run the schema step of
  the store. When the store ping is not ok, for example because the DSN names a
  database with no `blocks` table, nothing else is sent: the parity is reported as skipped,
  and `--rebuild-cache` does not start, exits non-zero and keeps the cache it had.
  **Operators of a Postgres workspace: run `mm doctor --rebuild-cache` once after the
  upgrade.** No other module writes the recall index tables
  (`tests/test_index_table_writers.py`). On a Markdown workspace, where the flag takes no
  action, the hints for an empty index (`mm doctor`, the hybrid BM25 warning, the recall
  warning for an empty workspace) now name
  `<python> -P -m mind_mem.sqlite_index build --full --workspace <workspace>`, with the path
  quoted for the shell: the interpreter in use, and `-P`, so a `mind_mem/` in the folder
  where the command is pasted is not imported. The rebuild also works when a crashed writer left a hot rollback journal on
  `recall.db` (the cache is opened for writing, so SQLite rolls the journal back), and a
  `#` or `%` in the workspace path no longer makes the doctor read another file. A store
  whose every row is withheld is healthy after a good rebuild: the empty full-text check
  counts the admitted rows (new report field `store_admitted_count`), not the `active`
  column. A replicated store gets the health check, the parity and the old-row count too. The
  read-only doctor reads the store once: `postgres_active_blocks` now comes from the parity
  read (no second `psycopg` connection, and no `postgres_count_error` field; a read error is
  in `parity_error`). The store errors in the report (`block_store_error`,
  `block_store_health.error`, `parity_error`, the rebuild error), the `mm migrate-store`
  receipt, the `mind-mem-connect` summary and the `psycopg.pool` log now go through one
  redactor (`mind_mem.operator_text`). It masks each secret the way libpq reads
  it: a `password`, `sslpassword`, `oauth_client_secret`, `scram_client_key` or
  `scram_server_key` value in any case, with spaces around `=`, quoted with backslash
  escapes (`'a\'b c'`) or unquoted with backslash escapes (`a\ b`), and in a URL of any scheme
  the user-info password and each query value whose key decodes to one of these
  names. The receipt and the `mind-mem-connect` summary hold one DSN, so there a URL password
  with a raw space and a raw slash is masked too, and a query value ends at the next
  parameter. A configured DSN is still replaced whole by `<dsn>`. A driver error can also quote a
  piece of that DSN alone. When libpq refuses the DSN, each such piece is masked, because it
  can hold a part of the password. When libpq accepts the DSN, only the password is masked,
  also where a raw `@` or `/` makes the driver read a part of it as a host, port or database
  name; the other names stay readable. The time of the redactor grows with the length of the
  text, not with its square: when a text and a DSN hold more than 32 quote marks each, all
  between the first and the last mark of the text is masked with no search. Before, the receipt kept a quoted or escaped value after its
  first space, the doctor kept the part of a value after a backslash-escaped space,
  `mind-mem-connect` kept a password in a URL query string (`ssl_password` of a Redis URL
  included) or a keyword DSN, and one after a user name that holds an `@`, the recall cache
  logged its Redis URL as it was when Redis could not start, the error of `mind-mem-connect` for a
  URL that does not parse could quote the password, and the pool log printed the driver error
  as it was. The repair hints quote the path for the running platform: POSIX quoting, or
  double quotes for `cmd.exe` when the path holds a space or a character that `cmd.exe` acts
  on (`& | < > ^ ( )`). `cmd.exe` expands `%name%` in double quotes too, so for a path with a
  `%` the hint on Windows says to type the path by hand.
- A list `DiaID` (a `DiaID:` line followed by `- item` lines) no longer makes the scan leg of
  recall raise `TypeError`. The DiaID dedup put the key into a set, and a list does not
  hash, so the whole recall failed, not only that block; the context packer had the same
  defect. A text DiaID keeps its key, two hits with equal DiaID values (text or not) and
  the same id prefix dedup alike, and no field of a hit changes
  (`tests/test_recall_dia_dedup.py`).

### Changed

- The author identity guard accepts one more name and e-mail pair,
  `Nikolai Nedovodin <info@star.ga>`, beside `STARGA Inc <noreply@star.ga>`.
  A commit passes only when its author pair and its committer pair are each an
  allowed pair; a name with the e-mail of the other pair is refused
  (`tests/test_author_identity_pairs.py`). History is not rewritten.
- The pre-push identity hook checks only the commits that origin does not have
  yet. A branch that merges main is no longer refused for commits main already
  published; a new commit with a foreign identity is still refused
  (`tests/test_pre_push_hook_published_commits.py`).
- Python 3.10 (end of life) is no longer supported; the minimum is 3.11.
- Anonymous loopback MCP HTTP (`--allow-unauthenticated-localhost`, no token)
  now refuses every tool call and resource read while a namespace ACL is
  configured or the ACL file is invalid. It used to serve the unbound stdio
  reach with the scope of `MIND_MEM_SCOPE`. The server still starts and logs
  `anonymous_local_reads_refused_under_namespace_acl` once. Remedy: set
  `MIND_MEM_TOKEN`, send it as a bearer token and grant `mind-mem-user` in
  `mind-mem-acl.json` (and `mind-mem-admin` for the admin token), or use stdio.
  With no ACL file nothing changes. See `docs/acl-behaviour-changes.md`.

### Added

- Reproducible benchmark kit `benchmarks/public_release/` +
  `benchmarks/repro_release.py` (prompt-hash reconstruction, official and
  corrected keys, frozen held-out split). Official-key headline: LoCoMo
  categories 1–4 1002/1540 (65.1 %), dev 531/802, held-out 471/738;
  LongMemEval 216/500 (43.2 %), dev 105/257, held-out 111/243. Historical
  category-conditioned results are disclosed alongside and are not release
  claims. Corrected-key scores are verification-pending.
- Computed abstention (`mind_mem.recall_abstention`, `docs/computed-abstention.md`).
  `recall` returned ranked candidates and left "is any of this a clear match?" to the
  caller, so "five blocks, none a clear match" and "five blocks, the first clearly right"
  were both a list of five. The served set now yields a first-class `abstention` field:
  one scale-free statistic for the SET (`separation = (top - runner_up) / top`, a lone hit
  is a neutral 0.5, an exact tie is 0.0), and one of three bands -- `act` /
  `proceed_with_caution` / `do_not_act` -- whose thresholds scale with `intended_use`
  (`summary` < `answer` < `governed_write`; a policy that makes a stricter use looser is
  rejected). Ask for it with `intended_use` on the MCP `recall` / `hybrid_search` tools,
  REST `POST /v1/recall`, `mm recall --intended-use USE` or the stdlib `POST /query` body,
  or opt a whole workspace in with `recall.abstention.enabled`. Off by default and
  invisible when off: the response is byte-identical and nothing is read, written or
  logged. Derived post-cache, so the recall cache never stores a verdict for the wrong
  use; it never changes the results, their order or their scores. No model, network call,
  clock or randomness. The shipped thresholds are provisional.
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
- `mm abstention-eval --labelled FILE`: the falsification condition as a command. Serves
  labelled present/absent queries through `mm recall`'s door and reports the AUC of the
  statistic, per-class distributions, how often the bands would act on an absent answer,
  and a verdict (`separates` / `weak` / `no_signal` -> exit 3 / `insufficient`). On the
  shipped fixture the statistic separates on the FTS-indexed path (AUC 0.92) and does not on
  the unindexed full-scan fallback (AUC 0.48); the fixture is not evidence about any real
  workspace.

- OpenCode support (1.x and 2.x): `mm detect` recognizes OpenCode and
  `mm install-all --agent opencode` registers the mind-mem MCP server in
  `~/.config/opencode/opencode.json` and adds the Memory Protocol to the
  global `~/.config/opencode/AGENTS.md`. The entry uses the shape both
  major versions read, or the 2.x-native `mcp.servers` map when the file
  already uses it. Existing files are merged and backed up first; JSONC
  files with comments are never rewritten (#609).
- A `mind-mem` agent skill that works as a user manual for the `mm` CLI:
  a table-of-contents `skills/mind-mem/SKILL.md` with reference files for
  install, every CLI command, configuration, troubleshooting, MCP vs CLI and
  an FAQ. The CLI reference is generated from the parser, and
  `tests/test_skill_manual.py` fails when any documented command, flag,
  environment variable or config key stops existing.
- `mm skill install [--target DIR] [--force] [--dry-run]` copies the bundled
  skill into an agent skills directory (default `~/.claude/skills`). The skill
  ships in the wheel under `share/mind-mem/skills/mind-mem`.

- Unbound stdio reach is pinned and documented. A stdio session has no token
  and no bound principal, so the namespace ACL does not restrict it; that
  default stays, and no text claims session isolation on stdio.
  `tests/test_stdio_unbound_reach.py` pins the exact (tool or resource,
  namespace class) reach of an unbound session on a workspace with canaries
  in the root corpus, `shared`, `agents/*` and a declared custom namespace
  (ranked recall serves the root corpus and declared custom namespaces only).
  Its id rows sweep every id-like parameter of every user-scope tool
  (`entity`, a name ending in `_id` or `_ids`) and the `get_block` namespace
  selector with one probe per class; unbound `get_block` with the namespace
  `agents/bob` returns nothing, also over a real stdio process.
  `tests/test_namespace_read_guards.py` pins each namespace guard of the read
  path on its own (the `get_block` selector and symlink checks, the namespace
  resolver, `read_authz`, the indexed-hit filter, the recall resource
  post-filter and the read-scope refusal), so a layer cannot be removed while
  a later layer hides it. The tests show a bound caller gets no canary
  of another namespace, by sweep or by id probe, and show an
  unresolved identity is refused. One arm runs a real stdio server process
  through an MCP call. The table is in `docs/governance.md` (L3) and a
  threat-model row is in `SECURITY.md`. When a namespace ACL is configured,
  the stdio server now logs `stdio_session_unbound_under_namespace_acl` once
  at start (no per-call cost). Every other transport logs no such event. The
  event text states that the ACL does not restrict this session and points to
  the reach table in `docs/governance.md` (L3); it names no scope
  (`tests/test_stdio_unbound_notice.py`).
  Two documents said otherwise and are corrected: `docs/security-model.md`
  no longer claims a caller-supplied `agent_id` on recall or per-agent
  isolation, and `docs/client-integrations.md` no longer says that stdio
  clients are partitioned by agent id (a separate workspace is the only
  isolation between stdio clients). The README ACL lines, the `namespaces`
  docstring and `docs/local-viewer.md` carry the same carve-out.
  `tests/test_stdio_isolation_claims.py` fails when such a claim shape comes
  back in any document, README or docstring, and when an MCP tool publishes a
  new identity-like parameter.
- Computed evidence facts (`mind_mem.answer_facts`, opt-in `chat_with_memory(computed_facts=True)`):
  event dates resolved in code (explicit dates; today / yesterday / N days ago / last <weekday>
  against the block date), a sorted timeline, elapsed days / weeks (days // 7) / calendar months
  for "ago" questions, a table of pairwise day gaps for "between" questions, name links between
  blocks for two-step questions, and the offered options of a choice question verbatim. A choice
  answer that names none of the options is regenerated once with that constraint. Off by default;
  off is byte-identical.
- Chat over the knowledge graph: `chat_with_memory` takes a `graph_seed` (Python, the MCP tool, and
  `mind-mem-chat --graph-seed NAME`). The answer then rests on the edges around that entity and may
  cite only the source documents of those edges. When there is no graph, no edge, or one source
  document that the caller may not read, the answer is withheld and the result says `unproven`.
  Off by default.
- Session expansion (`mind_mem.session_expansion`, opt-in `chat_with_memory(session_expansion_chars=N)`):
  answer from the whole sessions the hits belong to, plus other sessions ranked by whole-session
  BM25, within a character budget, from the admitted corpus only. Off by default.
- An explicit, bounded Qdrant collection importer that stages records in
  governed quarantine and retains source provenance and idempotent imports.
- Opt-in graph context for chat, restricted to admitted evidence and checked
  against current sources before the response is returned. Structural citations
  do not establish semantic entailment.
- A deterministic source-only MCP contract inventory for training preparation.
  It binds registration, source and generator hashes, refuses unsupported
  registration forms, and does not import historical corpus or evaluation code.
  Its output is preparation evidence, not an independent evaluation or training
  approval.
- `GET /memories` rows carry `etag`, the digest of the stored record.
  `DELETE /memories/{id}` takes it as `If-Match`: when the record changed after
  that read, the delete answers 409 with the id and removes nothing. With no
  `If-Match` the delete compares with its own read. The MCP
  `delete_memory_item` reply keeps its keys, `lines_removed` included.

### Fixed

- Search with a qdrant vector store now embeds your question with the same
  embedding provider that indexed your blocks. Before, the question was
  embedded with the local default model even when the index was built with
  another provider, so the vector scores compared two different models and the
  ranking they gave had no meaning; the first search could also download the
  local model (`tests/test_remote_vector_admission.py`).
- No test of the default run reaches the network. A guard loaded by the root
  `conftest.py` (`tests/_network_guard.py`) fails each test that connects,
  sends or looks up a name outside the machine in setup, in the test or in
  teardown, and names the test and the address, also when the test catches the
  error; a file that does so while it is imported fails its collection, named
  by its path. The proxy variables are taken out for the run and the model hub
  is set offline, so a model is read from the local cache. The CI and release
  test jobs restore one pinned revision of the embedding model from the action
  cache, or fetch it once (`scripts/fetch_test_model.py`); a failed fetch fails
  the job, and in those jobs a test whose model is missing fails in place of
  skipping (`tests/test_network_guard.py`). The tests that the guard named are
  repaired: the alert URL tests resolve names to a fixed public address, the
  query expansion test of an unknown provider points at a closed local port,
  the hybrid dispatch expansion test turns the automatic cross-encoder off,
  and the cross-encoder test of an empty candidate list uses a stand-in model.
- The two-process session summary test no longer fails at random. Its worker
  rewrote the shared transcript with a truncating open, so the other process could
  hash zero bytes, miss the dedup and write a second summary block. The worker now
  creates a transcript whole: it writes the bytes to a temp file in the same folder
  and links that file to the transcript path, so a reader sees all the bytes or no
  file. It never opens a transcript for writing or replaces one, and it ignores
  only an existing path. The test runs with the shared transcript created before
  the workers start, and with the workers racing to create it. A structural test holds the worker to the link, and behaviour
  tests check that existing transcripts keep their bytes, inode and mtime (also in
  a warm process), that the summary records the digest of the created bytes, and
  that any other creation error is raised.
- A session summary's `TranscriptHash` now describes the bytes it summarised. The
  summariser parsed the transcript in one read and hashed it in a second read, so a
  file that changed in between got the digest of content it never summarised, and
  the next summary of that content missed the dedup. `read_transcript` opens the
  file once and reads it in one forward pass, in chunks, so it never holds the
  whole file in memory. It parses every message from those bytes with the decoding
  `parse_transcript` uses, and hashes the first 64 KB of the same bytes. The digest
  still covers only that 64 KB prefix, as before: two transcripts that differ only
  after it get one digest, and the second is a dedup skip. The CLI and the corpus
  bootstrap use `read_transcript`, and the bootstrap takes its signals, its entity
  text and its summary from that one read. Both dedup checks, the block, the
  admission metadata, the bootstrap block id and the dry-run output carry that
  digest. A differential test compares `read_transcript` and `parse_transcript`
  with a text-mode read on long lines, CRLF, lone CR, U+2028 and invalid UTF-8, and
  with a whole-file read across byte 65,536. New tests cover the kept 64 KB limit,
  the memory bound, each record, one open per transcript and a dry-run dedup skip.
  Fault tests cover a file that starts with a UTF-8 byte order mark (decoded as a
  text-mode read does), a read error in the middle of the stream (raised, never a
  partial message list), short reads that cross byte 65,536 at odd offsets and a
  pipe (the digest covers exactly the first 64 KB), and an unreadable or invalid
  transcript in the bootstrap and the CLI scans (raised, never a silent skip).
  `write_summary` now raises `ValueError` for a `transcript_hash` that is not a
  16-character hex digest, where an empty value used to read the file again.
