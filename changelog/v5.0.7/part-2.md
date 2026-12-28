### Fixed

- A block that was written into a corpus file while that file was being indexed was marked as indexed, and recall
  missed it until the file changed again. The next build now reads the file again. The same holds for a file that
  could not be read once. **Action:** run `python3 -m mind_mem.sqlite_index build -w <workspace> --full`
  once after the update: it finds blocks that the index of an earlier version missed.
- An apply that ended after its writes and before its receipt (a kill, a full disk) could never be rolled back: the
  receipt stayed `in_progress`. The next apply or `mm wal-replay` now completes the receipt. The same holds for the
  receipt of a failed apply that was undone.
- A rollback that ended early and was completed by a replay now keeps the reason that the operator gave.
- A line that a full disk cut in a log no longer takes the next line with it: the ingest log, the deletion journal,
  the undo journal, the signal store, the anchor history, the training queue and the decrypt trail.
- Steps that were marked as done before all of their writes were through now set the mark last: the config drift row,
  `mm wal-resolve --restore`, the maintenance layout move, the summary block and the folder swap of a restore.
- `mind-mem-migrate` never writes over a `mind-mem.json` that does not parse, and it replaces the file in one step.
  It took such a file for an empty one and removed all settings.
- A rewind of a snapshot never writes the old `mind-mem.json`, not even for a moment: a kill in it lost the settings
  that were changed since the snapshot.
- In the home folder, `mm tool-run` with no workspace no longer makes the next command refuse that folder.
- `mm resume-on-start` ends with 0 also when the current folder is refused, and it reads no task frame of a folder
  that nobody took. A store that cannot start still ends it with 1. `uninstall.sh` takes `--workspace`, as `install.sh` does.
- `--scan-recent` says at its start that it reads the transcripts of every project of the user, and so do the
  scheduled jobs.
- **Action if `recall.model` or a reranker names a local folder:** save the model as safetensors with no code files, or
  set `MIND_MEM_TRUST_WITHOUT_AUDIT=1` after you checked the folder. Such a folder now passes the audit of a local
  extraction model before it is loaded, and one with, for example, Python code or pickled weights is refused.
- The gRPC server refuses a current folder that nobody took, as the other servers do. A `.mmcore` bundle is for its
  owner only. More spellings of the end of the data frame are removed.
- The code scanner of CI installs from `requirements-sast.txt` with hashes. The training kick-off script takes no
  Hugging Face token, and the documents install the model with `mm install-model`.
- A corpus file that was removed and came back with the same text is found again. The index took its blocks for
  unchanged and did not add them.
- `stale_blocks(clear_block_id=...)` and `memory_evolution(action="update")` change nothing for a caller who may not
  read the block.
- An apply and a scan that run at the same time no longer write over the time of the apply or the counters of the scan.
- A restore that a kill stopped between its two renames of a folder is taken back before the next one begins. When a new
  folder was made since, the restore refuses and names both.
- The deletion journal and the yearly log archive are on the disk before the source is removed.
- `update_field` in an apply says so when the audit row of the change could not be written.
- A session summary that was written while another program held the signal list for too long lost its signal: the
  next run skipped the transcript as done. The next run on the same day now writes the missing signal.
  No command lists summaries of earlier versions that have no signal. To find them, compare the `[SESS-...]` ids in
  `summaries/daily/` with the lines `Excerpt: Session summary` in `intelligence/SIGNALS.md`.
- A command that waits too long for a lock (10 seconds for most files) ends with one `ERROR:` line that names the
  lock and its holder, and exit status 1. It ended with a Python traceback. Run the
  command again to finish its work.
- `mm chain recover --confirm` seals a ledger whose first line was cut by a power loss. It refused, and no
  write was possible until the file was moved away by hand (`tests/test_evidence_chain_recovery.py`).
- A vault write never changes a file of the store of a workspace above the
  target or of the workspace that the door serves. `mm vault write` and the MCP
  tool `vault_sync` refuse a target in a directory that such a store owns (the
  corpus, memory, namespace, snapshot and maintenance folders, the category
  summaries, frames, guardrails and `mind/` folders that the product reads back
  into an agent, and any path that resolves to a ledger of record), in a hidden
  folder under the workspace root (every `.mind-mem*` state folder and the
  client folders such as `.gemini/` and `.github/`), in a file that the
  workspace's configuration names, or directly in the root folder of a
  workspace, whatever the file's name, and write nothing: no file, no folder,
  no temporary file. A note goes in a folder of the vault: a root file that the
  code writes under a new name is refused with no change of the check. A link
  at the root of a workspace that the door knows, or at any depth in that
  workspace's own store folders, is followed, and each folder that a store link
  leads to is searched the same way, at each hop and wherever it lies (a set of
  real paths ends the walk), so a store
  folder, a store file, a hidden folder or a root file that a link takes
  elsewhere is still refused, "(reached through a link)". A link whose goal is
  the file system root makes every target refused; a link to a file is judged
  and not entered; a store folder or goal that cannot be listed, for any reason
  but that it is gone, refuses. The note is written through a temporary file
  with a short random hidden name in the target folder, made exclusively, so a
  link planted next to the target, or at that name, is never opened and every
  note name that the file system takes is written; a new note gets the mode of the umask and an overwrite keeps
  the old mode, also where the system has no `os.fchmod` (Windows below Python
  3.13), where every vault write failed before. A workspace above the target is each folder that holds
  `mind-mem.json`. The CLI serves a workspace only when `MIND_MEM_WORKSPACE`
  names one or the current folder holds `mind-mem.json`; the MCP server serves
  the workspace it runs for. The door sees those workspaces and no other: a
  store folder of another workspace that a link takes into the vault is a vault
  folder to the door, and so is a workspace with no configuration file that the
  door does not serve. A link below a hidden folder that is not the store's,
  such as `.github/workflows`, is not followed; a change made between the check and the
  write is not seen. The store set comes from the corpus registry. The refusal names the
  caller's relative path and the cause, never the host path; the CLI prints one
  `ERROR:` line and exits 1. A vault outside every workspace, also one with
  folders named like the store's, and a `vault/` or `notes/` folder under the
  workspace root are written as before, byte for byte
  (`tests/test_vault_write_store_target.py`,
  `tests/test_vault_write_store_completeness.py`,
  `tests/test_vault_write_served_dirs_and_links.py`,
  `tests/test_vault_write_cli_workspace_and_note_file.py`,
  `tests/test_vault_write_unserved_workspace_limit.py`,
  `tests/test_vault_write_store_link_hops.py`,
  `tests/test_vault_write_store_link_edges.py`,
  `tests/test_vault_write_without_fchmod.py`,
  `tests/test_vault_write_note_name_length.py`).
- Who may not approve a proposal may not roll it back. `rollback_proposal`, `staged_change`, REST, gRPC and the library
  ask the question of the approval, and answer `rollback_refused` with its words in `message`. The audit record names the
  caller (`rolled_back_by`). **Action:** a caller with no name, such as a stdio client with `MIND_MEM_SCOPE=admin`, and the
  one that proposed the change can no longer roll it back. Roll back as another named caller, or as the operator in the
  workspace folder with `python3 -m mind_mem.apply_engine --rollback <receipt>`. The undo of an apply that failed or
  was killed runs as before (`tests/test_rollback_needs_an_approver.py`, `docs/governance.md`).
- One observation of a compiled truth page is one evidence entry. A line in it that looks like a heading of the page
  is stored with a backslash and read back as it was. Before, it became a second entry with the source and the
  confidence that the text gave. A `source` or `entity_type` with a line break is refused, and a page that would not
  read back with the same entries is not written (`tests/test_truth_page_entries_are_not_forged.py`).
- A proposal cannot carry text that a reviewer does not see. `propose_update` removes Unicode tag characters,
  zero-width characters and bidi controls from the statement, the rationale, the tags and the purpose, and
  `hidden_characters_removed` counts them. A captured signal is cleaned too. `mm review --show` marks each one, says
  how many there are and where, and shows every field of each op. Before, the review left them out without a word and the
  approval stored them. **Action:** an approval of a staged proposal that holds such a character is refused. That is also so
  for a joined emoji or a zero-width joiner in a word. Propose the text again, or set
  `ingest.sanitize_codepoints` to `false` (`tests/test_hidden_text_is_shown_and_refused.py`).
  The list is every character that Unicode names as ignorable, variation selectors too, which can spell a whole
  text behind one letter. An emoji keeps the one selector that belongs to it. A Han, Mongolian or mathematical
  character shows its usual form (`tests/test_codepoint_sanitize.py`).
- The fingerprint of a proposal covers every field of each op. Before, a changed `field`, `item`, `list`, `range` or
  `history` kept it valid. New ones start with `v2-`. A proposal that 5.0.6 or an older release staged keeps its
  fingerprint and can still be approved: `mm review --show` says that its fingerprint does not cover those fields.
- `mm review -i` approves the text that it showed: when the proposal changed since, the approval is refused.
  `mm review --show` prints a `Digest`, and `mm review --approve ID@DIGEST` does the same on the command line
  (`tests/test_proposal_fingerprint_and_shown_digest.py`).
- Each door that approves a staged proposal takes that digest: `proposal_digest` of `approve_apply`, `staged_change`,
  `POST /v1/approve_apply` and gRPC `approve`, and `--digest` of `python3 -m mind_mem.apply_engine`. An approval, or a dry
  run, of a proposal with another digest is refused and nothing changes. An empty or malformed digest is refused too.
  **Action:** an approval by id with no digest trusts the proposal file, as before (`SECURITY.md`). Pass the digest
  from a program that approves (`tests/test_an_approval_can_name_its_text.py`).
- Every check that can refuse an apply (duplicate, backlog, cooldown, the 10 minute pause,
  contradiction, ACL, the fingerprint) runs after the apply lock is held, on the proposal that is read
  then. Before, two approvals that started together both passed the pause and the contradiction check, and
  two decisions that contradict each other became active
  (`tests/test_gate_checks_run_under_the_lock.py`).
  The contradiction check, the long one, runs before the lock on a Markdown workspace. Under the lock its verdict
  counts only when the proposal, the settings and every corpus file are byte for byte the same; else it runs again
  (`tests/test_the_long_check_runs_before_the_lock.py`).
- A contradiction check that cannot run refuses the apply and names the cause. **Action:** `contradiction` in
  `mind-mem.json` must be an object, and only `"block_on_detect": false` switches the block off;
  `null`, `0` or another type does not.
- A restore refuses an archive in which a link stands for a corpus file, and a file that the restore leaves out no
  longer stops the rest (`tests/test_checks_read_what_an_op_writes.py`).
- The checks of a proposal read the text that each op writes. A harmless `new_block` beside the `patch` of an
  `append_block` or `insert_after_block` op hid the text from the contradiction check. Each new record and each new
  value of a changed field is compared on its own, so a long record beside it or a `Statement` line of the proposal
  hides nothing. `mm review --show` prints every other field of the proposal
  (`tests/test_checks_read_what_an_op_writes.py`).
- An apply that was killed is undone before the next step reads its proposal: at the next approval, before a
  rejection, and when a server starts (`mind-mem-mcp`, `mm serve`, `mm http-serve`). Before, a second approval
  was refused because the new id was taken, and a rejection answered `rejected` while the text stayed active.
  `reject_proposal` now takes the apply locks: while an apply runs, or when the undo cannot finish, it answers
  `"status": "unchanged"` with the reason, and `settled` names what it undid or kept
  (`tests/test_reject_after_a_killed_apply.py`).
  When the text of the proposal is still active, for example because the journal is gone or damaged, the
  rejection is refused and names the record. That is also so for a field, a status, a list item or a range that the
  apply changed. `mm review` prints what the undo kept. The receipt of a killed apply that was undone ends with
  `rolled_back`.
- An apply that was killed after its commit can be rolled back. The settling step now ends its receipt with `applied`;
  before, the receipt stayed open and each rollback was refused (`tests/test_reject_after_a_killed_apply.py`).
- With many active decisions (20,000 measured) no proposal could be approved: the scan before an apply compared every
  pair of decisions and passed its limit of 60 seconds. That comparison only stores signals for later queries and has
  no part in the check, so the check leaves it out. `python3 -m mind_mem.intel_scan` still does it, and has
  `--no-semantic-drift` (`tests/test_apply_engine_audit_gates.py`).
- An undo journal is checked before anything settles it: it must name this workspace and one of its proposal files, each of its
  files must lie inside of it, and its snapshot id must be the plain name of a folder. Before, a server start followed a
  journal that named another workspace and wrote there. A journal that fails changes nothing and stays: `mm wal-status`
  gives the reason under `refused`. The same is so for a per-op entry of 5.0.3 that names a copy or an entry elsewhere.
  **Action:** a workspace folder that was moved or copied while an apply was unfinished keeps such a journal. Look at its
  records and close it with `mm wal-resolve <workspace> <journal> --keep-live`
  (`tests/test_a_journal_from_disk_is_checked.py`).
- `mind-mem-verify` compares the text of each Markdown record with the digest that its last admitted write
  recorded (`landed_text`, exit code 12), and each `APPLIED_STATE.json` with the one that its apply sealed. Before,
  a decision that was changed in the file after its approval still gave OK. **Action:** an edit by hand in a corpus
  file fails the check now. `mm anchor` lists the records, and `mm anchor --accept-changed` admits the text that is
  there. Records from before this release are counted as `not_compared` and pass. A write that changes more than
  4096 records at once names each one, in more than one evidence row (`tests/test_a_big_scope_keeps_every_digest.py`).
  An apply or a rollback that is killed after its writes and before its last evidence row gets that row from the next
  settling step: its undo journal stays in the WAL folder until the row is written
  (`tests/test_a_kill_at_the_close_loses_no_digest.py`).
- A rollback is refused when the sealed state of its apply was changed after the apply. A rollback of an apply of
  an older release runs as before.
- A backup lists the sha256 of each file, and a restore refuses an archive with a corpus file that differs. An
  archive of an older release restores as before (`mind_mem.backup_digests`).
- `SECURITY.md` says what the integrity check proves and what it does not
  (`tests/test_landed_text_is_verified.py`).
- `insert_after_block` and `replace_range` follow the rules of a block write: a record is created only
  under a free id, once, in the file where the store looks for it, with the closed-slot check, and the close
  record of the apply names each record that the op changed. Before, a patch with an id that was taken gave a
  second record under it, and the rollback reported success with both still there. A rollback now refuses a file
  that holds an id two times and names the id. On PostgreSQL `insert_after_block` creates the row, and
  `replace_range` is refused (`tests/test_text_ops_keep_ids_unique.py`).
- PostgreSQL: a rewind (`store.restore`, `rewind_snapshot`) removes only what the snapshot proves
  it covers. The stored manifest now has a scope, `"*"` for the whole store or the list of files,
  and the number of rows. A snapshot that never finished, that lost rows, that has no scope, or
  whose records are in another file now is refused, and no row changes. Before, the rewind
  removed each row that the snapshot did not hold, which emptied the store for an id whose
  snapshot never finished. A row that did not change keeps its embedding and its times. The
  rewind waits for a running apply or write, and its audit entry names the rows. A sharded
  store asks each shard before it rewinds the first one. **Action for a deployment that keeps
  its own snapshots:** one of the whole store that 5.0.6 or an older release took has no scope,
  and one of some files has no number of rows. The refusal says which rows a rewind would
  remove, and names the one statement that marks the snapshot. A rewind of some files is refused
  when a record that names no file was written after the snapshot. A row that gets another text
  back loses the embedding of the later text (`tests/test_snapshot_names_its_scope.py`, `docs/storage-backends.md`).
- Markdown: a rewind of a snapshot that never finished is refused, and so is one whose
  `MANIFEST.json` comes from a PostgreSQL store, which has no copy of the records. A snapshot
  of an old release with no manifest puts its files back and removes no other file. Before,
  each of them removed corpus files that the snapshot did not hold
  (`tests/test_snapshot_names_its_scope.py`).
- Every file that is replaced whole now goes through a new temporary file with a
  random name (`file_share.atomic_write`). Before, several writers opened
  `<name>.tmp` or a similar name, so a link with that name in a cloned or
  unpacked folder sent the write to another file (`mind-mem-init`,
  `mm config set`, a vault write and others). A client config backup is created
  exclusively, so a link with its timestamped name is not written to either.
  A file that exists keeps its mode. Before, a rewrite gave it the mode of a new
  file, so a `mind-mem.json` of mode 0600 became readable by others.
- The folders, databases, ledgers, logs and reports of a store are made for their
  owner only (folders 0700, files 0600) from the first byte on, whatever the umask
  is: the search index, `served.jsonl`, `drift.db`, the evidence chain, the
  snapshots of an apply, category pages, `index.md` and a workspace folder that
  `mind-mem-init` creates. Before, the search index and others had the mode of the
  umask, so another account of the machine could read in them what it could not
  read in the Markdown files. An entry that exists keeps its mode.
- **Action for a workspace of an earlier version:** run `mm doctor` once. It closes
  what an earlier version left open, in the workspace and in `~/.mind-mem`, and
  names it under `actions` in its report. It changes only what mind-mem keeps, not
  your folder or your other files. To share a store with a group, give the group
  the rights and others none (`chmod -R g+rwX,o= <entries>`, `mind-mem.json` with
  them): `mm doctor` leaves such an entry as it is, and a new entry of that store is
  open to the group too. Give the folders `g+s` as well, so that each new entry gets the group. A
  file with an access list (`setfacl`) keeps the list, and its group gets no right from it. On a
  file system that sets no modes a write goes on.
- A report, a page or another whole text that a command writes takes the place of a
  link that leads out of the workspace; the file behind the link stays as it is.
  **Action** if a log or a ledger of your store is such a link: move the file into the
  workspace, or make the folder the link. Text is not added behind the link any more.
  `mind-mem-init` refuses a link to a file that does not exist. The same is so for a
  database, and for a workspace that has no `mind-mem.json`.
- `mm tool-run` masks keys, tokens and passwords of a known shape as `[REDACTED]`
  before it stores or prints the output and the command line. **Action** if you
  need such a value from the output: run the command without `mm tool-run`.
- A vault scan (`vault_scan`, `mm vault scan`) and an import of a note tree or a
  bundle read only regular files whose real place is in the folder. A link that
  leads out of it, a pipe, a device and a note over 1 MiB are left out, and the
  reply names each one with the reason (`skipped`, `skipped_files`; `mm vault scan`
  prints them on stderr). A link that stays in the folder is followed as before.
  **Action** if a vault holds linked notes from another place: scan that place too,
  or copy the notes; split a note over 1 MiB.
- One vault scan reads at most 50,000 notes and 256 MiB. Above that it is an error
  that names the way out, `sync_dirs` (`--sync-dirs`).
- A note or a compiled page whose header never closes is read in linear time. Before,
  a long one could hold the server for seconds.
- A damaged or cut-off `.mmcore` bundle and a dump with a value that JSON readers
  refuse (nested too deeply, a number of thousands of digits) give the normal error
  of the command (`mm import`: exit status 3) and no traceback.
- `mm install openclaw` and `mm install-all` replace the copy of the hook in
  `~/.openclaw/hooks/mind-mem/` with the one of the package and keep the old file as a backup.
  **Action:** run one of them once after an update. An update of the package does not change that copy.
- The Claude Code hook commands quote a Windows path so that each shell of Windows reads it as one word.
- `mm audit-pinned` checks the selected configuration without starting the memory store in the current folder
  (`test_audit_pinned_checks_the_selected_config_without_a_store`).
- The benchmark now sets both home variables for each child. Install tests use a temporary profile on all platforms
  (`test_both_profile_paths_select_the_control_home`, `test_install_uses_a_temporary_profile`).
- Release preflight accepts a public card for an earlier package when only the package fields and scope date differ
  (`test_previous_package_card_passes_preflight`, `test_package_lag_does_not_mask_card_drift`, `test_identical_stale_package_cards_fail_preflight`).
- Recall and vector search now share one list of valid settings. Both warn only about unknown keys
  (`test_all_recall_reads_are_known`, `test_recall_warnings_only_name_unknown_keys`).
- `active_only` had no effect on the PostgreSQL store: a list or a search returned superseded,
  completed and unstated blocks too. The list of the store now holds the blocks whose Status is
  `active`, as the Markdown store does. A search (text and vector, with or without a replica) serves
  `active`, `todo`, `doing` and `open`, as the SQLite index does, and applies this before its limit.
  A slot with one replaced and one active block is no longer refused as doubly occupied
  (`tests/test_active_only_across_stores.py`).
- A `Date` with a time behind it (`2026-03-15T10:00`, also with seconds, `Z` or an offset) counted as
  undated, so every date filter left the block out. It counts as that day, on all stores. An index
  learns the day of its old rows at its next build (`tests/test_record_day_with_time.py`).
- The per-type and per-source caps removed matches of a recall that has a filter (`since`, `until`,
  `lifecycle`, `event_id`, `min_maturity`). Such a recall applies neither cap
  (`tests/test_filtered_search_has_no_caps.py`).
- A vector search gave about 40 nearest rows of a PostgreSQL store, and the fusion asked each leg for at
  most 200, whatever limit the caller gave. The candidates follow the limit, at most 10,000. A PostgreSQL
  read tells the vector index how many rows it has to give. With conditions, or for more than 1,000
  rows, it compares each vector
  (`tests/test_vector_candidates_follow_limit.py`).
- The text search of a PostgreSQL store returned quarantined rows, and a sharded store
  ignored `active_only` and the filters of a recall
  (`tests/test_postgres_text_search_status.py`).
- A block that was replaced after the last index build was still served under `active_only`, by
  `recall()`, the hybrid search and the MCP recall of the text index
  (`tests/test_index_rows_active_only.py`).
- `mm install` and `mm install-all` with `--force` no longer replace the
  instruction files of the user. They replace only the mind-mem block of an
  earlier install or of another workspace, and a block that the user changed
  stays. `mm uninstall-all` gives back, in a file that nobody edited since, the text that an earlier forced install
  had replaced, from its backup. The README, the install guide and the
  bootstrap script no longer use `--force` for a first install.
- **Action** if you ran `--force` with an earlier version: run
  `mm uninstall-all`, or copy your text back from the
  `<file>.bak-mind-mem-*` copy beside the file.
- The installer refuses a workspace file (for example `AGENTS.md`,
  `.cursorrules` or `.github/copilot-instructions.md`) when a link in the file
  or in a parent folder leads outside the workspace. It writes, backs up and
  uninstalls nothing through such a link. A link that stays inside the
  workspace, and a link that you made in your home folder (dotfiles), are
  still followed; uninstall now finds the backups beside the linked file.
- **Action** if an instruction file in your workspace is a link to a place
  outside of it: add the block to that file by hand, or move the link.
- `mm install`, `mm install-all` and `mm uninstall-all`, with and without
  `--dry-run`, print only mind-mem's own entry, never the client's whole file
  with the entries and tokens of other servers.
- **Action** if a script of yours reads `content` from these commands: it now
  holds mind-mem's entry only, and an uninstall result has no `content`.
- The commands in `docs/supply-chain-security.md` that check a release name the
  real bundle file (`<file>.sigstore.json`), the workflow at the tag of the file,
  and the issuer.
- Under `active_only` the SQLite text index and the local vector indexes read a Status only in exact
  case, and a fact card was served when its block was not
  (`tests/test_active_only_index_legs.py`).
- Under `active_only` the graph boost of the SQLite index added neighbours that the search does not
  serve (`tests/test_active_only_index_legs.py`).
- The anticipation cache answered a larger limit from a bundle that a smaller limit had cut
  (`tests/test_anticipation_cache_limit.py`).
- The cap of 50 co-occurrence partners kept an arbitrary set. It keeps the partners seen last, newest
  first (`tests/test_cooccurrence_partner_order.py`).
- `find_similar` and `memory_evolution` cut the co-occurrence partners before they left out the ones
  that the caller cannot be given (`tests/test_find_similar_filters_before_limit.py`).
- A status change in a PostgreSQL store did not move the stamp of the recall cache, so a cached answer
  could serve the old state. The stamp holds the row count and the newest change. A store with
  replicas or shards is not cached (`tests/test_status_blind_readers.py`).
- The links section of a vault note named blocks that no read may serve, a quarantined one for
  instance (`tests/test_status_blind_readers.py`).
- The weekly briefing left out a decision of the Sunday whose `Date` has a time
  (`tests/test_status_blind_readers.py`).

