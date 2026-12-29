[Back to the configuration reference](../configuration.md)

## Block Store (Storage Backend)

Controls which storage backend is used for Markdown block I/O. Added in v3.2.0.

```json
{
  "block_store": {
    "backend": "markdown"
  }
}
```

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `block_store.backend` | string | `"markdown"` | Storage backend for block data. See Backend Values below. |
| `block_store.dsn` | string | (none) | Connection string for the Postgres backend. Example: `"postgresql://user:pass@localhost/mind_mem"`. |
| `block_store.schema` | string | `"mind_mem"` | Database schema name for the Postgres backend. |

### Backend Values

| Value | Description | Requirements |
| --- | --- | --- |
| `"markdown"` | Default. Reads and writes plain Markdown files under the workspace corpus directories. Zero dependencies. | None |
| `"encrypted"` | Transparent authenticated encryption at rest (HMAC-SHA256 keystream + encrypt-then-MAC; **not** AES/SQLCipher — the recall index is not encrypted) via `EncryptedBlockStore`. Wraps the markdown backend. It seals no existing plaintext file: see [Known limits](#known-limits-of-the-encrypted-backend). | `MIND_MEM_ENCRYPTION_PASSPHRASE` env var must be set to a non-empty string. |
| `"postgres"` | Postgres-backed block store with atomic snapshot/restore, upsert writes, FTS search, and read-replica routing. Ships in v3.2.0. | `block_store.dsn` required; `pip install "mind-mem[postgres]"`. |

### Encrypted Backend

Set the passphrase via environment variable (never in the config file):

```bash
export MIND_MEM_ENCRYPTION_PASSPHRASE="your-strong-passphrase"
```

Then set the backend in `mind-mem.json`:

```json
{
  "block_store": {
    "backend": "encrypted"
  }
}
```

The factory raises `BlockStoreError` if `backend` is `"encrypted"` and the environment variable is absent or empty, or if the encrypted store cannot start (a passphrase under 8 characters, a damaged salt file, a key directory that cannot be written). The error names the cause and the workspace, never the passphrase. No caller opens the plain store in its place. The passphrase set on its own (backend `"markdown"` or no `block_store` section) selects the encrypted store too, with the same refusal: on a workspace that was never sealed that store reads and writes plaintext and creates `.mind-mem-keys/`. With no passphrase and no `"encrypted"` backend the plain Markdown store opens. When a corpus file of the workspace is sealed, that store takes no write: each one is refused with the cause `passphrase_missing`, because the text would lie in the clear beside the sealed files. A search refuses with the same cause, because an answer without the sealed files would look whole. A look at one block of a plain file, a list and an export are as before.

#### Known limits of the encrypted backend

Known limits of release 5.0.8:

- No command seals the files of an existing workspace, and the backend leaves a plaintext file in plaintext when it writes it. With the setup above, the corpus files of a new workspace are plaintext. The backend seals a new file only when the corpus already holds a sealed one.
- Two ways seal a file: the library call `mind_mem.block_store_encrypted.encrypt_workspace(workspace)` and the admin tool `encrypt_file` (one named file). After either one a search opens the sealed files in memory and finds their blocks. It reads the files themselves then, not the index, because no index holds a word of a sealed file: a large workspace answers slower. The vector search does not cover them. What a search writes down there, such as the log of retrievals, holds the ids and no word of the question. The served ledger keeps the SHA-256 of the question, as in every workspace: somebody who guesses a short question can check the guess. `propose_update` refuses with an error. An index that was built before the seal keeps its plaintext copy until the next build that changes a row.
- A search of a workspace with a sealed file asks no model to rank or label the hits (`recall.llm_rerank`, the `llm` member of `retrieval.reranker_ensemble`, `extraction.enrich_on_recall`), and its answers stay in no cache: not in Redis, not in the memory of the server. A chat (`chat_with_memory`) gives the excerpts to the model that you set for it, and a query expansion by a model gives it the question. Set a model of this machine for them when the text may not leave it.
- The text of a sealed file can be in the clear in other files of the workspace. What was written before the seal stays: the recall index and its vectors, the category files, the graph, and the records of an apply. After the seal, `mm index` writes the text to `index.md` and `log.md`, and an apply writes it to its undo records. Use disk encryption for the whole workspace folder.
- `encrypt_file` takes the files that `encrypt_workspace` seals: `.md` files below `decisions/`, `tasks/`, `entities/` and `intelligence/`. Key material, `mind-mem.json`, databases, locks and ledgers are refused by name. `decrypt_file` opens each sealed file of the workspace, wherever it stands. A salt that `encrypt_file` of release 5.0.4 or older sealed cannot be opened again: take the salt from a copy of `.mind-mem-keys/`.
- A start never makes a new salt where a sealed file exists. It refuses with the cause `salt_missing` and names the key folder: put it back with `mind-mem-backup restore`, or from another copy. When no salt is there and a file or folder of the workspace cannot be read, it refuses with the cause `workspace_unreadable` and names it. A folder that does not exist, or is empty, starts.
  - A workspace inside this one that has its own key in its own `.mind-mem-keys/` does not count: its files open with that key. `lost+found` in the root of the workspace is passed over.
  - In key service mode the files need the data key (`tenant-default.dek`), not the salt. When the data key is there and only the salt is lost, the start makes a new salt. With a list of the sealed files (below) the reads refuse then, because the list was made with the old salt: `mind-mem-backup restore` puts the old salt back, or `mm seal accept` makes the list again.
  - A key folder that this user cannot write (mode 0500, a mount that is read-only) opens for a read. Its mode stays.
  - Of several first starts at once one makes the salt. The others wait for it.

#### A sealed file that somebody else changed

`.mind-mem-sealed/list` names each sealed file of the workspace with the SHA-256 of its sealed bytes and has a counter that goes up with each change. A MAC with a key of the passphrase covers the list, and each file that this version seals carries its own path under its MAC. Your home folder keeps, beside the list of your workspaces (`~/.mind-mem/workspaces`, one small file with mode 0600), that this workspace has a list and the highest counter that this user account saw.

This is what is noticed when somebody can write into the folder (a sync folder, a file share) and does not have the passphrase. A read refuses with the cause `sealed_files_changed`, or `decrypt_failed` for a list or a file that does not open. No write builds on such a file, and no seal run and no change of the passphrase seals it again.

| Change without the passphrase | Noticed |
|---|---|
| A plain text, an older sealed copy, another sealed file or nothing in the place of a sealed file | yes |
| A link in the place of a sealed file or of its folder, also a link to a sealed file | yes |
| One changed bit in a sealed file or in the list, an entry taken off the list | yes |
| A sealed file that is not on the list, or one under another name | yes |
| A list that the passphrase did not make, also an empty one with every sealed file taken away | yes. Nothing of it is taken, also not its counter |
| The list deleted | yes, on a machine and user account that saw the list before. On another one only when a file is left that this version sealed |
| An older list put back, alone, with one older file or with the whole workspace | yes, on a machine and user account that saw a later list. On another one: no |
| A list that was copied during a write put back with another plain text | yes. The list takes only the text of that write |
| A plain text in the place of a file that a stopped write left open | yes, when it is not a text of that write |
| After a write that was cut off: the bytes from before that write, until the next write of that file | no |
| A new plain file. A workspace can hold both kinds, so a plain file that was never sealed is read as before | no |
| The snapshots and receipts below `intelligence/applied/` | no |
| Files that were changed before the first start of this version, or before the first look of a user account. They are taken as they are | no |
| Plain files, and files sealed by 5.0.6 or older, that were changed inside a backup archive before its restore | no |
| Any change, for a program that reads the workspace with the `markdown` backend and no passphrase | no |

- `mm seal check` names each difference and changes nothing. It exits 1 when there is one, and when the workspace has no list yet.
- `mm seal accept` takes the files as they are now. It is the way out of each of these refusals, except for a sealed file that no key opens: restore that file from a backup, or take it away. Run it when the change is yours: you put a copy back, renamed, linked or deleted a sealed file, copied the whole workspace back with another program, or made a new workspace in the place of an old one. When it is not yours, restore a backup with `mind-mem-backup restore --force`. Without `--force` a file that stands in the place of a sealed one stays, and goes on refusing. A path that cannot be read, and a sealed file below a key folder that is not the one of the workspace, are refusals of `accept` too, with their names: nothing is said of a file that was not read.
- A restore with `mind-mem-backup restore`, a rollback, a change of the passphrase and each write of mind-mem keep the list and the record in your home by themselves.
- The first start of this version on a workspace of 5.0.6 or older makes the list from the sealed files that are there, and logs `sealed_files_listed_for_the_first_time`. No other file is written for it. A file takes the new form at its next write.
- While a sealed file or a folder cannot be read, or a sealed file does not open with the keys at hand, no list is made: a list of a part of the files would lock the others. The workspace reads and writes as with 5.0.6, no change is noticed, and the log (`sealed_list_not_made`), `mm seal check`, `mm doctor` and the tool `memory_health` name the path. The first start after the repair makes the list. For a file that no key opens any more, `mm seal accept` makes the list without it.
- File names are compared in the Unicode form NFC, so a sync program that changes the form of a name changes nothing.

**Two user accounts or two machines on one workspace.** Each one has its own record. The first look of an account takes the list as it is, one time, and logs `sealed_list_seen_for_the_first_time` with what it could not check. After that each account refuses a deleted and an older list by itself. The counter goes on from the highest one, also after `mm seal accept` and after a restore, so what one account does by these ways in the present folder never makes the other one refuse. When one of them copies an older workspace back with another program, or restores a backup into a folder that was deleted, each account that saw a later list refuses, and `mm seal accept` ends it. Run it from the account that saw the highest counter (the refusal names it) and it ends for all of them. From another account it ends for that one only, and the next one that refuses runs it too. With a home that cannot be written the workspace works, and the log says what is not checked (`sealed_list_record_not_kept`). The same is true for a home that cannot be reached. Two system users can share a workspace when both can read the salt, the list and the folders: the list takes the group and the mode of the salt, and keeps the mode that you give it.

**5.0.6 and this version on one workspace.** Update all programs together. 5.0.6 cannot open a file that this version wrote, and this version refuses a file that 5.0.6 wrote after the list was made. When both wrote, neither version opens the whole workspace. Nothing is lost: stop every program of 5.0.6, then run `mm seal accept` with this version. It opens everything, with the changes of both. 5.0.6 stays locked out of the files that this version wrote. The way back to 5.0.6 is a restore of a backup that 5.0.6 made.

#### Change the passphrase

No command changes the passphrase. The library call does, with every other program of the workspace stopped:

```python
from mind_mem.encryption import EncryptionManager

EncryptionManager(workspace, old_passphrase).rotate_key(new_passphrase)
```

- It finds every sealed file of the workspace, snapshots included, and seals each one again under the new passphrase and a new salt. A list of files as the second argument must name them all, and can add files outside of the workspace. Their paths stand in the clear in `salt.next` until the rotation ends. A sealed file that the list misses, a file that does not open, a path that cannot be read, a file that the list of the sealed files names and that was not reached, and a sealed file below a key folder that is not the one of the workspace are refusals with the name of the file, and nothing is written.
- A stop at any point (a kill, a power failure, a full disk) loses no file. When the call raises `RotationStopped`, or its process ended, set the new passphrase and start any program: the start ends the rotation. The same call with the same new passphrase ends it too. Until then the key folder holds `salt.next`: do not delete it.
- When the start cannot end it (a folder that is read-only, a file outside of the workspace that is not there), it reads and writes with both keys, logs `stopped_key_rotation_not_ended` with the reason, and the next start tries again.
- When nothing was changed yet, the old passphrase still opens every file, and the rotation can run again, also to another passphrase. The `salt.next` of the first one is kept in the key folder as `salt.next.<8 characters>.aside`.
- A backup keeps the passphrase of its own time.

#### Backup of a sealed workspace

A backup that holds a sealed file also holds `.mind-mem-keys/` and a `backup-manifest.json` that says so. The key folder opens nothing without the passphrase. The passphrase is not in the archive, so keep it somewhere else.

A restore writes only what a backup holds: the corpus folders, `memory/`, `summaries/`, `shared/`, `agents/`, `mind-mem.json` and `mind-mem-acl.json`. Any other name in the archive is counted in `blocked`. The config and the access list of a workspace that is there stay as they are, also with `--force`.

A backup lists the sha256 of each of its files as its last member. A restore refuses an archive with a corpus file that differs from the list, is not on it or is gone, and writes nothing then. The reply of `restore_workspace` says `"digests": "verified"`, or `"absent"` for an archive of 5.0.6 or older.

A restore opens each sealed file of the archive in memory before it writes anything, so it needs `MIND_MEM_ENCRYPTION_PASSPHRASE` with the passphrase of the time of the backup:

- A sealed file that does not open is a refusal, and nothing is written. With `--force` the files that open are restored, and the others stay in the archive and are named. When none opens, `--force` is refused too.
- When the archive has other keys than the sealed files of the workspace, the restore is refused. With `--force` the present key folder, the sealed files and the files that the archive replaces move to `.mind-mem-aside/restore-<time>/` first, and the command names that folder. It is a workspace of its own: its files open with its keys. Nothing deletes it: `mm doctor` names it under `moved_aside` with its date and size, and the reply of a delete or a clear names it in `copy_may_be_in`, because an erased block can still be in it. Delete it when you no longer need it.
- A backup of release 5.0.4 or older holds no keys. It goes back into the workspace it came from while that workspace still has the same keys. Anywhere else the refusal says that the archive holds no key material: put the `.mind-mem-keys/` of that time in place first.
- When the key folder of the workspace is lost or damaged and the keys of the archive open its sealed files, the restore puts them back, with or without `--force`. No file moves. When only `salt` is lost and `salt.previous` or the data key is still there, the salt goes back beside it. Through a key folder that is a link the restore never writes: it says which file to copy.
- In key service mode (`v4.tenant_kms`) the restore also needs `MIND_MEM_KMS_MASTER_KEY_B64` and the package `cryptography`. The mode comes from the `mind-mem.json` of the workspace and from the records of the archive.
- Two members of the archive that are one file (`./tasks/TASKS.md` and `tasks/TASKS.md`) are a refusal. Undo journals, index files, `.mind-mem-aside/` and a key folder that opened no file are never written; `left_out` names them.
- From the check to its last write the restore keeps an apply, a passphrase rotation and each write to a sealed file out. A writer waits, or it refuses with the cause `keys_changed` and writes nothing: open the workspace again and repeat the write. The refusal names the lock file and the process that holds it. The lock of a process that ended counts for nothing, also when another program has its number now (Linux; on another system delete the lock file by hand in that case). A lock file with nothing in it, which a stop at the wrong moment can leave, counts for up to 5 minutes. When a writer does not end in 30 seconds, the restore refuses before it writes. A plain file that the restore replaces with `--force` is written over, as before.
- A sealed file of the workspace that no key opens is never written over: `--force` moves it aside, and `closed_here` names it.
- A sealed file outside of the backed-up folders, such as one in the root, is not in the backup. The backup names it in a warning.

### Postgres Backend (v3.2.0+)

```json
{
  "block_store": {
    "backend": "postgres",
    "dsn": "postgresql://mind_mem:secret@localhost:5432/mind_mem_db",
    "schema": "mind_mem"
  }
}
```

Install the optional dependency before enabling:

```bash
pip install "mind-mem[postgres]"
```

See `docs/storage-backends.md` for Docker Compose setup, schema details, read-replica routing, and performance tuning.

### Factory API

```python
from mind_mem.storage import get_block_store

# Auto-load backend from <workspace>/mind-mem.json
store = get_block_store("/path/to/workspace")

# Or pass config explicitly (useful in tests)
store = get_block_store("/path/to/workspace", config={"block_store": {"backend": "markdown"}})
```

---

## Environment Variables

Environment variables take precedence over config file values where applicable.

| Variable | Description |
| --- | --- |
| `MIND_MEM_WORKSPACE` | Workspace path. Used by the MCP server, hooks, and scripts to locate the workspace. This is the ONLY way to set it in config-space — `workspace_path` was removed in 5.0.2 because nothing read it. Use an absolute path. Falls back to the current directory; a workspace there (or at a relative path) is served only when you took it as yours with `mind-mem-init` or `mm trust` ([details](../cli-reference.md)). |
| `MIND_MEM_WORKSPACE_REGISTRY` | Absolute path of the folder that lists the workspaces you took as yours, and keeps for each sealed workspace the highest counter of its list that you saw. Default: `~/.mind-mem/workspaces`. |
| `MIND_MEM_KNOWN_PICKLE_IMPORTS` | Imports that the pickle check of `mm audit-model` passes beside the known ones: exact names as `module.name`, with commas between them. An import can be a call, so add only names whose code you know. Default: none. |
| `MIND_MEM_TOKEN` | User bearer token of every server door (`mm http-serve`, REST, MCP HTTP, gRPC, `mm ingest-serve`). When set, protected requests must authenticate. Not required for stdio transport. Not read while `MIND_MEM_TOKENS` is set. HTTP/REST authentication fails closed without configured credentials or an explicit loopback opt-in validated by the official launcher. Other configured credential mechanisms retain their own verification requirements; the opt-in never bypasses them. |
| `MIND_MEM_TOKENS` | Comma-separated user tokens of every server door, in place of `MIND_MEM_TOKEN`; an entry may end in `\|exp=<epoch>`. `mm token rotate` writes it. |
| `MIND_MEM_HTTP_WHOLE_CORPUS` | `1` serves the whole workspace to each token of `mm http-serve`, as it was before 5.0.8. Default: `0`, the blocks of `shared`, as on REST and MCP HTTP without an ACL file. |
| `FORWARDED_ALLOW_IPS` | Address of the reverse proxy in front of REST or MCP HTTP (comma-separated for more). Unset, `X-Forwarded-For` is not read and the peer address of the connection counts for the rate limits. |
| `MIND_MEM_ADMIN_TOKEN` | Separate admin bearer token (comma-separated for more than one) for privileged routes and tools. Same fail-closed contract as `MIND_MEM_TOKEN`. |
| `MIND_MEM_ALLOW_UNAUTHENTICATED_LOCALHOST` | Development opt-in (set to `1` / `true` / `yes`), also available as `--allow-unauthenticated-localhost` on `mind-mem-mcp`, `mm serve` and `mm http-serve`. The official launcher must validate a loopback bind (`127.0.0.1` / `::1` / `localhost`), and no authentication mechanism may be configured. REST apps constructed directly with `create_app()` fail closed even when this variable is set; the environment variable and request Host header cannot establish the server's bind address. Never enable anonymous access in production. Under a configured or invalid namespace ACL, anonymous MCP HTTP refuses every tool call and resource read. |
| `MIND_MEM_LOG_LEVEL` | Logging level for structured JSON logging. Valid values: `DEBUG`, `INFO`, `WARNING`, `ERROR`. Default: `INFO`. |
| `MIND_MEM_LIB` | Absolute path to the compiled MIND kernel shared library (`libmindmem.so` / `libmindmem.dylib`). Overrides the default search paths. Must point to a file within the `lib/` directory of the MIND-Mem installation for security. |
| `MIND_MEM_HOME` | Not read any more: the OpenClaw hook runs the installed package. |
| `MIND_MEM_TRUST_WITHOUT_AUDIT` | `1`: load a local checkpoint folder that the model gate refuses, code files included, and record it in the gate ledger. Without it, and for every hub name, the in-process model backend loads weights and settings only. It also holds for a local folder in `recall.model` or of a reranker. |
| `MIND_MEM_VLLM_URL` | Base URL for a local vLLM OpenAI-compatible server. Default: `http://localhost:8000/v1`. Used only when `extraction.backend` is `"vllm"` or `"auto"`. |
| `MIND_MEM_LLM_BASE_URL` | Base URL for any OpenAI-compatible endpoint (LM Studio, llama-server, TGI, OpenAI, etc.). Default: the value of `MIND_MEM_VLLM_URL`. Used only when `extraction.backend` is `"openai-compatible"` or `"auto"`. |
| `MIND_MEM_LLM_API_KEY` | Optional API key for the `openai-compatible` backend. Sent as `Authorization: Bearer <key>`. Not required for local endpoints. |
| `MIND_MEM_ENCRYPTION_PASSPHRASE` | Passphrase for the `encrypted` block store backend. Required when `block_store.backend` is `"encrypted"`; set on its own, it selects the encrypted store for the Markdown corpus too. Spaces at its ends are removed. Never put this value in the config file — always use an environment variable or a secret manager. |

---

## MIND Kernel Configuration

In addition to `mind-mem.json`, MIND-Mem supports `.mind` kernel files -- INI-style configuration files in the `mind/` directory of the workspace. These provide fine-grained tuning for the recall pipeline.

Kernel files are loaded by `mind_ffi.py` and override BM25 parameters and field weights at query time.

### Kernel File Format

```ini
[bm25]
k1 = 1.5
b = 0.8

[fields]
Statement = 3.0
Tags = 2.0
Title = 2.5
```

### Available Kernels

Kernel files are discovered from `<workspace>/mind/` and listed via the `list_mind_kernels` MCP tool. Common kernel names include:

| Kernel | Purpose |
| --- | --- |
| `recall.mind` | BM25 parameters (`k1`, `b`) and field weight overrides |
| `rm3.mind` | RM3 expansion parameters |
| `rerank.mind` | Reranking configuration |
| `temporal.mind` | Temporal scoring adjustments |
| `adversarial.mind` | Adversarial query handling |
| `hybrid.mind` | Hybrid search tuning |

Kernel parameters override in-code defaults when present. The `get_mind_kernel` MCP tool reads a specific kernel as structured JSON.

---
