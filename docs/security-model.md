# Security Model

## Overview

By default MIND-Mem operates on local filesystem data and needs no network. The network comes with what you turn on: a PostgreSQL store, the HTTP and REST servers, model servers and model downloads, Redis, Pinecone or Qdrant, telemetry export, webhooks and `mm self-update`. Security considerations focus on data integrity, access control, and audit trails.

## Data Integrity

### Proposal System
Decisions and tasks that an agent proposes go through the proposal system:
1. `propose_update` creates a staged change
2. Human reviews the proposal
3. `approve_apply` commits the change
4. Full audit trail maintained

Other writes (deletes, imports, messages, ingested files) need no proposal. Each still needs an admission of the governance gate and leaves a record ([Governed writes](GOVERNED_WRITES.md)).

### Contradiction Detection
The `scan` tool detects contradictions between blocks, preventing inconsistent memory state.

### Rollback Support
Any applied proposal can be rolled back via `rollback_proposal`, providing recovery from incorrect changes.

## Access Control

### Namespace Access Control
No MCP tool takes a namespace identity from the caller: `recall` has no `agent_id` parameter. The namespace ACL applies only to the verified principal of an authenticated HTTP request. A stdio session is unbound: it has no token and no bound principal. The namespace ACL does not restrict it, and stdio gives no isolation between sessions or agents. The measured reach of an unbound stdio session is the table in [docs/governance.md (L3)](governance.md#l3--inference-time).

### Workspace Isolation
Each workspace is a self-contained directory. Multiple workspaces can run independently without interference. On stdio, a separate workspace is the only isolation between clients.

## Audit Trail

### Block History
The ledgers record each governed write and delete: `list_evidence` shows them, and `verify_chain` checks them. `memory_evolution` shows how a block is used (importance, access, co-occurring blocks), not its edits.

### Proposal Log
All proposals are logged with timestamps, reasons, and outcomes.

## File Security

- By default the blocks are plain-text Markdown. The full-text index and one ledger are SQLite files, and the other ledgers are JSON-lines files. The vector index also writes JSON files with excerpts of the blocks (`.mind-mem-vectors/index.json`, `.mind-mem-index/vec_meta.*.json`)
- Optional at-rest encryption (opt-in `encrypted` backend: HMAC-SHA256 keystream + encrypt-then-MAC over block files; the FTS5/sqlite-vec recall index is not encrypted). The zero-config default stores plain-text markdown and relies on filesystem permissions
  - Known limit of 5.0.8: no command seals an existing workspace, and the `encrypted` backend leaves a plaintext file in plaintext when it writes it. On files sealed by the library call or by `encrypt_file`, a search opens them in memory and `propose_update` refuses with an error ([details](configuration.md#known-limits-of-the-encrypted-backend))
- No network connection unless you turn on a feature that needs one (the core has zero external dependencies)
- No credential storage

### At-rest encryption: two modes, and what each one actually is

Be precise about these, because only one of them is authenticated encryption.

**Default (`encrypted` backend).** An HMAC-SHA256 keystream with
encrypt-then-MAC over block files. It is *not* an AEAD, and it is not AES.
It is honest confidentiality plus integrity for a local file, and the name in
the code says exactly that. A list with a MAC says which sealed bytes belong to
which path, so an exchanged or older sealed file refuses
([what it covers and what not](configuration.md#a-sealed-file-that-somebody-else-changed)). The FTS5 / sqlite-vec recall index is not
encrypted in either mode.

**Opt-in envelope mode (AES-256-GCM).** Real AEAD, provided by `tenant_kms`.
New records are written as `MMKMS1 | nonce(12) | AES-256-GCM(ct||tag)` under a
data key that `tenant_kms` mints and wraps with an operator-supplied key. The
wrapped key blob lives beside the store in the existing `0700`
`.mind-mem-keys/` directory. It runs single-tenant (`tenant_id="default"`)
today; the multi-tenant surface is already there and tested behind it.

Three gates must all open, cheapest first, so an unopted install pays nothing:

1. `MIND_MEM_KMS_MASTER_KEY_B64` is set (one dict lookup),
2. the `v4.tenant_kms` feature flag is enabled,
3. the `cryptography` package is importable.

If `cryptography` is missing the store logs a warning and falls back to the
default path — it never crashes, and mind-mem's default install stays
zero-dependency. Reads route on the record magic, so a workspace containing
both formats opens both; there is no migration step and no flag day.

These cases fail closed on purpose:

- A wrapped key blob that will not unwrap is never overwritten (the same
  discipline as a corrupt salt). One that is gone while a file sealed with it is
  there is not replaced: the start refuses with the cause `data_key_missing`.
- A master key that is set and is not a usable key (not base64, under 32 bytes)
  refuses the start with the cause `data_key_unusable`.
- A workspace with a data key is never sealed with the passphrase in its place.
  Without the master key or without `cryptography`, a read of a file of the
  default form still works, and a seal refuses with `data_key_unusable`. To leave
  the mode, turn `v4.tenant_kms` off.
- `rotate_key` refuses outright in envelope mode rather than silently rewriting
  AES-GCM records with the keystream.
