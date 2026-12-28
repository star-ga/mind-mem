[Back to the CLI reference](../cli-reference.md)

## Evidence-chain subcommands (5.0.2)

`memory/evidence_chain.jsonl` is append-only and hash-linked. When its links
break, `EvidenceChain` loads **zero** records — the loader stops at the first
record it cannot trust rather than pass a verified prefix off as the history —
and every governed write is then refused, because appending to a chain with no
trustworthy tail would root a second chain at the genesis hash behind the
untrusted one. `mind-mem-verify` can only report "compromised". The command
has four subcommands: `survey`, `verify-archive`, `witness`, and `recover`.

Recovery **never repairs**. No stored hash is rewritten, no record is dropped
or reordered. The damaged file is archived intact and a new chain is started
whose first record anchors the archive's digest, so the break stays visible
and citable forever.

### `mm chain survey [workspace] [--store PATH] [--limit N] [--json]`

Read the store end to end and report every linkage break, classified:

| Kind | Meaning |
|------|---------|
| `genesis_restart` | A record claims the genesis hash as its parent while records precede it — a writer that loaded nothing and started over |
| `fork_from_stale_head` | A record links to a real but earlier hash — two writers each believed they owned the tail |
| `unknown_parent` | The named parent appears nowhere at or before the record |
| `non_genesis_root` | The first record does not start at the genesis hash |
| `self_hash_mismatch` | The record's own hash does not match its fields — tampering, not forking |
| `unreadable_record` | The line is not an evidence record at all |
| `scheme_downgrade` | A legacy-scheme record after a v3 one |

Opens the file read-only, takes no lock, writes nothing, and creates nothing —
safe on a live workspace. Exits **1** when the chain is damaged, so it works as
a CI gate; **0** when intact; **3** when there is no store.

```
mm chain survey                      # the workspace's own chain
mm chain survey --store /tmp/copy.jsonl --limit 0 --json
```

### `mm chain verify-archive [workspace] [--store PATH] [--json]`

Re-hash every archive a recovery anchor attests and compare it with the
sha256 that anchor recorded. Writes nothing. Exits 1 when an archive is
missing, unreadable, or altered, and when the store has no anchors.

| Flag | Default | Description |
|------|---------|-------------|
| `workspace` | `.` | Workspace path. |
| `--store` | empty | Check this JSONL file instead of `<workspace>/memory/evidence_chain.jsonl`. |
| `--json` | off | Emit machine-readable JSON. |

### `mm chain witness [workspace] --anchor-id ID --anchor-hash HEX [--entries N] [--authority A] [--trust-assumption TEXT] [--confirm] [--json]`

Fix a legacy recovery anchor's companion boundary under explicit operator
authority. Prints the witness and its digest. Writes nothing until that
digest is pinned in `mind-mem.json` and `--confirm` is given.

| Flag | Default | Description |
|------|---------|-------------|
| `workspace` | `.` | Workspace path. |
| `--store` | empty | Act on this JSONL file instead of the workspace ledger. |
| `--anchor-id` | required | The exact anchor evidence id. |
| `--anchor-hash` | required | The exact anchor evidence hash. |
| `--entries` | current chain length | Companion prefix length the boundary fixes. |
| `--authority` | `operator` | Authority the witness records. |
| `--trust-assumption` | `fixes the boundary under operator authority; restores no historic trust` | The explicit assumption, recorded verbatim. |
| `--confirm` | off | Append the attestation. Requires the digest already pinned. |
| `--json` | off | Emit machine-readable JSON. |

### `mm chain recover [workspace] [--store PATH] --confirm [--expect-sha256 HEX] [--actor A] [--reason R]`

Seal a damaged chain and re-anchor it. In order:

1. **Print the census** — every run, including the run that acts, so nothing
   is retired before the operator has seen what is being retired.
2. **Archive** the store byte-for-byte to `evidence_chain.jsonl.damaged-<UTC>`,
   prove the copy faithful by digest, and drop its write bits. An archive path
   that already exists is refused, never overwritten.
3. **Anchor** — replace the store with one record linked from the genesis hash,
   whose `payload_hash` *is* the archive's sha256 and whose metadata carries
   the record count, head hash and break census. Because the v3 preimage covers
   `metadata`, that census is as tamper-evident as the record itself.

Afterwards the new segment verifies from its own genesis and accepts governed
writes again; the archive still fails to verify, which is the point.

Refused — with nothing written — when the chain verifies clean (recovery seals
a broken history; it is not a tidy-up), when the store is absent or empty, and
whenever `--confirm` is absent. Exits **0** on success or on a dry run over a
damaged chain, **3** on a refusal.

```
mm chain recover                                    # census only, writes nothing
mm chain recover --confirm --expect-sha256 "$REVIEWED_DIGEST" \
  --actor operator --reason "3.8.3 genesis restarts"
```

Rehearse on a copy before running against a workspace — `--store` exists for
exactly that, and it is the only safe way to try an operation that retires a
ledger:

```
cp memory/evidence_chain.jsonl /tmp/rehearsal.jsonl
mm chain recover --store /tmp/rehearsal.jsonl --confirm
```

---

## Block-kind subcommands (5.0.1)

The v4 block-kind taxonomy's operator surface. Requires
`"v4": {"block_kinds": {"enabled": true}}` in `mind-mem.json`; every command
exits 64 with an actionable message when the flag is off.

### `mm kinds backfill`

Classify every **admitted** block into the v4 kind index. Writes only the v4
side store `<workspace>/index.db` — no corpus file is touched and nothing is
minted, so this is an index build, not an ingest. Blocks the governance gate
withholds (quarantined, pending) are never indexed.

Three further steps run only if their own flag is on, in this order:

| Flag | Step |
|------|------|
| `v4.kind_summaries` | Rebuild one summary per kind (read back via `category_summary`) |
| `v4.embedding_pipeline` | Derive an embedding per block, using `recall_vector`'s provider chain when available and the stdlib hashed-trigram embedder otherwise |
| `v4.hnsw_kind_index` | Register those embeddings under each block's primary kind, so `find_similar(..., kind=...)` has a partition to scan |

Idempotent and replayable: two runs over an unchanged corpus write identical
rows.

```
mm kinds backfill
```

### `mm kinds list [--kind KIND] [--limit N]`

List the block ids carrying one kind, with each block's full tag set. `--kind`
is one of `entity`, `concept`, `source`, `synthesis`, `image`, `audio`,
`code`, `structured`, `unspecified` (default `entity`). An empty answer on a
workspace that was never backfilled means exactly that — run `mm kinds
backfill` first.

---

## Vault subcommands

### `mm vault scan <vault_root>`

Walk a Markdown vault and print all parsed blocks as JSON. It reads regular files
of the vault only: a link that leads out of the vault, a pipe or a device, and a
note over 1 MiB are left out and named on stderr. `--sync-dirs` limits the scan to
some folders; a scan reads at most 50,000 notes and 256 MiB.

### `mm vault write <vault_root> <relative_path>`

Write a block to a vault file. A target in a directory that a workspace's store
owns (also the category summaries, frames, guardrails and `mind/` folders), in a
hidden folder under the workspace root, in a file that the workspace's
configuration names, or directly in the root folder of a workspace, is refused
with one `ERROR:` line and exit code 1, and nothing is written. A link at the root
or at any depth in the store's own folders is followed, and each folder that a
store link leads to is searched the same way, at each hop and wherever it lies,
so a store folder or file that a link takes elsewhere is still refused. The workspaces are each folder above the target that holds
`mind-mem.json`, and the workspace that `MIND_MEM_WORKSPACE` names or the current
folder when it holds `mind-mem.json`; a store of another workspace that a link
takes into the vault is not seen. A note goes in a folder of the vault.

---

## Skill subcommands

### `mm skill install [--target DIR] [--force] [--dry-run]`

Copy the bundled `mind-mem` agent skill — a table-of-contents `SKILL.md` plus
`references/*.md` (install, CLI, configuration, troubleshooting, MCP vs CLI,
FAQ) — into an agent skills directory. The skill lands in `<target>/mind-mem`
(default target: `~/.claude/skills`). An existing copy that differs is left
alone unless `--force` is given. The source files live at
[`skills/mind-mem/`](../../skills/mind-mem/SKILL.md).

```bash
mm skill install                           # ~/.claude/skills/mind-mem
mm skill install --target ~/.codex/skills  # any agent that reads SKILL.md folders
```

### `mm skill list`

List all discovered skills across configured skill sources.

### `mm skill test <skill_id>`

Generate and run synthetic tests for a skill.

### `mm skill analyze <skill_id>`

Run a multi-model critique of a skill.

### `mm skill optimize <skill_id>`

Full optimization loop: test → analyze → mutate → validate → submit to governance.
A run that ended after its signal landed did not name the signal in the history. The next run for the skill does.

### `mm skill history <skill_id>`

Show optimization run history.

### `mm skill score <skill_id>`

Show the current consensus score for a skill.

---

## MIC/MAP subcommands (v3.8.11)

MIND-Mem ships the same MIC/MAP serialization formats used by the wider STARGA
stack — `mic@2` (text) and `mic-b` (varint binary). The `mm mic` subcommand
exposes them on the CLI; the corresponding MCP tools are documented in
[`docs/mcp-integration.md`](../mcp-integration.md). For the format spec, runnable
example, and Python API see [`docs/mic-map.md`](../mic-map.md).

### `mm mic convert <file> --to {mic2|micb} [-o <out>]`

Convert a MIC graph file between text and binary forms. Auto-detects the input
format from the magic bytes / leading header line. When `-o` is omitted, writes
to stdout (text for `mic2`, raw bytes for `micb`).

```
mm mic convert graph.mic2 --to micb -o graph.micb
mm mic convert graph.micb --to mic2          # text to stdout
```

### `mm mic inspect <file> [--json]`

Print a structural summary: format, type/value/node counts, output index, and a
per-value breakdown. `--json` emits a machine-readable envelope.

```
mm mic inspect graph.mic2
mm mic inspect graph.micb --json
```

---
