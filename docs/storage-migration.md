# Storage Backend Migration Guide

v3.2.0 introduces a pluggable storage backend. The default remains
the Markdown-on-disk corpus that has shipped since v1.0. This guide
covers one move, **Markdown → Postgres** (new in v3.2.0) — for teams
that need multi-host shared workspaces, cross-region replicas, or
`LISTEN/NOTIFY`-based invalidation.

The `mm migrate-store` command (v3.2.0+) copies the blocks, counts the
copy and keeps the source intact so you can roll back. You switch the
backend yourself (§3.3). No command moves a Postgres store back to
Markdown.

---

## 1. When to migrate to Postgres

The Markdown backend is strictly better for:

- Single-host, single-user workspaces.
- Offline / air-gapped deployments.
- Workspaces that want `grep` / `rg` / Obsidian / plain-file tooling.
- Workspaces smaller than ~10 MB of corpus text (~200,000 blocks).

The Postgres backend is strictly better for:

- Multi-host shared workspaces (several MIND-Mem processes, possibly
  on different machines, pointing at the same logical memory).
- Workspaces that exceed ~10 MB of corpus text where concurrent read
  performance matters more than grep-ability.
- Deployments that need `LISTEN/NOTIFY`-based cache invalidation
  across client processes (saves the polling overhead of file
  watchers).
- Teams with an existing Postgres + pgvector ops story (backup,
  monitoring, point-in-time recovery).

If you're unsure, stay on Markdown. Moving to Postgres later is a
one-command operation, but it goes one way: no command brings what you
wrote to Postgres back into the Markdown files.

---

## 2. Prerequisites

### Postgres side

- PostgreSQL 14+ (16 recommended).
- `pgvector` extension available (`CREATE EXTENSION IF NOT EXISTS
  vector;`) — only needed when you turn on hybrid / vector search.
- A dedicated role + database:

  ```sql
  CREATE ROLE mindmem LOGIN PASSWORD '<strong-password>';
  CREATE DATABASE mindmem OWNER mindmem;
  \c mindmem
  CREATE EXTENSION IF NOT EXISTS vector;
  ```

- A DSN string, either:
  - `postgresql://mindmem:<password>@localhost:5432/mindmem`
  - `postgresql:///mindmem?host=/var/run/postgresql` (unix socket)

### MIND-Mem side

- v3.2.0 or later (`pip install --upgrade mind-mem`).
- The `postgres` extra: `pip install mind-mem[postgres]` — this
  pulls `psycopg[binary]` + `pgvector`.

---

## 3. Markdown → Postgres migration

### 3.1 Dry-run

Start with a dry-run. It walks the source and prints the counts. It
writes nothing and does not connect to Postgres.

```bash
mm migrate-store \
    --from markdown \
    --to postgres \
    --dsn postgresql://mindmem:***@localhost:5432/mindmem \
    --dry-run
```

The output is a JSON envelope listing:

- `mode`, `from_backend`, `to_backend`, `workspace`, `dsn` (without the
  password) and `schema` — what would run.
- `block_count_total` — total blocks in the source.
- `block_count_migratable` — the blocks that have an ID.
- `blocks_skipped_no_id` — the blocks that have none.

### 3.2 Execute

```bash
mm migrate-store \
    --from markdown \
    --to postgres \
    --dsn postgresql://mindmem:***@localhost:5432/mindmem \
    --execute
```

Steps the command performs:

1. Loads every block that has an ID from the Markdown corpus.
2. Ensures the Postgres schema exists
   (`PostgresBlockStore._ensure_schema`).
3. Records the move as one governed batch.
4. Creates each block only when its ID is free, and reads it back. An
   ID that the target holds with the same content is left as it is, so
   a second run is safe. An ID that it holds with other content is a
   conflict: it is skipped, never replaced.
5. With `--with-embeddings`, fills the vector of every block.
6. Checks that `SELECT COUNT(*) FROM blocks` is not less than the
   number of rows it wrote.
7. Writes a **migration receipt** to
   `memory/migrations/<ts>-markdown-to-postgres.json` with the
   counts, the conflicts and errors, and the DSN without its password.
   The command exits 1 when there is a conflict or an error.
8. **Leaves the Markdown corpus intact.**

It takes no lock and no snapshot, and copies no snapshots. Stop the
programs that write to the workspace first, and take a backup with
`mind-mem-backup backup /path/to/workspace` when you want one. The swap of which backend
   MIND-Mem actually reads from is a separate step (§3.3).

Expected throughput: ~2,000 blocks/second on localhost Postgres,
~200 blocks/second over a LAN link, ~20 blocks/second over WAN.

### 3.3 Flip the backend

Edit `mind-mem.json`:

```jsonc
{
    "block_store": {
        "backend": "postgres",
        "dsn": "postgresql://mindmem:***@localhost:5432/mindmem",
        "schema": "mind_mem"
    }
}
```

Restart the MCP server. Verify:

```bash
mm doctor   # "block_store_class" should be "PostgresBlockStore"
mm recall "something you remember" --limit 5
```

If recall is empty, look at `recall.namespace_properties` in `mind-mem.json`:
`mind-mem-init` writes it, and while it is there recall leaves out the blocks
that came over, because `mm migrate-store` stores no file name with them. If
you did not change that section, empty it with these commands: its first values
restrict nothing.

```bash
mm bind --rebind   # accepts your hand edit above: look at mind-mem.json first
mm config set recall.namespace_properties '{}'
```

Do not empty it by hand. After a hand edit `mm config set` refuses, and with
`governance_mode` `propose` or `enforce` governed writes are blocked too, until
`mm bind --rebind`.

The Markdown corpus stays on disk — untouched, still parseable,
still `grep`-able. If you want to free the space and are sure the
migration stuck, remove it manually after a cooling-off period.

### 3.4 Rollback

If something is off:

```bash
# Revert the config
mm config set block_store.backend markdown

# Restart
```

Because Markdown was never truncated, this is instant. Postgres
still has the migrated data; you can try again later.

If you *have* dropped the Markdown corpus, restore the backup that you
took before the migration. No command rebuilds the Markdown files from
Postgres:

```bash
mind-mem-backup restore /path/to/workspace --input <backup file>
```

---

## 4. Postgres → Markdown migration

Not available: `mm migrate-store` refuses this direction. To go back,
revert the config (§3.4). The Markdown corpus is then as it was at the
migration, without what was written to Postgres since.

---

## 5. Performance tuning

### Postgres

- `shared_buffers = 25% of RAM`.
- `max_connections = 50` is usually enough — MIND-Mem's default
  connection pool is 10.
- Create a partial index on active blocks once the table exceeds
  ~100k rows:

  ```sql
  CREATE INDEX blocks_active_updated ON mind_mem.blocks (updated_at DESC)
      WHERE active;
  ```

- For hybrid search, install `pgvector` 0.5.0 or later. The store makes the
  HNSW index `blocks_embedding` itself.

### Markdown

- Use an SSD. Spinning rust will cripple snapshot rollback speed.
- Keep the workspace on a local filesystem. NFS / SMB turns every
  file lock into a network round-trip.

---

## 6. Multi-region / replica setups

`PostgresBlockStore` does not itself do replication. Use
Postgres-level streaming replication (`pg_basebackup`) or logical
replication (`pglogical`). For read scaling:

```jsonc
{
    "block_store": {
        "backend": "postgres",
        "dsn": "postgresql://mindmem@primary:5432/mindmem",
        "replicas": [
            "postgresql://mindmem@replica-1:5432/mindmem",
            "postgresql://mindmem@replica-2:5432/mindmem"
        ]
    }
}
```

Read-heavy MCP tools (`recall`, `find_similar`, `hybrid_search`,
`prefetch`) route to replicas; writes always hit the primary. This
lands in v3.2.0 PR-6 of the BlockStore series (roadmap task #15).

---

## 7. Troubleshooting

### "conflicts" in the receipt

The target already holds these IDs with other content, for example
because another workspace uses the same schema. None of them was
replaced. Migrate into a schema of its own with `--schema mind_mem_v3`,
and set the same name in `block_store.schema`.

### Migration gets stuck halfway

Each block is written on its own, so the blocks before the crash are in
the target. Re-run: they are left as they are, and the rest is added.
The source Markdown corpus is never modified.

### Block count mismatch after migration

Check the migration receipt (`memory/migrations/<ts>-*.json`). A block
with no ID in the source is skipped (`source_block_count` is then larger
than `source_blocks_migratable`), and `conflict_ids` names the IDs that
the target held with other content. Fix them in the Markdown corpus and
re-run.

### "permission denied" creating extension

`CREATE EXTENSION vector` requires superuser or a pre-granted role.
Either grant `USAGE` on `pg_extension` to the `mindmem` role or run
the extension create as superuser before the migration.

### Ollama / embeddings not working post-migration

Embeddings are stored in the `embedding` vector column of the `blocks`
table. The migration fills it only when you ask for it. Run it again
with that option; it needs `pgvector` and Ollama:

```bash
mm migrate-store --from markdown --to postgres --execute --with-embeddings
```

---

## 8. Related docs

- `docs/storage-backends.md` — capability matrix per backend.
- `docs/v3.2.0-blockstore-routing-plan.md` — original design.
- `SPEC.md` §"Atomicity Rules" — cross-backend invariants.
- `docs/configuration.md` — full `block_store.*` config reference.
- `SECURITY.md` — credential handling for Postgres DSN (never check
  the password into version control; use env-var substitution).
