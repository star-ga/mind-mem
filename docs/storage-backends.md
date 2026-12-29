# Storage Backends

MIND-Mem supports three block storage backends. The default is `markdown`
(files on disk). Switching backends is a one-line change in `mind-mem.json`.

> **Multi-CLI / multi-host setups should use Postgres.** If you have more
> than one CLI (Claude Code + Codex + Gemini + Cursor + …) reading and
> writing the same workspace — even on a single machine — Postgres is
> the right backend. The Markdown backend's file-locking is per-process
> on a single host; concurrent CLIs can deadlock or silently lose
> writes. Postgres serialises writes at the row level and gives you
> `LISTEN/NOTIFY` for cross-process cache invalidation. See
> [`docs/storage-migration.md`](storage-migration.md) for the
> `mm migrate-store` flow.

---

## Backends at a Glance

| Backend | Best for | Requires |
| ------- | -------- | -------- |
| `markdown` (default) | Single-process, file-based workspaces; offline / air-gapped use | Nothing extra |
| `encrypted` | At-rest encryption for sensitive workspaces. Known limit of 5.0.8: no command seals an existing workspace, a plaintext file stays plaintext, and `propose_update` does not work on sealed files ([details](configuration.md#known-limits-of-the-encrypted-backend)) | `MIND_MEM_ENCRYPTION_PASSPHRASE` env var |
| `postgres` | **Multi-CLI on one host, multi-host shared workspaces, network-attached agents, large corpora (>10 MB), shared LISTEN/NOTIFY invalidation** | PostgreSQL 14+, `pip install "mind-mem[postgres]"` |

---

## Markdown Backend (default)

No configuration required. Blocks are stored in `.md` files under the
workspace corpus directories (`decisions/`, `tasks/`, `entities/`, etc.).
Snapshots are subdirectories under `intelligence/applied/`.

```json
{
  "block_store": {
    "backend": "markdown"
  }
}
```

---

## Postgres Backend

Stores all blocks in a PostgreSQL database. Suitable for:

- Multiple agent processes sharing a workspace across machines.
- Workspaces that outgrow filesystem performance.
- Teams that already run Postgres and want unified backup/restore via `pg_dump`.

### Quick start with Docker

```yaml
# docker-compose.yml
services:
  postgres:
    image: postgres:16
    environment:
      POSTGRES_USER: mind_mem
      POSTGRES_PASSWORD: secret
      POSTGRES_DB: mind_mem
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
volumes:
  pgdata:
```

```bash
docker compose up -d
pip install "mind-mem[postgres]"
```

### mind-mem.json configuration

```json
{
  "block_store": {
    "backend": "postgres",
    "dsn": "postgresql://mind_mem:secret@localhost:5432/mind_mem"
  }
}
```

The schema (`mind_mem` by default) and all tables are created automatically
on first use via idempotent `CREATE TABLE IF NOT EXISTS` migrations. No
manual `psql` steps are required.

### Schema

The adapter creates the following tables inside the configured schema
(default `mind_mem`):

| Table | Purpose |
| ----- | ------- |
| `blocks` | Live blocks (id, file_path, content, metadata JSONB, timestamps, active flag) |
| `snapshots` | Snapshot manifests (snap_id, created_at, manifest JSONB) |
| `snapshot_blocks` | Block content at snapshot time (snap_id, block_id, content, metadata) |
| `workspace_lock` | Distributed advisory lock record (lock_id, holder, acquired_at, expires_at) |
| `deleted_blocks` | Deletion journal: one row for each deleted block (content, time, admission) |
| `apply_undo` | What an apply changed, so that it can be undone (snap_id, block_id, the content before) |
| `schema_migrations` | The migrations that ran (version, applied_at, description) |

Indexes are created automatically: `blocks_fts` (GIN, the full-text index),
`blocks_file_path`, `blocks_active`, `blocks_active_file_path` and
`blocks_updated_at` on `blocks`, and one on `workspace_lock`. With the
`vector` extension the store also makes `blocks_embedding`, the HNSW index.

### Full-text search

`PostgresBlockStore.search()` uses `plainto_tsquery` over the `content`
column and the `Statement` metadata field. The GIN index for it,
`blocks_fts`, is made with the tables: no manual step is needed.

### Snapshots and cross-backend compatibility

A snapshot has an *identity* (`snap_id`) and, for a store that keeps bytes
on disk, a *location* (`snap_dir`). `snapshot()`, `restore()` and `diff()`
accept either, or both:

```python
store.snapshot(snap_id="nightly-20260904")        # no filesystem at all
store.snapshot("/srv/snaps/nightly-20260904")     # identity from the basename
store.snapshot("/srv/snaps/nightly-20260904",     # both — they must agree
               snap_id="nightly-20260904")
store.restore(snap_id="nightly-20260904")
```

On the Postgres backend the manifest of record lives in
`mind_mem.snapshots.manifest`, written in the same transaction as the
`snapshot_blocks` rows it describes — so a snapshot is complete in the
database, travels with a dump or a replica, and can be restored from any
host that can reach the DSN. This is what makes a snapshot possible on a
deployment whose API host shares no filesystem with the operator.

Passing `snap_dir` additionally *exports* `MANIFEST.json` to that
directory. The export is a copy of the record, never the record itself, and
the directory holds no block: only the Postgres store can restore such a
snapshot, and the Markdown store refuses it. An id-addressed snapshot writes
no file.

The stored manifest names what the snapshot covers, `"scope": "*"` for the
whole store or a list of files, and the number of its rows. `restore()`
removes only the later rows of that scope, puts the saved rows back and leaves
an unchanged row as it is. It is refused, and changes nothing, when:

- the snapshot never finished, or it does not hold the number of rows that it
  was taken with;
- the manifest names no scope. That is the case for a snapshot of the whole
  store by 5.0.6 or an older release, and for each snapshot of 5.0.3 and older,
  also one of a few files: they look the same. 5.0.4 to 5.0.6 wrote the files
  of a snapshot of some files, but not its number of rows. The error counts and
  names the rows that a rewind would remove. If you know that the snapshot is
  complete, mark it with the `UPDATE` statement of the error, and restore again;
- a saved record is now in a file outside of the scope;
- the snapshot is of some files, and a record that names no file was written
  after it: such a record can be the successor of one that would come back;
- a snapshot of files holds no row. The snapshot of an apply can be like this:
  undo an apply with `rollback_proposal`.

A rewind undoes every later write in its scope, also those of other sessions
and of other workspaces on the same schema. A row that comes back after it was
deleted has no embedding and a new `created_at`, and one that gets another text
back has no embedding: run the vector backfill.

A Markdown snapshot that never finished is refused too. One of an old release
that has no `MANIFEST.json`, or only a list of files, puts its files back and
removes no other file.

A `snap_id` may not contain a path separator, `.`, `..` or a control
character, and an explicit one must also be a legal path component on
Windows — it becomes a directory name the moment the snapshot is exported
or taken through a filesystem-backed store, which resolves a bare
`snap_id` under `intelligence/applied/`. A sharded cluster files each
shard under `<snap_id>-shard-NN`, because the shards do not share a
`snapshots` table.

### Read replicas and read-your-writes

With `block_store.replicas` set, `get_by_id`, `get_all`, `search`, `list_blocks`,
`diff` and `hybrid_search` are served by a replica, and every write goes to the
primary. A replica applies the log after the primary commits, so these reads are
not read-your-writes: a reader that runs right after a write can see an older copy
(or no copy of a new block) until the replica has replayed it.

A write door never depends on that copy. The read-after-write check of a door, the
digest a governed update or delete expects, and the holder of a taken id read the
primary (`get_by_id_primary`). A caller that must see its own write reads the
primary the same way, or reads the replica after it has replayed. The schema is
created by the primary only; a hot standby receives it by streaming.

### Connection pool

The adapter uses `psycopg_pool.ConnectionPool` with `min_size=1`,
`max_size=10`. All operations are thread-safe. Call `store.close()` or
use the store as a context manager to release connections gracefully.

```python
from mind_mem.block_store_postgres import PostgresBlockStore

with PostgresBlockStore(dsn="postgresql://localhost/mind_mem") as store:
    store.write_block({"_id": "D-20260419-001", "Statement": "Hello"})
    block = store.get_by_id("D-20260419-001")
```

### Error handling

All methods raise `mind_mem.block_store.BlockStoreError` on failure.
Connection errors are wrapped so callers need only catch one exception type.

```python
from mind_mem.block_store import BlockStoreError

try:
    store.write_block(block)
except BlockStoreError as exc:
    logging.error("storage failure: %s", exc)
```

### Testing

Set `MIND_MEM_TEST_PG_DSN` to a live Postgres DSN before running:

```bash
export MIND_MEM_TEST_PG_DSN="postgresql://postgres:test@localhost:5432/postgres"
pytest tests/test_postgres_block_store.py -v
```

The tests skip automatically when the environment variable is absent or
when psycopg is not installed.
