# Troubleshooting

Common issues and solutions for mind-mem.

## Installation Issues

### ImportError: No module named 'mind_mem'

**Cause:** MIND-Mem is not installed in editable mode.

**Fix:**
```bash
pip install -e ".[test]"
```

### sqlite3.OperationalError: no such module: fts5

**Cause:** Your Python's SQLite build does not include the FTS5 extension.

**Fix:** Install a newer Python build or use the system SQLite:
```bash
# Ubuntu/Debian
sudo apt-get install libsqlite3-dev
# Rebuild Python or use pyenv with system sqlite
```

## Runtime Issues

### Recall returns no results

**Possible causes:**
1. Workspace not initialized — run `init_workspace()`
2. No blocks in workspace — check `decisions/` and `tasks/` directories
3. Index is stale — run `reindex` MCP tool
4. Query too specific — try broader search terms

### FileLock timeout

**Cause:** Another process holds the workspace lock.

**Fix:** The lock file holds the number of the process that has the lock.

```bash
# Each lock file with the process number in it
find /path/to/workspace -name "*.lock" -exec grep -H . {} +
```

Let that process end, or stop it. mind-mem takes over the lock of a process
that is gone by itself. Do not delete a lock file while a mind-mem program
runs: two programs could then write at the same time.

### Memory usage grows over time

**Cause:** Large workspace with many blocks and no compaction.

**Fix:**
```bash
# Run compaction: it archives finished blocks and removes expired snapshots
python3 -m mind_mem.compaction /path/to/workspace
```

## MCP Server Issues

### MCP tools not responding

**Possible causes:**
1. Server not running — check process list
2. Wrong workspace path in config
3. Port conflict

**Fix:**
```bash
# Restart MCP server
MIND_MEM_WORKSPACE=/path/to/workspace python3 mcp_server.py
```

### propose_update rejected

**Cause:** Proposal validation failed.

**Fix:** Check that:
- `block_type` is `decision` or `task`
- `rationale` has at least 8 characters that are no spaces, and at most 2000
- There are at most 16 tags, each of at most 64 characters
- `supersedes` stands only on a `decision` and names a block that is there

## Performance Issues

### Slow recall queries (>500ms)

**Possible causes:**
1. Large workspace (>10K blocks) without index
2. Stale FTS5 index
3. Missing vector index

**Fix:**
```bash
# Rebuild indexes
python3 -m mind_mem.sqlite_index build --full --workspace /path/to/workspace
```

### High disk usage

**Cause:** SQLite WAL files not checkpointed.

**Fix:**
```bash
# Force WAL checkpoint
python3 -c "
import sqlite3
conn = sqlite3.connect('/path/to/workspace/.mind-mem-index/recall.db')
conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
conn.close()
"
```

## CI/CD Issues

### Tests fail on Windows

**Common causes:**
1. Path separator differences — use `os.path.join()` not string concatenation
2. File locking differences — Windows locks files more aggressively
3. Temp directory cleanup — use `ignore_cleanup_errors=True`

### Tests fail on Python 3.14

**Cause:** Python 3.14 is a released version and a first-class CI row — it is
not forgiven. The known 3.14-specific failure is an `anyio`/`TestClient`
teardown segfault. 3.14 is in the `pyproject.toml` classifiers, and every 3.14
row must pass.

**Fix:** There is no `allow-failure` or `continue-on-error` carve-out to look
for — it was removed because a job that runs red while its run concludes
`success` is a red row reading as a pass. Reproduce with
`python3.14 -m pytest tests/ --ignore=tests/integration -m "not stress"` and fix
the failure, or open an issue; the matrix goes red until one of those happens.
