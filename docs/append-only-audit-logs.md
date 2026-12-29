# Append-Only Audit Logs — Operator Runbook

> Closes audit item **T-007** (roadmap v4.0.15, deferred from the
> 2026-04-28 STRIDE audit pass). The mind-mem audit chain already
> detects tampering via hash-chain verification; this runbook adds the
> OS-level append-only attribute to the JSON-lines audit files. On Linux
> only root can take it off. On macOS the owner of the file can too: there
> it stops accidents, and the hash chain stays the check. The database
> `memory/hash_chain_v2.db` and the `*.head` files beside the ledgers are
> written in place and can't have the attribute: `mind-mem-verify` checks
> them.

## What gets append-only

mind-mem writes six forensic audit trails as JSON-lines files:

| File                                 | Purpose                                  | Added in |
|--------------------------------------|------------------------------------------|----------|
| `memory/deleted_blocks.jsonl`        | `delete_memory_item` deletion receipts   | v3.0.x   |
| `memory/deleted_blocks_left.jsonl`   | One line for each delete whose block left its file | v5.0.8 |
| `memory/decrypted_files.jsonl`       | `decrypt_file` admin-tool forensic trail | v4.0.15  |
| `memory/evidence_chain.jsonl` (chained) | Hash-chained evidence of each governed write | v2.0.0 |
| `.mind-mem-audit/chain.jsonl` (chained) | Hash-chained field-level audit entries   | v1.9.0   |
| `.mind-mem-ledger/served.jsonl` (chained) | Hash-chained record of what recall served | v5.0.0  |

All six follow the same append-only pattern: `O_APPEND` writes,
no in-place edits, JSON-per-line so partial-write resumption is
trivial. Applying the OS attribute is the **second** layer of
defence (hash chain is the first).

## Linux — `chattr +a`

```bash
# As root, after the workspace is initialised (the file must exist
# before the attribute is set; mind-mem touches each file on first
# write):
sudo chattr +a /path/to/workspace/memory/deleted_blocks.jsonl
sudo chattr +a /path/to/workspace/memory/deleted_blocks_left.jsonl
sudo chattr +a /path/to/workspace/memory/decrypted_files.jsonl
sudo chattr +a /path/to/workspace/memory/evidence_chain.jsonl
sudo chattr +a /path/to/workspace/.mind-mem-audit/chain.jsonl
sudo chattr +a /path/to/workspace/.mind-mem-ledger/served.jsonl
```

After this:

* `O_APPEND` writes from mind-mem keep working.
* Any process attempting an in-place rewrite (truncate, seek + write,
  open with `O_WRONLY` without `O_APPEND`) gets `EPERM` — even root.
* `unlink()` fails with `EPERM`. The file can only be removed after
  the operator does `chattr -a`.

**Filesystem requirements:** ext2/3/4, btrfs, xfs (with chattr
support). Network filesystems (NFS, SMB) and tmpfs typically do not
honor `+a` — for those, terminate the chain at a host-local volume
mount.

**Verify:**

```bash
lsattr /path/to/workspace/memory/decrypted_files.jsonl
# Should show ``-----a-------e------- /path/...`` (the ``a`` flag).
```

## macOS — `chflags uappnd`

```bash
# User-level immutable + append-only flag (USR_APPEND). Survives
# normal writes via O_APPEND; blocks every other mutation including
# unlink unless the operator clears the flag.
sudo chflags uappnd /path/to/workspace/memory/deleted_blocks.jsonl
sudo chflags uappnd /path/to/workspace/memory/deleted_blocks_left.jsonl
sudo chflags uappnd /path/to/workspace/memory/decrypted_files.jsonl
sudo chflags uappnd /path/to/workspace/memory/evidence_chain.jsonl
sudo chflags uappnd /path/to/workspace/.mind-mem-audit/chain.jsonl
sudo chflags uappnd /path/to/workspace/.mind-mem-ledger/served.jsonl
```

To verify: `ls -lO /path/to/workspace/memory/ /path/to/workspace/.mind-mem-audit/ /path/to/workspace/.mind-mem-ledger/`
— the `uappnd` flag appears in the output.

**System Integrity Protection note:** SIP-protected paths are not
required; user-volume application of `uappnd` is sufficient and
honored by all standard `open(2)` calls.

## Windows

Windows lacks a direct equivalent. Two options:

1. **NTFS ACLs:** grant `FILE_APPEND_DATA` only, deny `FILE_WRITE_DATA`
   on the audit files. `mind-mem` opens with `O_APPEND` which maps to
   `FILE_APPEND_DATA`; the deny on `FILE_WRITE_DATA` blocks every
   other mutation. Requires `icacls /grant` + `/deny` setup as
   Administrator.

2. **Forward to a WORM store:** redirect the audit JSONL files to a
   Windows-side WORM volume (e.g., a write-once SMB share, an
   Object Lock S3-compatible target via `rclone mount`, or a
   commercial WORM file system). This is the recommended pattern
   for compliance deployments.

`icacls` example (Administrator PowerShell):

```powershell
$path = "C:\path\to\workspace\memory\decrypted_files.jsonl"
icacls $path /inheritance:r
icacls $path /grant:r "SYSTEM:(F)"
icacls $path /grant:r "mind-mem-service:(WD,AD)"   # write + append data
icacls $path /deny    "mind-mem-service:(WD)"      # deny in-place write
```

## When to apply

Apply **after** the workspace has been initialised and you have
verified the audit chain integrity at least once
(`mind-mem-verify /path/to/workspace`). Re-applying after a chain repair requires
`chattr -a` / `chflags nouappnd` first.

## Rotation / log-bomb concern

The audit files grow unbounded. For long-lived deployments,
**rotate** rather than truncate:

```bash
# Periodic (e.g. weekly cron) rotation.
sudo chattr -a /path/to/workspace/memory/decrypted_files.jsonl
mv /path/to/workspace/memory/decrypted_files.jsonl \
   /path/to/workspace/memory/decrypted_files.jsonl.$(date +%Y%m%d)
touch /path/to/workspace/memory/decrypted_files.jsonl
sudo chattr +a /path/to/workspace/memory/decrypted_files.jsonl
# Optionally re-apply +a to the rotated file so historical records
# are also tamper-evident:
sudo chattr +a /path/to/workspace/memory/decrypted_files.jsonl.$(date +%Y%m%d)
```

Truncating the live file is intentionally blocked; rotate-and-touch
is the supported path. Same pattern on macOS with `chflags`.

**Chain-continuity caveat (hash-chained ledger).** Rotate-and-touch
restarts the *live* hash-chained ledger from a fresh genesis: an empty
ledger seeds the next entry with `prev_hash = GENESIS` and `seq = 1`.
`verify_chain` walks from genesis over whatever file it is given, so it
validates each rotated segment **independently** — it does **not**
cryptographically bind a rotated segment to its successor. Consequently,
deletion of an *entire* rotated segment is not detectable by the hash
chain (the live chain still verifies clean); that gap is closed only by
the OS append-only attribute plus your retention of the rotated files.
Keep every rotated `*.YYYYMMDD` segment (and re-apply its `+a` /
`uappnd` flag) if you need the ledger to be tamper-evident end-to-end,
and verify each segment separately. Do not rotate these two:

- `memory/evidence_chain.jsonl`: the check that each block had an admitted
  write reads that file, and a new file reports the older blocks as never
  landed.
- `.mind-mem-ledger/served.jsonl`: its last hash is also in `served.head`
  beside it. After a rotation `mind-mem-verify` ends with exit code 8 ("the
  rows were removed"), and recall adds no new line.

## Verification suite

After applying, run:

```bash
mm doctor --verify-audit-immutability   # roadmap v4.1.0 — not yet shipped
```

Today (v4.0.15), verify manually:

```bash
# Linux: ``a`` flag should be present.
lsattr /path/to/workspace/memory/*.jsonl \
       /path/to/workspace/.mind-mem-audit/chain.jsonl \
       /path/to/workspace/.mind-mem-ledger/served.jsonl

# Try an in-place write — must fail with EPERM.
echo "tamper" > /path/to/workspace/memory/decrypted_files.jsonl
# bash: ...: Operation not permitted   ← correct behaviour
```

## Threat model alignment

On Linux this runbook closes the post-compromise tampering vector for the
JSON-lines files: a malicious process that gains the mind-mem service's UID
can write new audit records (via `O_APPEND`) but cannot erase or rewrite
historical ones, unless it is root. On macOS that process can clear the flag
first, and on both systems it can write to `memory/hash_chain_v2.db`: there
the hash chain is the check, not the attribute.
It does **not** stop the service itself from writing falsified
records into the chain; that's the hash-chain layer's job. The two
layers are independent.
