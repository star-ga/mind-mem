[Back to the CLI reference](../cli-reference.md)

## Core commands

### `mm recall <query>`

Search memory using BM25 and return ranked JSON results.

```
mm recall "authentication strategy" --limit 5 --active-only
```

| Flag | Default | Description |
|------|---------|-------------|
| `--limit N` | 10 | Maximum results |
| `--active-only` | off | Restrict to active blocks |
| `--kernel NAME` | off | Route through a v4 cognitive-kernel strategy instead of plain recall (5.0.1) |
| `--intended-use USE` | off | Print the hits plus an `abstention` verdict (`act` / `proceed_with_caution` / `do_not_act`) for `summary`, `answer` or `governed_write`; see [computed abstention](../computed-abstention.md) |

`--kernel` takes one of `default`, `surprise_weighted`, `lineage_first`,
`contradicts_first`, `graph_walk` and requires
`"v4": {"cognitive_kernel": {"enabled": true}}` in `mind-mem.json`. Omit it and
recall behaves exactly as before — no feature flag is even read. Kernel hits
pass the same admission gate as recall, so a quarantined block reached through
the lineage graph is withheld and counted under `withheld`.

Add `--receipt-envelope` when a machine consumer needs the existing serving
receipt on stdout:

```bash
mm recall "authentication strategy" --receipt-envelope
```

The opt-in JSON object has `result`, `ranked_recall_evidence`, and
`projection`. The evidence field carries the receipt already attached by the
serving path; it is `unproven` when that receipt is missing, degraded, or could
not be recorded. The projection reports `final_included_ids` and any dropped
IDs. It does not seal packed context or rendered agent text, and it makes no
additional claim for custom or vector execution. Without the flag, `mm recall`
continues to print its existing JSON list.

With `--intended-use USE` the output becomes an object — `query`, `count`,
`results`, `abstention`, `attestation` — instead of the bare list, and the verdict
is recorded against the run so `report_outcome` can score it. The default output is
unchanged, and the workspace-wide `recall.abstention.enabled` switch deliberately
does not apply here (a script parsing the list must never see its shape change by
configuration). The flag is exclusive with `--receipt-envelope` and `--kernel`.

```bash
mm recall "authentication strategy" --intended-use governed_write
```

### `mm abstention-eval --labelled FILE`

Run the falsification experiment for [computed abstention](../computed-abstention.md)
on this workspace: serve labelled present/absent queries through `mm recall`'s door
and report whether the separation statistic tells them apart.

```bash
mm abstention-eval --labelled queries.jsonl --intended-use answer
```

`queries.jsonl` holds one `{"query": "...", "present": true|false}` object per line.
The report carries the AUC, the per-class distribution, the rate at which the bands
would `act` on an absent answer, and a `verdict`: `separates`, `weak`, `no_signal`
or `insufficient`. Exit status is `0` normally, `3` for `no_signal` (so a script can
gate on it) and `2` for unreadable input. Flags: `--limit N` (10), `--intended-use
USE`, `--scoring-instant YYYY-MM-DD` (pin the recency layer for a reproducible run).
The run writes nothing to the served-set ledger.

### `mm context <query>`

Recall + token-budget-pack results into a context snippet (JSON).

```
mm context "deadline" --max-tokens 2000
```

`--receipt-envelope` preserves the existing packed JSON under `result` and
adds the ranked receipt plus the pack's included/dropped IDs. The ranked
receipt describes the recall set before token packing; the rendered context
projection remains explicitly unsealed.

### `mm inject <query>`

Render a context snippet in the format expected by a specific agent.

```
mm inject "auth decisions" --agent claude-code
```

`--receipt-envelope` emits the rendered text under `result.rendered_text` and
adds the ranked receipt and injection IDs. The rendered text is data for the
caller and is never presented as receipt-sealed. The default command remains
the existing agent-formatted text stream.

### `mm resume`

Print the resume brief for the active task frame: the goal, the plan steps, what
was tried, what is believed, what remains, and the recorded dead ends that
overlap this task.

```
mm resume                          # the active frame (highest live TF- id)
mm resume --frame TF-20260829-001  # a specific frame
mm resume --json
```

| Flag | Default | Description |
|------|---------|-------------|
| `--frame ID` | active | A specific `TF-...` frame id |
| `--json` | off | Emit the brief as JSON |

Exit code is `0` even when dead ends fire — a dead end is evidence, never a
prohibition, so it must not read as a failed command. A frame the parser refused
is **named**, not hidden behind `No active task frame.` Full guide:
[task-frames.md](../task-frames.md).

### `mm dead-ends`

List the dead-end registry as JSON. With no filter this is the whole registry in
block-id order; with any filter it is the deterministic overlap against that one
about-to-happen action, most conclusive first.

```
mm dead-ends
mm dead-ends --tool Bash --intent prove_floor
mm dead-ends --path "tools/**/*.py" --path "docs/floors.json"
```

| Flag | Default | Description |
|------|---------|-------------|
| `--tool T` | — | Tool the action would invoke |
| `--command C` | — | Command line the tool would run |
| `--intent I` | — | Intent class for the action |
| `--path P` | — | File the action would touch (repeatable) |

The payload always carries `total_matched` / `elided` and `rejected`, so a list
trimmed by `max_warnings` or shortened by a refused block says so.

### `mm review`

Batch-review the HITL proposal queue: pending proposals with their pre-apply
diff, provenance, governance-chain status and staleness flags inline, then
approve or reject many at once.

```
mm review                        # list the queue with health and blockers
mm review --show P-20260829-001  # full detail for one proposal
mm review -i                     # keyboard session: one keystroke per proposal
mm review --approve P-20260829-001,P-20260829-002
mm review --reject P-20260829-003 --reason "superseded upstream"
```

| Flag | Default | Description |
|------|---------|-------------|
| `--json` | off | Machine-readable output |
| `--limit N` | all | Show at most N proposals |
| `--show ID` | — | Full detail for one proposal |
| `-i`, `--interactive` | off | Keyboard session, then commit |
| `--approve IDS` | — | Comma-separated ids to approve |
| `--reject IDS` | — | Comma-separated ids to reject |
| `--reason TEXT` | — | Rationale for `--reject` (required, ≥ 8 chars) |

Exit codes: `0` all decisions succeeded, `1` at least one proposal failed,
`2` usage error.

Every approval routes through the governed `approve_apply` path and every
rejection through `reject_proposal`. Approving is admin-scope — export
`MIND_MEM_SCOPE=admin`; `mm review` reports the scope but never sets it.
Atomicity is per proposal: if one of thirty fails, the rest still run and the
failure is reported. **There is no auto-approve path at any risk level.**

Governance blockers (scope, `governance_mode`, backlog limit, apply rate limit)
are printed **before** the operator spends any decisions — ahead of the keyboard
session and ahead of a `--approve` batch, not only in the listing. The published
`proposals/minute` covers the whole invocation, deciding included, and prints
both spans (`over Xs of operator session, Ys applying`).

Full guide: [review.md](../review.md).

### `mm record-integrity`

Read-only survey of past record loss. It compares the audit trail (a write
scope that landed one id more than once) and, on backends that keep them, each
block's stored created and updated times, and lists the days and ids where a
record shows signs of having been replaced. It changes nothing.

```
mm record-integrity                  # survey the workspace in the current directory
mm record-integrity /path/to/ws --json
```

Exit codes: `0` nothing found, `1` candidates or pending writes found (a refused
write-ahead entry or an undo journal), `2` the workspace or store could not be read. A candidate is evidence, not proof: an approved status
change also rewrites a block.

### `mm status`

Print workspace status JSON (directory existence, config file, subdirectory checks).

### `mm usage`

Per-day token counts for the only mind-mem work that costs money: a call out
to a model (today the injected compressor behind recompaction, and the
optional extraction backend). Retrieval, indexing and the governance gate run
on your own machine and are not metered — there is no currency, no rate card
and no spending alerts, by design.

```
mm usage
mm usage --json
mm usage --daily-cap 200000   # exit 3 + a DAILY TOKEN CAP line on stderr once reached
mm usage --reset              # clear the workspace token ledger
```

| Flag | Default | Description |
|------|---------|-------------|
| `--daily-cap TOKENS` | config, else off | Report + exit `3` once today's counted tokens reach the ceiling |
| `--json` | off | Emit the report as JSON instead of a table |
| `--reset` | off | Clear the ledger |

**Nothing leaves the host.** The report reads a local JSON ledger
(`<workspace>/.mind-mem-index/usage.json`, pruned to the last 90 days); there
is no exporter, no socket, and no network egress on any path.

Counting is **opt-in by construction**: nothing meters itself. Wrap the
model callable you inject and the tokens land in the ledger — an unwrapped
call writes nothing and is byte-for-byte unchanged.

```python
from mind_mem import usage_meter
from mind_mem.recompaction import recompact_cluster

compressor = usage_meter.metered_compressor(my_compressor, workspace)
recompact_cluster(blocks, compressor=compressor)
```

The cap can also live in the workspace config, where the metered call itself
enforces it (raising `DailyTokenCapExceeded` *before* the model is called):

```json
{ "usage": { "daily_token_cap": 200000 } }
```

### `mm recompact BLOCK_ID`

Build a bounded, proposal-only recompaction over the selected block's active
similarity cluster. The cluster holds only blocks of the scope and the namespace of
that block. The default `echo` compressor is local and deterministic;
`--compressor ollama --model MODEL` is an explicit local-model opt-in. `--stage`
routes the result through `propose_update` but never approves or applies it.
Before staging, the command verifies the source IDs, source-file digests,
cluster digest, output digest, limits, and text controls. A changed or forged
payload is refused. Staged writes use only caller-supplied provenance flags
(`--actor-id`, `--actor-role`, `--session-id`, `--tool-id`, `--purpose`), and a
required workspace policy refuses when those fields are absent. Results carry
`semantic_verification: not_established`.

### `mm detect`

Auto-detect installed AI coding clients and print JSON.

### `mm install <agent>`

Configure MIND-Mem for a single named client.

### `mm install-all`

Auto-detect and configure every installed AI coding client.

### `mm self-update`

Check PyPI for a newer `mind-mem` release and upgrade the current install in
place, using the `pip` that owns the running interpreter. Stdlib-only, zero
coupling to recall/evidence/scoring code. All human-facing output goes to
**stderr**, prefixed `[self-update]`, so it never corrupts JSON/text a normal
`mm` command prints to stdout. Refuses to upgrade over an editable/dev
install (git checkout) — prints the `git pull + pip install -e .` path
instead.

```
mm self-update              # check + prompt before upgrading
mm self-update --yes        # upgrade without prompting
mm self-update --check      # report only, no upgrade; exit 10 if newer available
mm self-update --pre        # include pre-releases when checking/upgrading
```

| Flag | Default | Description |
|------|---------|-------------|
| `--check` | off | Report only; exit code `10` if an update is available, `0` if up to date |
| `--yes`, `-y` | off | Upgrade without prompting |
| `--pre` | off | Include pre-releases |

Disabled by default. Setting `auto_update.enabled: true` in `mind-mem.json`
turns on a lightweight, best-effort, interval-gated check (default 24h) that
runs on other `mm` invocations without blocking them.

---
