# Agent-facing ergonomics (`v4.agent_ergonomics`)

Off by default. One switch for the conveniences below; with it off, every
door answers exactly as before: `tools/list` does not list `build_context`, a
call to it answers as an unknown tool, and `operation_id` is not an accepted
argument.

```json
{
  "v4": {
    "agent_ergonomics": { "enabled": true }
  }
}
```

| Part | Door | What it does |
| --- | --- | --- |
| Tool hints | MCP `tools/list` | Every tool carries `readOnlyHint`, `destructiveHint`, `idempotentHint` and `openWorldHint`, derived from the ACL table: admin tools are destructive, write-gated user tools are neither read-only nor destructive, other user tools are read-only. |
| Retry-safe proposals | `propose_update`, `propose_slot_update`, `propose_edge` | An optional `operation_id`. A replay with the same id and payload returns the first answer and stages nothing; the same id with another payload is refused; a replay after the proposal was rejected or rolled back says so. The ids live in `memory/operation_ids.jsonl`. |
| Sighting counts | `propose_update` | A statement whose content hash equals an active, admitted block's statement stages nothing; `memory/sightings.json` counts it (`seen_count`, `last_seen_at`, `agents`) and the evidence chain records a `VERIFY` row with `verify_kind: sighting`. A proposal that names `supersedes` is never a sighting. Ranking is unchanged. |
| Review-after dates | `mm review` | A block whose `ReviewAfter: YYYY-MM-DD` has passed is listed under the queue as "re-verify" (`reverify` in `--json`). Tasks without the field default to 30 days after their `Date:`; decisions get none. Recall rank is unchanged. |
| Memory URIs | MCP `build_context`, recall rows | `memory://block/<id>`, `memory://entity/<name>` and `memory://topic/<tag>`. `build_context(uri, depth, limit)` returns the admitted blocks around the root (graph edges both ways and `memory://` links in bodies, depth at most 3, limit at most 50), each with its hop, link and evidence hash, and records the bundle as one served-set row, named under `served`. Recall rows gain a `uri`. |
| Inline relations | `mm inline [--vault DIR]` | Reads `- relation [[Target]]` lines in block bodies or vault notes and stages each known relation through `propose_edge`; unknown relations are reported, not staged. |
| Terminal browser | `mm tui [--once]` | A read-only view of blocks, proposals, contradictions and the evidence chain. |
| Team sync | `mm sync export` / `mm sync import [--dir DIR]` | Append-only, content-addressed chunk files a team can keep in git; an import stages proposals and never writes a block. |
| Markdown view | `mm export --markdown DIR` | A read-only Markdown copy of the admitted corpus. |

Every reader goes through the same admission decision as `recall`: a
quarantined or pending block never appears in a context bundle, a view, a
sync chunk, a sighting or the re-verify list.
