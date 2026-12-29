# Block Format

## Overview

MIND-Mem stores information as structured blocks in markdown files. Each block represents a discrete unit of knowledge.

## Block Structure

```markdown
[D-20260224-001]
Date: 2026-02-24
Status: active
Scope: global
Statement: The main content of this block
Rationale: Why it was decided
Supersedes: none
Tags: tag1, tag2
Sources:
- design-review
```

## Multi-line Values

Each later line of a value or list item is stored as two spaces, a backslash, a bar and then the exact text (`  \|text`), so it reads back byte for byte and is never taken as a field, an item, a header or a separator.

## Required Fields

| Field | Description |
|-------|-------------|
| ID | Unique identifier in brackets (e.g., `[D-20260224-001]`) |
| Decision | Date, Status, Scope, Statement, Rationale, Supersedes, Tags, Sources |
| Task | Date, Title, Status, Priority, Project, Due, Owner, Context, Next, Dependencies, Sources, History |

## Field Values

`Speaker` and `References` are optional. The others are required where the
table above names them.

| Field | Description |
|-------|-------------|
| Tags | Comma-separated labels |
| Date | Creation or decision date (YYYY-MM-DD) |
| Status | Decision: `active`, `superseded`, `revoked`. Task: `todo`, `doing`, `blocked`, `done`, `canceled` |
| Priority | Task: `P0`, `P1`, `P2`, `P3` |
| Speaker | Who created this block |
| References | Comma-separated block IDs |
| Supersedes | Decision: block ID this replaces, or `none` |

## Block Types

- **Decision** — A decision or constraint
- **Task** — A tracked task or action item
- **Entity** — A person, project, or tool
- **Memory** — A daily log or observation
- **Signal** — An intelligence signal
- **Summary** — A category summary

## File Organization

Blocks are organized by type in the workspace:

```
workspace/
  decisions/    → Decision blocks
  tasks/        → Task blocks
  entities/     → Entity blocks
  memory/       → Memory/log blocks
  intelligence/ → Signal blocks
  summaries/    → Summary blocks
```

## ID Conventions

- The prefix names the file: `D-` decisions, `T-` tasks, `PRJ-`, `PER-`, `TOOL-` and `INC-` entities, `SIG-` signals
- Decisions and tasks follow with the date and a number of three digits (e.g., `D-20260224-001`)
- IDs must be unique across the entire workspace
