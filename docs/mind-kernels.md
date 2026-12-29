# MIND Kernels

## Overview

This page describes INI-style pipeline configuration files with the `.mind`
extension. Workspace overrides live in `mind/`. The repository also contains
MIND compiler sources with the same extension; see the
[source and native migration inventory](../mind/README.md). Those compiler
sources are separate from the configuration format described here.

## Kernel Format

Configuration files use INI-style sections and key/value assignments:

```ini
# recall.mind — customize BM25F scoring
[bm25]
k1 = 1.5
b = 0.8

[fields]
Statement = 4.0
Tags = 2.5
Context = 1.0
```

```ini
# cognitive.mind — customize the boosts
[scoring]
entity_boost_per_hit = 0.3
priority_boost = 1.5
```

## Available Kernels

### recall.mind
Controls the BM25F scoring pipeline. A `[fields]` section replaces the whole
list of field weights: name each field that a search must see.

| Section | Key | Type | Default | Description |
|---------|-----|------|---------|-------------|
| bm25 | k1 | float | 1.2 | Term frequency saturation |
| bm25 | b | float | 0.75 | Length normalization |
| fields | Statement | float | 3.0 | Statement weight |
| fields | Tags | float | 0.8 | Tags weight |
| fields | Context | float | 0.5 | Context weight |

### cognitive.mind
Controls the boosts, in its `[scoring]` section. The default is the value with no file.

| Section | Key | Type | Default | Description |
|---------|-----|------|---------|-------------|
| scoring | entity_boost_per_hit | float | 0.15 | Boost for each entity match |
| scoring | priority_boost | float | 1.1 | Multiplier for P0 and P1 blocks |

## MCP Tools

- `list_mind_kernels` — List available kernels
- `get_mind_kernel` — Read kernel source

## Creating Custom Kernels

1. Create `mind/` in your workspace
2. Add a `.mind` file with the kernel name
3. Use INI-style sections and keys as documented
4. Restart the MCP server to load changes
