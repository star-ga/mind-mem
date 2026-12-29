# Companion Tools

> Naming (2026-11-10): the policy project extensions E1–E6 were numbered I10–I15 (E*n* is the former I(*n*+9)); the code and wire ids stay 10 to 15. 512 defines seven canonical conditions. I1–I9 are the policy project's implementation of them. Extensions are the policy project's own and are not part of 512.

External tools that solve adjacent memory/inference problems
mind-mem deliberately does not solve. Documented here so users see
them as **complements**, not competitors. mind-mem **does not depend
on any of these** — license, scope, and substrate-of-record concerns
make co-existence the right pattern.

## The model project — pure-MIND deterministic inference (STARGA)

The model project is STARGA's
local, governed, **deterministic** inference server written in pure
MIND. It exposes OpenAI-compatible endpoints
(`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`)
plus a first-party RFN (Resonance Field Network) classifier endpoint
(`/v1/rfn/classify`). The model project is a commercial STARGA product; its source is not
public. Customers get it from STARGA directly (contact info@star.ga).

mind-mem treats the model project as a first-class LLM backend (alongside
Ollama and vLLM). Set `backend: "mindllm"` in `mind-mem.json` or
one of its two other spellings (a hyphen or an underscore after `mind`), in
the `extraction` section with `enabled: true`; mind-mem will
talk to `http://localhost:8080/v1` by default (override with
`MIND_MEM_MINDLLM_URL`).

**Why pick the model project over Ollama/vLLM for mind-mem workloads:**

| Property                                    | Ollama / vLLM       | The model project             |
| ------------------------------------------- | ------------------- | ------------------- |
| Bit-identical output, same GPU              | no                  | **yes** (Q16.16 evidence path + deterministic-reduction kernels) |
| Per-token cryptographic evidence chain      | no                  | **yes** |
| Compiled governance constraints (E2–E6)   | no                  | **yes** (via the policy project) |
| Mid-request detection of silent reconfig    | no                  | **yes** (HOLD→RESUME) |
| Raw tokens/sec advantage vs vLLM            | —                   | **±10%** at best |

mind-mem's `mind-mem-4b` retrieval-helper model runs equally on
Ollama or the model project at the protocol layer; the deterministic +
evidence-chain guarantees that the model project adds are what differentiate
audit-grade deployments from best-effort ones.

**Quick start (mind-mem ↔ the model project):**

```bash
# 1. Run the model project on port 8080 (commercial; STARGA provides the build and
#    its own start-up instructions to customers, contact info@star.ga).

# 2. Point mind-mem at it: in mind-mem.json, in the section "extraction",
#    set "enabled" to true and "backend" to the value named above.
# (optional override) export MIND_MEM_MINDLLM_URL=http://localhost:8080/v1

# 3. Verify reachability (`mm doctor` does not ask a model server).
curl http://localhost:8080/v1/models
```

mind-mem's existing `auto`-discovery order also probes the model project at
`localhost:8080` before vLLM at `localhost:8000`, so deployments
that already run the model project are picked up with zero config.

## GitNexus — code knowledge-graph indexer (third-party, MCP)

[`abhigyanpatwari/GitNexus`](https://github.com/abhigyanpatwari/GitNexus)
is a code knowledge-graph indexer exposed as an MCP server. It
parses repo structure (call graphs, dependencies, clusters) and
serves architectural-awareness tools to coding agents.

**What it solves vs what mind-mem solves:**

| Question                                    | Tool                 |
| ------------------------------------------- | -------------------- |
| "what does the code do at this point in time" | **GitNexus** |
| "what did we decide and why, over time"    | **mind-mem** |

The two are orthogonal — code structure today vs governed decision
history. License: **PolyForm Noncommercial**, incompatible with
mind-mem's Apache-2.0 as a programmatic dependency.

**Recommendation:** install GitNexus as a separate MCP server
alongside mind-mem. Both end up in your Claude Code / Cursor /
Windsurf / Zed MCP lists — no integration code required.

```bash
# GitNexus install (per its own README — typical pattern):
git clone https://github.com/abhigyanpatwari/GitNexus
# follow upstream install + MCP-registration instructions

# mind-mem install (Apache-2.0, this repo):
pip install "mind-mem[all]"
mm install-all  # auto-wires MCP for Claude Code, Cursor, Windsurf, ...
```

Both tools then appear in your MCP client's tool list and answer
their respective question domains side-by-side.

---

## Out of scope here

This document only covers tools mind-mem can be configured to
**talk to** (the model project as a backend) or that share a **deployment
pattern** (GitNexus as a sibling MCP server). For mind-mem's
internal architecture — block schema, recall pipeline, governance
engine, federation — see `ARCHITECTURE.md` and `ROADMAP.md`.
