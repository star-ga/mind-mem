# MIND-Mem — governance implementation and boundaries

MIND-Mem provides governed memory and retrieval for the MIND ecosystem. This
document maps the five governance layers to current local implementations.
The [roadmap](../ROADMAP.md) owns completion status; the
[retrieval receipt contract](specs/retrieval-receipt-contract.md) defines the
remaining CVS, MIND Witness and canonical 512 lineage work.

## Layer summary

| Layer | What it enforces | Primary source | Verified by |
|---|---|---|---|
| **L1 architectural** | Declared architecture rules and fixture/source checks | `.arch-mind/rules.mind`, `.arch-mind/rescan.py` | `tests/test_arch_mind_rules_gate.py`, `tests/test_arch_mind_fixture_provenance.py` |
| **L2 training-time** | Checkpoint audit, publisher allowlist, training/evaluation provenance | `src/mind_mem/model_audit.py`, `src/mind_mem/model_provenance.py` | `tests/test_model_provenance.py`; training-readiness reports remain separate from model evaluation |
| **L3 request-time** | Authentication, tool scope, namespace admission and rate limits | `src/mind_mem/mcp/infra/`, `src/mind_mem/api/auth.py`, `src/mind_mem/namespaces.py` | Authentication, request-snapshot and namespace controls |
| **L4 memory operations** | Admitted reads, governed writes, contradiction/drift analysis and evidence | `src/mind_mem/admissibility.py`, `src/mind_mem/governance_gate.py`, `src/mind_mem/served_ledger.py` | Admission, proposal/apply, lifecycle and served-receipt controls |
| **L5 continuous** | Required CI and release preflight | `.github/workflows/ci.yml`, `.github/workflows/release.yml` | OS/Python matrix, documentation/identity gates and exact-commit release checks |

## L1 — Architectural

`.arch-mind/rules.mind` declares nine `[arch_rule]` constraints. The pytest
gate checks committed fixtures, pinned thresholds and source import edges.
Fixture regeneration uses a Git archive of the selected commit so nested
worktrees do not become part of the measured product. Historical scans are
retained separately; a prior passing fixture is not proof of a changed tree.

## L2 — Training-time

MIND-Mem ships a local fine-tuned model (`star-ga/mind-mem-4b`, Qwen3.5-4B base). L2 governance covers:

- **Checkpoint audit.** `model_provenance.py` implements a declared-upstream
  publisher allowlist used by the model audit. An allowed publisher name does
  not independently prove the weights' origin or training quality.
- **Training evidence.** The setup and training recipe document the current
  model and planned refresh. The published checkpoint was trained against an
  earlier tool surface. Runtime additions and development-data coverage do not
  establish competence on those additions or an uncontaminated evaluation.
- **Release separation.** A package release, model-weight release and training
  run are separate events. No training replay or bit-identical weight
  reproduction is inferred from a package CI result.

## L3 — Inference-time

MIND-Mem exposes MCP and optional REST/gRPC transports. The MCP serving boundary
provides:

1. **Authentication and scope.** HTTP bearer authentication supplies a verified
   subject and tool scope. One request snapshot binds namespace identity;
   missing or inconsistent authentication context cannot become a broad read.
   Local stdio scope is a separate deployment setting. A stdio session is
   unbound: it has no token and no bound principal. The stdio peer is the
   process that started the server, under the same OS account, so the
   namespace ACL is not a boundary against it, and stdio gives no isolation
   between sessions or agents. Per-agent isolation needs an authenticated
   HTTP principal. Anonymous MCP HTTP (`--allow-unauthenticated-localhost`,
   no token) is not unbound like stdio, because any local process can
   connect to a loopback socket: while a namespace ACL is configured (or the
   ACL file is invalid) every tool call and resource read is refused and the
   server logs `anonymous_local_reads_refused_under_namespace_acl` once at
   start. With no ACL it keeps the unbound reach below. When a namespace ACL is configured, the stdio server logs
   `stdio_session_unbound_under_namespace_acl` once at start. The reach of an
   unbound session is measured, not "workspace-wide": on a workspace with
   declared ACL agents and canaries in the root corpus, `shared`, `agents/*`
   and one declared custom namespace, the user-scope tools and resources
   (user scope is the stdio default) with the default arguments of the
   registry sweep reach these namespace classes, and no other user-scope
   surface reaches any (pinned by `tests/test_stdio_unbound_reach.py`). The
   `by id` rows sweep every id-like parameter of every user-scope tool
   (`entity`, a name ending in `_id` or `_ids`) and the `get_block`
   namespace selector with one probe of each class (a block id, an entity
   or a task id; for the selector, the namespace of that class with its
   block id). A row gives the classes in the answer to the probe of each
   class; lineage and traversal answer with the neighbours of the id. A
   `(tool, parameter)` pair with no row answers with no class; in
   particular `get_block` with the namespace `agents/bob` returns nothing:

   | Namespace classes reached | Tools and resources |
   |---|---|
   | root | `audit_model_tool`, `category_summary`, `lint`, `mind-mem://contradictions`, `mind-mem://decisions`, `mind-mem://tasks`, `pipeline_status`, `resume_brief`, `similar_trajectories` |
   | root, custom | `agent_inject`, `chat_with_memory`, `compile_truth_walkthrough`, `hybrid_search`, `mind-mem://recall/frost%20telemetry%20rollout`, `pack_recall_budget`, `prefetch`, `recall`, `recall_with_axis`, `recall_with_guardrails`, `recall_with_persona` |
   | root, shared | `list_edge_proposals` |
   | root, shared, agents | `list_evidence`, `memory_health`, `stale_blocks` |
   | shared | `mind-mem://ledger` |
   | by id | `block_lineage(block_id)`: root -> shared, agents; shared -> root, shared, agents; agents -> root, shared |
   | by id | `compiled_truth(entity_id)`: root -> root |
   | by id | `compiled_truth_load(entity_id)`: root -> root |
   | by id | `get_block(block_id)`: root -> root |
   | by id | `get_block(namespace)`: root -> root; shared -> shared; custom -> custom |
   | by id | `graph(entity)`: root -> root; shared -> shared; agents -> agents; custom -> custom |
   | by id | `graph_query(entity)`: root -> root; shared -> shared; agents -> agents; custom -> custom |
   | by id | `memory_evolution(block_id)`: root -> shared; shared -> root, shared |
   | by id | `outcome_stats(task_id)`: root -> root; shared -> shared |
   | by id | `recall(block_id)`: root -> root, custom; shared -> root, custom; agents -> root, custom; custom -> root, custom |
   | by id | `traverse_graph(block_id)`: root -> shared, agents; shared -> root, shared, agents; agents -> root, shared |

   An identity that cannot be resolved is refused, never read as unbound.
2. **Rate limits.** Client identifiers can key rate limits but do not grant
   namespace identity. Namespace access follows the workspace's explicit ACL.
3. **Tool dispatch.** 107 MCP tools have typed schemas and capability checks.
4. **Evidence scope.** Observability logs describe calls. Governed-write and
   serving receipts have their own explicit contracts; a logged invocation is
   not proof of successful execution or semantic correctness.

## L4 — Retrieval-time

1. **Read admission.** Serving paths apply source lifecycle, release and
   namespace rules before returning content. Index metadata is not a substitute
   for canonical source admission. Complete surface review remains tracked in M5.
2. **Analysis.** Contradiction and drift detectors are explicit mechanisms;
   their existence does not mean every request executes a scan or that every
   semantic contradiction is detectable. Chat and graph answers expose
   `semantic_verification: "not_established"`; callers requiring entailment
   verification receive an explicit abstention before generation.
3. **Governed changes.** `propose_update` stages a signal. Proposal approval and
   application are separate governed operations. Required-provenance profiles
   validate attribution without inventing missing legacy fields.
4. **Serving evidence.** Recall attestations and the append-only served ledger
   bind the declared local retrieval result and request coordinates. A recorder
   failure is reported as unproven. Local consistency does not establish an
   independent witness, portable occurrence identity or semantic entailment.
5. **Encryption.** The default block-file format uses a PBKDF2-derived
   HMAC-SHA256 keystream with encrypt-then-MAC. Opt-in `v4.tenant_kms` uses
   AES-256-GCM when its key and optional crypto dependency are configured.
   Existing files require explicit re-encryption to migrate. The local
   FTS5/sqlite-vec recall index is not encrypted. A build puts no text of a
   sealed file into it, but text from before the file was sealed can stay:

   - Full-text index (`.mind-mem-index/recall.db`):
     `python3 -m mind_mem.sqlite_index build --full --workspace <workspace>`
     clears it.
   - Vector index: a build does not always clear it, and never when every
     block file is sealed. Delete `.mind-mem-index/vec_meta*.json` and
     `.mind-mem-vectors/index.json`, then run
     `python3 -m mind_mem.recall_vector --index --workspace <workspace>`.
   - With the `sqlite_vec` provider, the ids of the blocks and their embedding
     numbers stay in `recall.db` after the delete and the new build. To remove
     them, stop every mind-mem process, delete `recall.db`, `recall.db-wal`,
     `recall.db-shm` and `vec_meta*.json` in `.mind-mem-index/`, then run both
     builds above. The retrieval history in `recall.db` goes too.

   Block-file encryption does not encrypt every copy of retrieved content.

### Proposal field screening

`propose_update` requires the caller's rationale for both `decision` and `task`
proposals. At least eight non-whitespace characters are required; omitted,
blank and whitespace-padded short reasons are refused before content screening
or proposal writes. The server does not invent a rationale. Clients that
previously omitted the reason on task proposals must now supply it.

The supplied reason is preserved as `Rationale` in the staged signal. When
redaction is enabled, screening covers the statement, rationale,
tags, confidence and supplied provenance fields before any redaction audit
metadata is recorded. A `reject` policy refuses matching content before the
proposal is written. A `redact` policy may rewrite content fields, including
purpose, but refuses a proposal if rewriting would change an identity or
provenance class. `off` and `flag` retain their non-rewriting behavior.

The doors that store text without a proposal (messages, the inbox, `mm
ingest-serve`, imports, truth page evidence, entity observations, tool output)
apply the same policy before they store anything; see
[Redaction Detectors](configuration.md#redaction-detectors-v4redaction).

The signal still requires the ordinary governed approval process; retaining
its rationale does not approve it.

### Separation of duties

The identity that proposed a change cannot approve it. Every staging store has
one writer that records the principal the transport authenticated, or the
unattributed identity: `ProposedBy` on proposal files and relation signals,
`metadata.proposer` on edge and entity-merge proposals, `proposed_by` on v4
self-edits. The stamp is fixed at staging: every later change of a proposal file
passes one rewrite that refuses a line break in any value and any change to
`ProposedBy`, and a proposal with a second `ProposedBy` value is refused at every
door. A bound caller cannot
declare a different `actor_id`. `approve_apply`, `approve_edge`,
`approve_entity_merge`, `approve_relation_signals` and `approve_edit` refuse an approver equal to
that recorded proposer before any write, and the store-level approve functions
refuse it by themselves. Inside a transport tool call the approver is the bound
identity only. An approval needs a named approver: a blank approver (an
unauthenticated caller over stdio MCP, unauthenticated gRPC, or the loopback
opt-in of REST and MCP HTTP) is refused for every record, so these transports
approve nothing; use `mm review` or a transport that authenticates the caller.
One credential is one identity on every transport: `MIND_MEM_ADMIN_TOKEN` is
`mind-mem-admin`, and `MIND_MEM_TOKEN` and each token of `MIND_MEM_TOKENS` is
`mind-mem-user`, on MCP HTTP, REST, gRPC and the stdlib HTTP transport, and the older names `admin` and `user` are the same
identity. An API key is one party with the credential that created or rotated
it over REST, with every issuer of that credential, and with the other keys that
it issued: none of them approves what another proposed. A key from before the
issuer was recorded counts as issued by the admin token. A key that the operator
issues in a shell (`python3 -m mind_mem.api.issue_key`) has no issuer and is a
party of its own. The staging step writes the credentials behind the key of the
proposer beside the stamp: `ProposerParty`, `metadata.proposer_party` and
`proposer_party`. Every server compares the approver with that record, so the
rule holds on a server that does not set `MIND_MEM_API_KEY_DB`. A server that
sets it adds the issuers of the approver from the key store. A proposal that a
key staged before this version has no such record: approve it on the REST server
that holds the key store, or with `mm review`. An OIDC principal is the `sub` claim; a token without one is
refused. A record with no stamp (legacy or hand-written) is approved only
through an operator door that the code grants by name: `mm review`, the apply
CLI and `mm graph-backfill --approve`, which approve as the local operator. The
rule separates each transport principal from every other principal and from the
operator door; a person or agent with a shell in the workspace can write the
corpus files directly and is outside the rule.

Who may not approve a proposal may not roll it back. The rollback asks the same
question with the same function at every door: MCP, REST, gRPC, `staged_change`
and the command line. A caller with no name is refused, and so are the one that
proposed it and another name of the same credential. A proposal with no
`ProposedBy`, or one that is no longer on file, takes the operator door. The
operator rolls back in the workspace folder with
`python3 -m mind_mem.apply_engine --rollback <receipt>`. The audit record names
the caller as `rolled_back_by`. The undo of an apply that failed or was killed
has no caller and asks nobody.

## L5 — Continuous

- **CI** on main pushes and pull requests — full pytest matrix (17,075 test functions across the suite; counted from source, so the number is the tree's and not one machine's).
- **Release preflight** requires matching versions, mainline ancestry, passing
  CI for the exact commit, an unused package version, tests, current public
  documentation and readable code-scanning results before publishing.
- **PyPI publication** uses OIDC trusted publishing. Existing released tags and
  withdrawn versions remain immutable.
- **Benchmarks** need their own frozen workloads and source/hardware evidence.
  The release workflow does not establish a new model-quality result or a
  LoCoMo benchmark for every release. Planned long-running and cross-deployment
  studies remain separate roadmap items.

### Release order for the public card

1. Before the tag, update the scope date in `train/HF_MODEL_CARD_v4.md`.
   Use the release version in both the package name and the package link.
2. Run `python scripts/check_docs_alignment.py --check-live` for gate (f).
   The public card can name an earlier release in both fields. Only its scope date can also differ.
   The gate still checks the public counts. A failed fetch or any other content change blocks publication.
3. Publish the package after all gates pass.
4. Publish the repository card verbatim. Verify that the public copy matches it, including the date and both versions.

## Cross-repo discipline

The adopted boundary is: agents agree terms, the policy project evaluates admissibility,
MIND-Mem serves within the admitted scope, and independent CVS records evidence
through an explicit adapter. Settlement is separate. MIND Witness is the
MIND-specific CVS adapter, not proof that MIND independently witnessed itself.

The canonical 512 commitment, the policy project implementation commitment and MIND
language-spec identity identify different objects. Current local spec binding
must not be described as cryptographic canonical lineage until the producer
commitment and runtime consumer tests required by RE.5 exist. The receipt
contract and roadmap track those dependencies explicitly.


### Ledger preservation during backup and restore

Backups and snapshots exclude the audit, evidence, served-run and hash-chain
ledgers, including registered sidecars. Restore checks both the member name
and its existing filesystem destination: alternate separators, interior dot
segments, symlinks and hardlinks cannot turn a ledger into ordinary corpus data.
Ordinary files and non-ledger hardlinks remain restorable.

Legacy directory staging preserves every registered ledger filename, including
sidecars that share an inode. A failed ledger file check aborts staging instead
of silently omitting that ledger. These checks protect the destinations observed
at validation time; they do not establish immunity to a separate process racing
to replace a path between validation and the write.
