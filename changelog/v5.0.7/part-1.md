## [5.0.7] - 2026-12-27

This release repairs approvals, sealed files, file handling, the servers and the search filters. Read the
entries with **Action** before you update. The short list is in [To 5.0.7](../../docs/setup.md#to-507).

Do not rewind or restore a snapshot with 5.0.6 or older. On a PostgreSQL store the rewind of a snapshot that never
finished removed every row, and on a Markdown store it removed the files that the snapshot did not hold.

### Security

- Every prompt that the package builds from stored text now puts that text inside of
  the data frame, under the data note: the answer prompt of `chat_with_memory` (with
  its condenser notes, computed facts and graph edges), the recompaction compressor,
  both model rerankers, the chunk boundary and extraction prompts, and the
  observation compressor. Frame tags that a model copies into a compressed summary
  are removed. A prompt is longer by the note and the tags, so a model can answer
  differently than before.
- The data frame removes more spellings of its own end from stored text: characters
  that show as nothing, more look-alike and accented letters, a backslash for the
  slash, and an end with no last bracket. The aider format writes each block text as
  a YAML string that reads back unchanged, so a written escape cannot become a tag
  and a backslash no longer breaks the file.
- `mm inject` and `agent_inject` print a block's id, type and file name outside of the
  data frame only when each is a plain name (an id such as `D-20261122-001`, a path
  with no space) of at most two words. Any other value is served inside of the frame, with the text of the
  block, in all seven agent formats.
- CI jobs that hold a repository secret install nothing without a hash. The
  red-team audit installs from `requirements-red-team.txt`, and the pull request
  review installs from a lock file, in a step that sees no secret.
- **Action for hosts that share one Redis recall cache:** give them one key
  file (copy `~/.mind-mem/recall-cache.key`, or set
  `MIND_MEM_RECALL_CACHE_KEY_FILE`), or each one only hits its own entries.
  Every value in Redis now carries an HMAC over its cache key and text, and a
  value without a good one is a miss. The cache keys move from `v3` to `v4`, so
  the first recall after the update is computed again.
- **Action if an endpoint answers with a redirect:** the alert webhooks and every
  other request to a configured address (the model, embedding, rerank,
  decomposition and query expansion endpoints, and their probes) refuse a 301,
  302, 303, 307 or 308 answer. Before, the redirect was followed to an address
  that no rule had checked, with the request headers. Set the final URL in
  `mind-mem.json` or in the environment variable.
- **Action for operators of `mm http-serve` with a token:** start it with `MIND_MEM_HTTP_WHOLE_CORPUS=0`, and a
  token reads there what it reads on REST and MCP HTTP without an ACL file: the blocks of `shared`, not the
  corpus at the root of the workspace. `/query`, `/walkthrough` and `/memories` then name the bound in
  `read_scope`, and an `agent_id` of another agent gets a 403. Without the setting each token reads the whole
  workspace as before, and the server says so at its start. **From 5.0.8 on `0` is the default:** set `1` to
  keep the whole workspace (`tests/test_http_token_read_scope.py`).
- **Action for REST or MCP HTTP behind a reverse proxy on the same machine:** set `FORWARDED_ALLOW_IPS` to the
  address of the proxy. Without it `X-Forwarded-For` is not read any more, and all callers of the proxy share
  one limit per address on the routes without a token. Before, each local caller could name a new address per request.
- **Action for a page on another port that calls `mm http-serve`:** the server takes only its own `Origin`
  (`http://127.0.0.1:<port>` or `localhost`), as the other servers do. It took every page on port 80 of
  this machine and refused its own. Behind a proxy, let the proxy remove the `Origin` header.
- **Action if `v4.redaction` is on:** the policy now also holds at each door that stores text without a proposal
  (`mm send`, the inbox, `mm ingest-serve` before its log, `mm import`, truth page evidence, entity observations,
  `mm tool-run`, session summaries, the dream cycle), and it knows 14 more credential shapes, such as a value
  after `api_key=`, `DB_PASSWORD=` or `Bearer`. With `reject` such a text is refused with the names of the
  detectors. Name the wanted detectors in `v4.redaction.detectors` to keep a shorter list. The filter of captured
  text uses the same list of shapes.
- **Action for an API key with a reserved name** (`mind-mem-admin`, `admin`, ...), made before 5.0.6: no server
  accepts it, and it cannot be rotated. It read what the static token of that name may read. `mm doctor` lists such
  keys and says how to replace them.
- Requests without a good credential no longer use up the rate limit of the tokens behind the same address on
  `mm http-serve`. REST counts refused credentials by peer address and answers 429 past the limit.
- One query limit of 8192 characters at every door, `mm http-serve` included. A query with a lone surrogate gets
  a 400 there: it was answered without a row in the served ledger. A body with deep nesting, a very long integer,
  `NaN` or a number out of range gets a 400 with the reason, where the connection was closed or REST answered 500.
- What a command prints shows a stored control character as its escape (`\u001b`), so no stored text can clear
  the screen, set the title or write over a line. `mm tool-recall`, `mm compliance redact` and `screen` still give
  the exact text to a file or a pipe.
- Every MCP tool and resource says in its description that stored text in the reply is data, not instructions.
- `mic_inspect_tool` and `mic_convert_tool` read a mic@2 type table in linear time and take at most as many types
  as the binary form. Stored text with a long run of digits or spaces no longer slows `propose_update`, and a very
  long number beside a time word is compared where it raised an error.
- A sealed file that is replaced by plain text, by an older sealed copy or by another
  sealed file, or that is deleted, is a refusal at the next read, with the cause
  `sealed_files_changed`. The store took each of them, and after a plain text the next
  write went to the disk in the clear. A list with a MAC (`.mind-mem-sealed/list`) holds
  the digest of each sealed file and a counter, and a file that this version seals
  carries its path under its MAC. A link in the place of a sealed file, a list that is
  gone and a list that is older are refusals too: a small file in the home of the user
  keeps that the workspace has a list and the highest counter that was seen. A list that
  the passphrase did not make is a refusal, also an empty one, and a restore without
  `--force` does not end a refusal for a file that it leaves in its place. A text in a
  file that a stopped write left open is taken only when it is a text of that write. A
  workspace of an older release opens as before, and its list is made at the first
  start, or later when a file or a folder cannot be read or opened then. A compiled
  page and a dream-cycle report that are sealed stay sealed when they are written
  again. **Action:** update every program that uses a sealed workspace together: 5.0.6 refuses a file that this version wrote, and
  this version refuses one that 5.0.6 wrote after the list was made. When both wrote,
  neither opens the whole workspace: stop 5.0.6 and run `mm seal accept` with this
  version, which opens everything. **Action:** when you change, link, rename or remove
  sealed files by hand, copy a whole workspace back with another program, or make a new
  sealed workspace in the place of an old one, run `mm seal accept` after it.
  `mm seal check` shows what changed ([details](../../docs/configuration/storage-backend.md#a-sealed-file-that-somebody-else-changed)).
- A file counts as sealed only when a key opens it. `encrypt_file` answered
  `encrypted: true` for a plain text that starts with the six letters of a sealed file,
  and for an empty file. The first one is an error now, and an empty file answers
  `encrypted: false` with a note. `encrypt_workspace` counts the first one in `failed`.
- In key service mode (`v4.tenant_kms`) nothing is sealed with another key in
  silence. A lost data key is not replaced while a file that it sealed is there: the
  start refuses with the cause `data_key_missing`, and `mind-mem-backup restore` puts
  the key back. **Action:** a master key that is set and is not a usable key now
  refuses the start with `data_key_unusable`; files were sealed with the passphrase
  in its place, with one line in the log. A seal refuses with the same cause when the
  workspace has a data key and the master key or the package `cryptography` is not
  there ([details](../../docs/security-model.md#at-rest-encryption-two-modes-and-what-each-one-actually-is)).
- A change of the passphrase (`EncryptionManager.rotate_key`) loses no file when it
  stops. The new salt goes to the disk before the first file is replaced, with the
  keys of the old passphrase sealed under the new one, and the next start with the
  new passphrase ends the rotation. Before, a stop between two files left files that
  no passphrase opened. The rotation now finds the sealed files itself, and refuses
  with nothing written when the list that it is given misses one: such a file was
  left under a key that no passphrase opened. It also refuses, with the name, when a
  sealed file cannot be reached or lies below a key folder that is not the one of the
  workspace. The same call in a new process ends a rotation that stopped, and an old
  pending rotation that no file waits for blocks no other one. **Action:** a caller
  that passes a list must name every sealed file of the workspace, or pass no list
  ([details](../../docs/configuration/storage-backend.md#change-the-passphrase)).
- A read of a sealed file keeps the opened text in memory. It was written to a file in the
  folder for temporary files, and a program that was killed in the read left it there. `mm doctor`
  removes such files of an earlier version when they are older than an hour, and says how many.
- `mm audit-model` reads each pickle file as an unpickler reads it: every opcode with
  the length of its argument, the names on the stack and in the memo, and the stream
  inside a file that `torch.save` wrote. The check passes only imports on a list of
  known ones (plain values and the classes of a saved trainer configuration), and a
  stream that does not parse to its end does not pass. Before, it looked for a list of
  forbidden modules and could lose its place in the stream. Two forms of a file pass:
  a stream that starts with the mark of a protocol from 2 on, and a zip archive whose
  directory is where its end record says. A tar archive, which old loaders open, does
  not pass, and neither does a stream that ends before its frame does, or a file with
  more than 4,000,000 opcodes or 64 MiB of streams. **Action:** a `training_args.bin` with classes of another library now fails
  with their names. Look at the names. When you know them, add them with
  `MIND_MEM_KNOWN_PICKLE_IMPORTS` (`module.name`, with commas between them), or delete
  the file from the checkpoint if you do not need it: no model needs it to load.
- A block write to a Markdown workspace and a restore flush each file to the disk
  before it takes its place, and the folder after it. A power loss could leave an empty
  corpus file, or take away a file that `--force` had moved aside.
- `mm sign-model`, `mm verify-model`, `mm audit-pinned` and the model tools now
  sign the manifest with ML-DSA-87 and SLH-DSA-SHAKE-256s (opt-in), and a
  checkpoint is valid only when both signatures verify. Ed25519 is retired: a
  folder with only `MODEL_MANIFEST.txt.sig` and `MODEL_PUBKEY.pub`, or a 32-byte
  key given to `--key-file` or `--pubkey`, fails with `retired_algorithm` and the
  command to sign it again. The old files are kept; a folder signed again lists
  them as ordinary files. The signature is `MODEL_SIGNATURE.json` and the public
  key `MODEL_PUBKEY.json`; both name the profile
  `pqc-hybrid-ml-dsa-87-slh-dsa-256s` and are read strictly (exact fields and lengths, a size
  limit before the read, no duplicate field), so anything else is `bad_format`
  and never a pass. A checkpoint with no signature is `unsigned`. When the
  files are well formed and match the manifest, both signatures are checked, and the
  report names each result (`not_checked` when an earlier step failed). A key taken
  from the folder itself proves the folder is consistent, not who signed it, and
  the reply and the command line say so. The private key file
  (`<prefix>.key.json`) is created 0600 and never over an existing file; a file
  system that leaves it readable by others gets no key, and a key file that
  others can read is refused. A private key never goes into the checkpoint: a key
  path inside the folder is refused before anything is written
  (`key_in_checkpoint`), and a folder that holds a private key file under any name
  is not signed (`private_key_in_checkpoint`), an old `.sk` file too. When the signing is
  refused, the new key pair is removed. Every entry under a signed folder must be a
  regular file, a link to one, or a folder: a link to a folder, a dangling
  link, a link loop, a pipe or a socket is `unsupported_entry` with its path,
  at signing and at verifying, and so is a name with a control character (a
  line break could forge a manifest line) or one that is not UTF-8. An entry
  that cannot be read is `unreadable_entry`. A deeply nested signature file is
  `bad_format`, not a `RecursionError`. At the folder's top level,
  `MODEL_MANIFEST.txt`, `MODEL_SIGNATURE.json` and `MODEL_PUBKEY.json` must each
  be a regular file when present: a folder or a link there is
  `unsupported_entry`, with or without a key passed in, and the signer
  writes a new file and renames it, so it never writes through a link or a hard link. With a key passed in, a `MODEL_PUBKEY.json` in the
  folder that holds other keys is noted in the report. The model gate refuses
  the same entries, and it needs no signature library.
- **Action for `audit_pinned_models`:** `verify` needs `pubkey`, the signer's public
  key file, kept outside the checkpoint. Before, the gate checked with the key in the
  folder itself, so it passed for anyone who signed the folder again. An unknown field
  of an entry is an error (exit 2), and the report names the key source, each signature
  and the warning.
- `mm verify-model --pubkey ""` is an error (exit 2). It used the folder's own key, so an
  unset variable in a script turned the check of the signer off.
- The `mcp` extra asks for `cryptography` 49 or later, which has ML-DSA-87.
- Measured on one core with CPython 3.13: about 4 s for one
  SLH-DSA-SHAKE-256s signature and about 5 ms to verify a small checkpoint;
  the SLH-DSA code is plain Python, so sign on a machine that you control.
  The training corpus and the evaluation prompts for the two model tools now
  name the two signatures.
- A credential with a byte that is not ASCII is a wrong credential: `mm
  http-serve` answers 401 where it closed the connection without an answer, and
  REST answers 401 where it answered 500. Every door compares bytes, with one
  function (`mind_mem.credentials.matches`).
- One active token set for every door. `mm http-serve`, REST, MCP HTTP, gRPC
  and `mm ingest-serve` ask one function (`mind_mem.credentials`):
  `MIND_MEM_TOKENS` when it is set, else `MIND_MEM_TOKEN`, and
  `MIND_MEM_ADMIN_TOKEN` for admin tokens; each a comma-separated list whose
  entries may end in `|exp=<epoch>`. REST and MCP HTTP read only
  `MIND_MEM_TOKEN`, so after `mm token rotate` they went on accepting the
  retired token and refused the new one. A running MCP HTTP server now applies
  an expiry at the next request. On `mm http-serve` a token of
  `MIND_MEM_TOKENS` is recorded as `mind-mem-user`, not as `http:tok:<digest>`.
  - **Action after a rotation:** clients of REST and MCP HTTP must send the new
    token; while `MIND_MEM_TOKENS` is set, `MIND_MEM_TOKEN` opens nothing, and each server says so at its start. The
    `shell_final` line of `mm token rotate` now also unsets it.
  - **Action for a token that holds `,` or `|`:** every door reads it as a list
    or an expiry, as `mm http-serve` did. Replace such a token.
  - **Action for gRPC:** while a static token is set, `Recall` and `Governance`
    ask for it in the `authorization` or `x-mindmem-token` metadata, and
    `propose`, `approve` and `rollback` need the admin token.
- A number setting with a wrong value is an error that names the setting, never its value. A password or a
  DSN in the wrong field came back in the error text of a search
  (`tests/test_config_number.py`).
- Every HTTP server limits the time of a whole request head and of a whole request body to 30 seconds
  each (120 seconds for the body on MCP HTTP). A few bytes now and then do not start the clock again
  (`tests/test_door_time_and_places.py`, `tests/test_uvicorn_door_limits.py`).
- A stdlib HTTP server holds at most 128 connections, REST and MCP HTTP at most 512. On a bind beyond
  loopback one peer address (for IPv6 its /64 network) gets at most a quarter of them. Behind a
  reverse proxy on another address all callers share the part of that proxy. REST takes a body of at
  most 1 MiB, MCP HTTP of at most 20 MiB (`tests/test_door_limits.py`).
- The TLS handshake of `mm http-serve` runs in the thread of its connection, not in the accept loop.
- A proposal that an API key staged names the credentials behind that key (`ProposerParty`), so every
  server of the workspace applies the key rule, also one that does not know the key store
  (`tests/test_proposal_names_the_party.py`).
- The rule for a folder that nobody named holds for the default REST application
  (`mind_mem.api.rest:app`) and for a relative `MIND_MEM_WORKSPACE` too. That application is built at
  its first use, so an import of the module chooses no workspace and changes no variable. A folder
  counts as one with memory by the header rule of the parser, for a corpus file with a byte order mark
  and for a name such as `DECISIONS.MD` too, and also when it holds a search index
  (`tests/test_workspace_registry.py`).

### Changed

- The rule for a folder that nobody named (`mm trust`) reads a corpus file with the
  parser that serves it, so a byte order mark no longer hides a block from the
  rule. It also counts a compiled page, a `.mmcore` bundle, a search index and a
  database of mind-mem with rows, a file whose suffix has another case, and what a link
  under the memory folders leads to. Files that a search leaves in an empty folder do not
  count. Kernels in `mind/` and pages in `categories/` do not count either, and they are
  not read from a current folder that nobody named or took.
- A running server asks this rule again on each call, when it serves the current
  folder because `MIND_MEM_WORKSPACE` is not set. **Action** if a call answers
  `workspace_not_registered`: run `mm trust .` in that folder when you know who
  wrote the memory in it, or set `MIND_MEM_WORKSPACE` to its absolute path. The
  installer sets that variable, so an installed server is not concerned.
- `mm serve` follows the rule at its start, as the other servers do. It did not when
  `MIND_MEM_WORKSPACE` was not set.

### Added

- `mind_mem.slh_dsa`: SLH-DSA-SHAKE-256s from FIPS 205 (key generation,
  signing in the pure mode with a context string, verification), written in
  plain Python with `hashlib` only, for the signature pair of the
  model manifest. It is not constant-time, and it is slow: one signature takes
  about 3.5 s and one verification about 5 ms on one core of a 4-core machine.
  It is checked against the published NIST ACVP vectors for that parameter set
  (`tests/test_slh_dsa_vectors.py`, `tests/test_slh_dsa_properties.py`).

