### Added — Unbound stdio reach is pinned and documented

- Unbound stdio reach is pinned and documented. A stdio session has no token
  and no bound principal, so the namespace ACL does not restrict it; that
  default stays, and no text claims session isolation on stdio.
  `tests/test_stdio_unbound_reach.py` pins the exact (tool or resource,
  namespace class) reach of an unbound session on a workspace with canaries
  in the root corpus, `shared`, `agents/*` and a declared custom namespace
  (ranked recall serves the root corpus and declared custom namespaces only).
  Its id rows sweep every id-like parameter of every user-scope tool
  (`entity`, a name ending in `_id` or `_ids`) and the `get_block` namespace
  selector with one probe per class; unbound `get_block` with the namespace
  `agents/bob` returns nothing, also over a real stdio process.
  `tests/test_namespace_read_guards.py` pins each namespace guard of the read
  path on its own (the `get_block` selector and symlink checks, the namespace
  resolver, `read_authz`, the indexed-hit filter, the recall resource
  post-filter and the read-scope refusal), so a layer cannot be removed while
  a later layer hides it. The tests show a bound caller gets no canary
  of another namespace, by sweep or by id probe, and show an
  unresolved identity is refused. One arm runs a real stdio server process
  through an MCP call. The table is in `docs/governance.md` (L3) and a
  threat-model row is in `SECURITY.md`. When a namespace ACL is configured,
  the stdio server now logs `stdio_session_unbound_under_namespace_acl` once
  at start (no per-call cost). Every other transport logs no such event. The
  event text states that the ACL does not restrict this session and points to
  the reach table in `docs/governance.md` (L3); it names no scope
  (`tests/test_stdio_unbound_notice.py`).
  Two documents said otherwise and are corrected: `docs/security-model.md`
  no longer claims a caller-supplied `agent_id` on recall or per-agent
  isolation, and `docs/client-integrations.md` no longer says that stdio
  clients are partitioned by agent id (a separate workspace is the only
  isolation between stdio clients). The README ACL lines, the `namespaces`
  docstring and `docs/local-viewer.md` carry the same carve-out.
  `tests/test_stdio_isolation_claims.py` fails when such a claim shape comes
  back in any document, README or docstring, and when an MCP tool publishes a
  new identity-like parameter.
