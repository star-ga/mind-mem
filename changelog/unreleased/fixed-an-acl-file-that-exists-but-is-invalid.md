### Fixed — An ACL file that exists but is invalid now fails closed

- An ACL file that exists but is invalid now fails closed. `mind-mem-acl.json`
  that is truncated, empty, not valid UTF-8, unreadable, a dangling link, a
  directory, not an object, or that has an `agents` field or an agent policy
  that is not an object, a `read` / `write` / `namespaces` field that is not a
  list of strings, or a `default_policy` other than `read` or `deny` used to
  give every bound agent the shared-read default (or raise). Now a bound agent,
  the admin-token principal included, reads nothing, writes nothing and has no
  namespace until the file is repaired; one bad entry invalidates the whole
  file. The unbound stdio caller is unchanged. The workspace counts as
  configured, so the stdlib HTTP and gRPC reads and the anonymous REST loopback
  opt-in are refused; liveness answers and no transport refuses to start. The
  REST launcher logs `namespace_acl_invalid`. One loader
  (`mind_mem.acl_file`) serves both `NamespaceManager` and
  `namespace_acl_configured`. `init_multi_agent_workspace` creates the ACL
  only when its path is free: a temp file is hard-linked into place, so a
  reader never sees a torn file and a file that another process creates first
  is kept. The new file is created owner-only (mode 0600, narrowed by the process umask). An
  operator who runs the server under another account grants that account read access.
  `DEFAULT_ACL` (also exported by `mind_mem.namespaces`) is now a read-only
  mapping with tuple lists, so no caller can change the shared default;
  `mind_mem.acl_file.default_acl()` returns a fresh mutable copy. The
  `acl_invalid` warning is logged once per distinct invalid state, not on
  every `NamespaceManager` construction. An empty `MIND_MEM_ADMIN_TOKEN`
  grants nothing.
