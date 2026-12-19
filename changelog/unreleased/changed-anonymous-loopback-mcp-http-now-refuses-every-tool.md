### Changed — Anonymous loopback MCP HTTP (`--allow-unauthenticated-localhost`, no token) now refuses every tool call and resource read while a namespace ACL is configured or the ACL file is invalid

- Anonymous loopback MCP HTTP (`--allow-unauthenticated-localhost`, no token)
  now refuses every tool call and resource read while a namespace ACL is
  configured or the ACL file is invalid. It used to serve the unbound stdio
  reach with the scope of `MIND_MEM_SCOPE`. The server still starts and logs
  `anonymous_local_reads_refused_under_namespace_acl` once. Remedy: set
  `MIND_MEM_TOKEN`, send it as a bearer token and grant `mind-mem-user` in
  `mind-mem-acl.json` (and `mind-mem-admin` for the admin token), or use stdio.
  With no ACL file nothing changes. See `docs/acl-behaviour-changes.md`.
