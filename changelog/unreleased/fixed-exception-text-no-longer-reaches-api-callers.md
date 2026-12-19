### Fixed — Exception text no longer reaches API callers (code-scanning #294)

- Exception text no longer reaches API callers (code-scanning #294). On a
  non-Markdown backend the workspace check formatted the block-store exception (a
  DSN, host, user or path) into the error that every ws-gated MCP tool returns and
  that `GET /v1/scan`, `GET /v1/block/{id}` and `POST /v1/recall` forwarded. It now
  names the backend and the failing step, and the detail goes to the server log. The
  same applies to the recall warnings (abstention verdict and sidecar write, explain
  annotation, hybrid fallback) and to the `approve_apply` message (precondition
  errors, workspace lock). The REST layer no longer echoes non-JSON tool output.
