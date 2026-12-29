### Fixed — the documentation says what 5.0.8 does

- 65 pages, the README among them, are corrected against the code. Among them:
  the [audit log page](../../docs/append-only-audit-logs.md) names the real
  ledger files, says which of them must not be rotated and checks them with
  `mind-mem-verify`; the [install guide](../../docs/install-guide.md) and the
  [setup page](../../docs/setup.md) name the commands, config files and
  settings that exist; the [migration page](../../docs/storage-migration.md)
  says that `mm migrate-store` goes from Markdown to Postgres only.
- The MCP server needs the `mcp` extra: the pages say `pip install "mind-mem[mcp]"`.
- The [governance page](../../docs/governance.md) says which index files can
  keep text from before a file was sealed, and how to clear them.
- No code changed.
