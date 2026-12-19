### Added — A `mind-mem` agent skill that works as a user manual for the `mm` CLI

- A `mind-mem` agent skill that works as a user manual for the `mm` CLI:
  a table-of-contents `skills/mind-mem/SKILL.md` with reference files for
  install, every CLI command, configuration, troubleshooting, MCP vs CLI and
  an FAQ. The CLI reference is generated from the parser, and
  `tests/test_skill_manual.py` fails when any documented command, flag,
  environment variable or config key stops existing.
