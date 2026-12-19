### Changed — large documents are split into pages of at most 400 lines

- `CHANGELOG.md` is now an index that `scripts/changelog_index.py` writes. Each
  tagged release moved byte for byte to `changelog/v<version>.md` (or to
  numbered parts in `changelog/v<version>/`), and each change of the next
  release is one file under `changelog/unreleased/`. `scripts/changelog_layout.py`
  holds the order of the releases; the corpus builder and the tests read the
  release text through it. `docs/changelog-format.md` states the rule.
- The agent skill's CLI reference has one page for each top-level verb,
  `skills/mind-mem/references/cli/<verb>.md`; `references/cli.md` is the index.
  `scripts/gen_skill_cli_reference.py` writes every page, refuses a page over
  400 lines with the name of the verb, and `--check` also fails on a page that
  no verb renders. The wheel ships the `cli/` folder.
- `docs/cli-reference.md` keeps its intro, the generated verb index and the
  global options, and links five pages under `docs/cli/`. Each other section
  moved whole to a page by `scripts/split_doc_pages.py`; only relative link
  targets changed, so that they still point at the same files.
- `docs/configuration.md` keeps its intro and the full configuration block,
  and links eight topic pages under `docs/configuration/`, moved the same way.
  `tests/test_doc_layout.py` checks the line limit of every file of these
  families, the changelog index, the fragments, the links of each index and
  page, and the limit of the CLI reference generator.
