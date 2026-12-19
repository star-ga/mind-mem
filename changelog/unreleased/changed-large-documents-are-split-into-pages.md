### Changed — large documents are split into pages of at most 400 lines

- `CHANGELOG.md` is now an index that `scripts/changelog_index.py` writes. Each
  tagged release moved byte for byte to `changelog/v<version>.md` (or to
  numbered parts in `changelog/v<version>/`), and each change of the next
  release is one file under `changelog/unreleased/`. `scripts/changelog_layout.py`
  holds the order of the releases; the corpus builder and the tests read the
  release text through it. `docs/changelog-format.md` states the rule.
