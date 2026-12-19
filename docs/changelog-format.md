# Changelog Format Guide

## Format

MIND-Mem follows [Keep a Changelog](https://keepachangelog.com/) format.

## Where an entry goes

`CHANGELOG.md` is an index that `scripts/changelog_index.py` writes. Do not
edit it. Each change is one new file:

```text
changelog/unreleased/<category>-<slug>.md
```

* Line 1 is `### <Category> — <title>`, then a blank line, then the entry.
* `<Category>` is one of the closed list in `scripts/changelog_layout.py`
  (`CATEGORIES`): the six categories below first.
* The file name starts with the category in lower case. The slug is plain
  words of the change.
* A file has at most 400 lines.

A release moves every fragment to `changelog/v<version>/` and writes the
release heading there:

```bash
python3 scripts/changelog_index.py --release 5.1.0 --date 2026-12-31
```

A file of a tagged release (`changelog/v<version>.md` or a file in
`changelog/v<version>/`) is never edited. `tests/test_doc_layout.py` checks
the index, the fragments and the line limit.

### Version Header

```markdown
## [1.7.1] - 2026-02-24
```

### Change Categories

Use these categories in order:

1. **Added** — New features
2. **Changed** — Changes to existing features
3. **Deprecated** — Features that will be removed
4. **Removed** — Removed features
5. **Fixed** — Bug fixes
6. **Security** — Security fixes

### Entry Format

- Start with a verb (Add, Fix, Update, Remove)
- Reference issue numbers when applicable
- Keep entries concise (one line preferred)

### Example

```markdown
## [1.7.1] - 2026-02-24

### Added
- Add edge case tests for recall engine (#128)
- Add CodeQL security analysis workflow (#140)

### Fixed
- Fix tomllib import for Python 3.10 (#126)
- Fix benchmark recall() argument order (#127)
```
