# Changelog Format Guide

## Format

MIND-Mem follows [Keep a Changelog](https://keepachangelog.com/) format.

## Where an entry goes

1. Add one new file: `changelog/unreleased/<category>-<slug>.md`, with the category in lower case.
2. Line 1 is `### <Category> — <title>`; then a blank line, then the entry. A link starts at that folder (`../../docs/`).
3. Use one of the six categories below. The check also takes the older one-word names in `CATEGORIES` (`scripts/changelog_layout.py`).
4. Run `python3 scripts/changelog_index.py`: it lists the file in `changelog/unreleased/README.md`.
5. Do not edit `CHANGELOG.md` (the script writes it) or a file of a tagged release.

A release moves the files to `changelog/v<version>/` and writes its heading there:

```bash
python3 scripts/changelog_index.py --release 5.1.0 --date 2026-12-31
```

No file of the changelog has more than 400 lines; `tests/test_doc_layout.py` checks it.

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
