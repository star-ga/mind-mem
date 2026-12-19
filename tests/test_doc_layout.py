# Copyright 2026 STARGA, Inc.
"""The layout of the large documents holds: no file over the limit, indexes in sync.

* L1: every file of the document families is at most 400 lines.
* L2: ``CHANGELOG.md`` is the index render of ``changelog/``.
* L3: every fragment of ``changelog/unreleased/`` is well formed.
* L4: every relative link of the indexes and the pages resolves.
* L5: the CLI reference generator refuses a page over the limit and names the verb.

Each gate has a control that must fail, so an empty scan cannot pass.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import changelog_layout as layout  # noqa: E402
import gen_skill_cli_reference as cli_gen  # noqa: E402

LIMIT = 400

#: The families of files under the line limit. One literal tuple, no tunable.
FAMILIES: tuple[str, ...] = (
    "CHANGELOG.md",
    "changelog/**/*.md",
    "skills/mind-mem/**/*.md",
    "docs/cli-reference.md",
    "docs/cli/*.md",
    "docs/configuration.md",
    "docs/configuration/*.md",
)

#: The index files and pages whose relative links must resolve. The files of a
#: tagged release are records moved byte for byte, so they are not rewritten.
LINKED: tuple[str, ...] = (
    "CHANGELOG.md",
    "changelog/unreleased/*.md",
    "skills/mind-mem/references/cli.md",
    "skills/mind-mem/references/cli/*.md",
    "docs/cli-reference.md",
    "docs/cli/*.md",
    "docs/configuration.md",
    "docs/configuration/*.md",
)

_LINK_RE = re.compile(r"\]\(([^)\s]+)\)")


def _family_files(root: Path, pattern: str) -> list[Path]:
    return sorted(p for p in root.glob(pattern) if p.is_file())


def _over_limit(root: Path, patterns: tuple[str, ...]) -> list[str]:
    out = []
    for pattern in patterns:
        for path in _family_files(root, pattern):
            count = len(path.read_text(encoding="utf-8").splitlines())
            if count > LIMIT:
                out.append(f"{path.relative_to(root).as_posix()}: {count} lines")
    return out


def _dead_links(root: Path, patterns: tuple[str, ...]) -> list[str]:
    dead = []
    for pattern in patterns:
        for path in _family_files(root, pattern):
            in_code = False
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if line.lstrip().startswith("```"):
                    in_code = not in_code
                if in_code:
                    continue
                for target in _LINK_RE.findall(re.sub(r"`[^`]*`", "", line)):
                    if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
                        continue
                    if not (path.parent / target.split("#", 1)[0]).exists():
                        dead.append(f"{path.relative_to(root).as_posix()}:{n}: {target}")
    return dead


def _index_problem(root: Path, text: str) -> str | None:
    if text == layout.render_index(root):
        return None
    return (
        "CHANGELOG.md is not the index render. Write each change as one file under "
        "changelog/unreleased/ and run: python3 scripts/changelog_index.py"
    )


# --------------------------------------------------------------------------- L1


class TestLineLimit:
    @pytest.mark.parametrize("pattern", FAMILIES)
    def test_each_family_glob_finds_a_file(self, pattern: str) -> None:
        assert _family_files(ROOT, pattern), f"positive control: {pattern} finds no file"

    def test_no_family_file_is_over_the_limit(self) -> None:
        assert not _over_limit(ROOT, FAMILIES), _over_limit(ROOT, FAMILIES)

    def test_control_a_planted_file_of_401_lines_is_red(self, tmp_path: Path) -> None:
        (tmp_path / "changelog").mkdir()
        (tmp_path / "changelog" / "v9.9.9.md").write_text("x\n" * (LIMIT + 1), encoding="utf-8")
        (tmp_path / "CHANGELOG.md").write_text("x\n" * LIMIT, encoding="utf-8")
        assert _over_limit(tmp_path, FAMILIES) == [f"changelog/v9.9.9.md: {LIMIT + 1} lines"]


# --------------------------------------------------------------------------- L2


class TestChangelogIndex:
    def test_changelog_is_the_index_render(self) -> None:
        problem = _index_problem(ROOT, (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
        assert problem is None, problem

    def test_control_a_typed_entry_is_red_and_names_the_folder(self) -> None:
        text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        typed = text.replace("## [Unreleased]\n", "## [Unreleased]\n\n- Fix a thing by hand.\n", 1)
        assert typed != text, "positive control: the Unreleased heading was not found"
        problem = _index_problem(ROOT, typed)
        assert problem is not None and "changelog/unreleased/" in problem

    def test_order_is_newest_first_and_pre_fork_last(self) -> None:
        names = [r.name for r in layout.releases(ROOT)]
        assert len(names) >= 100, "positive control: almost no release found"
        assert names[-1] == "pre-fork"
        keys = [layout.sort_key(n) for n in names]
        assert keys == sorted(keys, reverse=True)
        assert layout.sort_key("v2.0.0") > layout.sort_key("v2.0.0rc1") > layout.sort_key("v2.0.0b1")
        with pytest.raises(ValueError):
            layout.sort_key("v5.0")

    def test_check_version_reads_the_newest_release_heading(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from mind_mem.check_version import get_changelog_version

        text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        newest = layout.releases(ROOT)[0].headings()[0]
        monkeypatch.chdir(tmp_path)
        (tmp_path / "CHANGELOG.md").write_text(text, encoding="utf-8")
        assert get_changelog_version() == newest.split("[")[1].split("]")[0]
        (tmp_path / "CHANGELOG.md").write_text(text.replace(newest + "\n", ""), encoding="utf-8")
        assert get_changelog_version() is None, "control: with the heading removed the version is gone"

    def test_release_text_is_the_stored_bytes(self) -> None:
        newest = layout.releases(ROOT)[0]
        assert layout.release_text(ROOT, newest.name.removeprefix("v")) == newest.text()
        assert layout.release_text(ROOT, "pre-fork").startswith("## Pre-fork")
        with pytest.raises(KeyError):
            layout.release_text(ROOT, "0.0.1")


# --------------------------------------------------------------------------- L3


class TestFragments:
    def test_every_fragment_is_well_formed(self) -> None:
        pending = layout.fragments(ROOT)
        problems = [p for f in pending for p in layout.fragment_problems(f)]
        assert not problems, problems

    @pytest.mark.parametrize(
        ("name", "text", "word"),
        [
            ("fixed-a.md", "### Fixed\n\n- body\n", "line 1"),
            ("frobbed-a.md", "### Frobbed — a\n\n- body\n", "category"),
            ("added-a.md", "### Fixed — a\n\n- body\n", "file name"),
            ("fixed-a.md", "### Fixed — a\n\n", "no body"),
        ],
    )
    def test_control_a_malformed_fragment_is_red(self, tmp_path: Path, name: str, text: str, word: str) -> None:
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        assert any(word in p for p in layout.fragment_problems(path))

    def test_the_public_text_gate_scans_the_changelog_folder(self) -> None:
        import public_text_gates as gates

        scanned = [p for p in gates.tracked_files(ROOT) if p.startswith("changelog/") and gates.is_scanned(p)]
        assert any(p.startswith("changelog/unreleased/") for p in scanned)
        assert any(p.startswith("changelog/v") for p in scanned)


# --------------------------------------------------------------------------- L4


class TestLinks:
    @pytest.mark.parametrize("pattern", LINKED)
    def test_each_link_glob_finds_a_file(self, pattern: str) -> None:
        assert _family_files(ROOT, pattern), f"positive control: {pattern} finds no file"

    def test_every_relative_link_resolves(self) -> None:
        assert not _dead_links(ROOT, LINKED), _dead_links(ROOT, LINKED)

    def test_control_a_dead_link_is_red(self, tmp_path: Path) -> None:
        (tmp_path / "CHANGELOG.md").write_text("[ok](CHANGELOG.md) [gone](changelog/v0.md#x)\n", encoding="utf-8")
        assert _dead_links(tmp_path, ("CHANGELOG.md",)) == ["CHANGELOG.md:1: changelog/v0.md#x"]


# --------------------------------------------------------------------------- L5


class TestGeneratorLimit:
    @staticmethod
    def _parser(flags: int) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(prog="mm")
        subs = parser.add_subparsers(dest="command")
        subs.add_parser("small", help="a small verb").add_argument("--one")
        big = subs.add_parser("bigverb", help="a verb with many flags")
        for n in range(flags):
            big.add_argument(f"--flag-{n}", help=f"flag {n}")
        return parser

    def test_a_small_synthetic_parser_renders(self) -> None:
        rendered = cli_gen.render(self._parser(10))
        assert {p.name for p in rendered} == {"cli.md", "small.md", "bigverb.md"}

    def test_control_a_page_over_the_limit_names_the_verb(self) -> None:
        with pytest.raises(ValueError, match="mm bigverb") as caught:
            cli_gen.render(self._parser(LIMIT))
        assert "over 400" in str(caught.value)

    def test_the_real_render_is_under_the_limit(self) -> None:
        rendered = cli_gen.render()
        assert len(rendered) >= 50, "positive control: the render made almost no page"
        assert max(len(text.splitlines()) for text in rendered.values()) <= LIMIT
