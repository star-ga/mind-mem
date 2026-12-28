# Copyright 2026 STARGA, Inc.
"""Every host that a public install line or an installer names as ours is one that STARGA owns.

A line that sends a download to a shell runs what the host answers, so its host is one of :data:`OWNED`.
The ``Docs:`` line that an installer prints follows the same list.
"""

from __future__ import annotations

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
#: Host, or host and account, of what STARGA publishes.
OWNED = (
    "star.ga",
    "mindlang.dev",
    "github.com/star-ga",
    "raw.githubusercontent.com/star-ga",
)
#: Public text and scripts. A new file under these globs is read at once.
GLOBS = ("*.md", "*.sh", "src/**/*.sh", "scripts/**/*.sh") + tuple(f"{top}/**/*.md" for top in ("docs", "hooks", "skills", "sdk", "deploy"))
_PIPED = re.compile(r"\b(?:curl|wget)\s+(?P<args>[^|`]*?)\s*\|\s*(?:#\s*)?(?:sudo\s+)?(?:ba|z|da)?sh\b")
#: The other two forms: a shell that gets the download as its text (``sh -c "$(curl ..)"``) or as a file (``bash <(curl ..)``).
_IN_PLACE = re.compile(r"\b(?:ba|z|da)?sh\b[^\n`;|]*?[$<]\(\s*(?:curl|wget)\s+(?P<args>[^)`]*)\)")
_DOCS = re.compile(r"\bDocs:\s+(?P<url>https?://\S+)")


def _is_owned(url: str) -> bool:
    bare = re.sub(r"^https://", "", url)
    return "://" not in bare and any(bare == own or bare.startswith(own + "/") for own in OWNED)


def _targets(text: str) -> list[str]:
    """The address of each download that *text* sends to a shell, then each ``Docs:`` address."""
    found = [part.split() for form in (_PIPED, _IN_PLACE) for m in form.finditer(text) for part in m.group("args").split("||")]
    piped = [words[-1].strip("\"'") for words in found if words]
    return [t for t in piped if not t.startswith("-")] + [m.group("url") for m in _DOCS.finditer(text)]


def _files() -> list[pathlib.Path]:
    return sorted({p for pattern in GLOBS for p in ROOT.glob(pattern) if p.is_file()})


def test_the_reader_finds_a_line_and_its_wrapped_form() -> None:
    assert _targets("curl -sSL https://a.example/x.sh | bash") == ["https://a.example/x.sh"]
    assert _targets("``curl -sSL a.example |\n  bash``") == ["a.example"]
    assert _targets('sh -c "$(curl -fsSL https://c.example/x.sh)"') == ["https://c.example/x.sh"]
    assert _targets('sh -c "$(curl https://c.example/x || wget -qO- https://d.example/x)"') == [
        "https://c.example/x",
        "https://d.example/x",
    ]
    assert _targets("bash <(curl -s https://d.example/x.sh) --test") == ["https://d.example/x.sh"]
    assert _targets('version="$(curl -s https://e.example/v)"') == []
    assert _targets("  Docs:     https://b.example/") == ["https://b.example/"]
    assert _targets("no `curl | bash` here") == []


@pytest.mark.parametrize(
    ("url", "owned"),
    [
        ("https://star.ga/install.sh", True),
        ("https://github.com/star-ga/mind-mem", True),
        ("https://github.com/star-ga-other/x", False),
        ("http://star.ga/install.sh", False),
        ("https://star.ga.example/x", False),
    ],
)
def test_the_owned_rule(url: str, owned: bool) -> None:
    assert _is_owned(url) is owned


def test_each_public_install_line_names_an_owned_host() -> None:
    files = _files()
    assert ROOT / "install-bootstrap.sh" in files and ROOT / "README.md" in files
    foreign = {}
    for path in files:
        bad = [t for t in _targets(path.read_text(encoding="utf-8")) if not _is_owned(t)]
        if bad:
            foreign[path.relative_to(ROOT).as_posix()] = bad
    assert foreign == {}
