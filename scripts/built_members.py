# Copyright 2026 STARGA, Inc.
"""Is every member of a built wheel or sdist one that the source tree gives, and is none missing?

``check_built_integrity.py`` reads the two archives and asks this for each. A file of the project must equal its
source file byte for byte. A file that the build makes itself (the metadata, the entry points, the lists of files) must say
what ``pyproject.toml`` says. Everything else is a problem, also a file that no list of critical modules names:
an added ``.pth`` file runs at each start of Python, and a changed command module runs with the rights of its user.
"""

from __future__ import annotations

import base64
import configparser
import csv
import hashlib
import io
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from email.parser import BytesParser
from pathlib import Path
from typing import Any

import tomllib

#: The headers that say how the metadata was made, and nothing about the project.
_FORM_HEADERS = frozenset({"Metadata-Version", "Dynamic"})
_WHEEL_LINES = {"Wheel-Version": "1.0", "Root-Is-Purelib": "true", "Tag": "py3-none-any"}
_SETUP_CFG = "[egg_info]\ntag_build = \ntag_date = 0\n\n"
_REQUIREMENT = re.compile(r"\s*([A-Za-z0-9._-]+)\s*(\[[^\]]*\])?\s*([^;]*?)\s*(?:;\s*(.+?))?\s*")


class Project:
    """What the source tree at *root* gives a build. The build reads the same ``pyproject.toml``."""

    def __init__(self, root: Path) -> None:
        self.root = root
        table = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        self.meta: dict[str, Any] = table["project"]
        self.tool: dict[str, Any] = table.get("tool", {}).get("setuptools", {})
        self.stem = f"{re.sub(r'[-_.]+', '_', self.meta['name']).lower()}-{self.meta['version']}"
        src = root / "src"
        self.packages = sorted(p.parent.relative_to(src).as_posix() for p in src.rglob("__init__.py") if self._is_package(p.parent, src))
        self.modules = list(self.tool.get("py-modules", ()))

    @staticmethod
    def _is_package(folder: Path, src: Path) -> bool:
        return all((above / "__init__.py").is_file() for above in (folder, *folder.parents) if above != src and above.is_relative_to(src))

    def code(self) -> dict[str, Path]:
        """``{path in the wheel: source file}``: the modules of each package, the top modules and the package data."""
        src = self.root / "src"
        found = [p for package in self.packages for p in (src / package).glob("*.py")] + [src / f"{name}.py" for name in self.modules]
        for package, globs in self.tool.get("package-data", {}).items():
            found += [p for pattern in globs for p in (src / package.replace(".", "/")).glob(pattern) if p.is_file()]
        return {p.relative_to(src).as_posix(): p for p in found}

    def data(self) -> dict[str, Path]:
        """``{path below the data folder of the wheel: source file}``."""
        table = self.tool.get("data-files", {})
        return {f"{to}/{p.name}": p for to, globs in table.items() for pattern in globs for p in self.root.glob(pattern) if p.is_file()}

    def requirements(self) -> list[tuple[str, str]]:
        """``(extra, requirement)`` for each one, the requirement in one spelling."""
        base = [("", _spelled(r)) for r in self.meta.get("dependencies", ())]
        extras = self.meta.get("optional-dependencies", {}).items()
        return base + [(extra, _spelled(r)) for extra, wanted in extras for r in wanted]


def _spelled(requirement: str) -> str:
    match = _REQUIREMENT.fullmatch(requirement)
    if match is None:
        raise ValueError(f"requirement not understood: {requirement!r}")
    name, extras, versions, marker = match.groups()
    limits = ",".join(sorted("".join(part.split()) for part in versions.split(",") if part.strip()))
    return f"{name}{(extras or '').replace(' ', '')}{limits}{'; ' + marker if marker else ''}"


def wheel_problems(entries: Mapping[str, bytes], source_root: Path) -> list[str]:
    """What is wrong with the members of a pure wheel (``{path: bytes}``, a folder as ``b""``)."""
    project = Project(source_root)
    info = f"{project.stem}.dist-info"
    wanted = {**project.code(), **{f"{project.stem}.data/data/{name}": path for name, path in project.data().items()}}
    wanted[f"{info}/licenses/LICENSE"] = source_root / "LICENSE"
    checks = {
        f"{info}/METADATA": lambda raw: _metadata(raw, project),
        f"{info}/WHEEL": _wheel_file,
        f"{info}/RECORD": lambda raw: _record(raw, entries, f"{info}/RECORD"),
        f"{info}/entry_points.txt": lambda raw: _entry_points(raw, project),
        f"{info}/top_level.txt": lambda raw: _top_level(raw, project),
    }
    return _compared(entries, wanted, checks)


def sdist_problems(entries: Mapping[str, bytes], source_root: Path) -> list[str]:
    """What is wrong with the members of an sdist, whose paths all start with its one folder."""
    project = Project(source_root)
    prefix, egg = f"{project.stem}/", f"src/{project.stem.rsplit('-', 1)[0]}.egg-info"
    outside = sorted(name for name in entries if name != project.stem and not name.startswith(prefix))
    inside = {name.removeprefix(prefix): data for name, data in entries.items() if name.startswith(prefix)}
    files = [*project.code().values(), *project.data().values(), *(source_root / "tests").glob("test*.py")]
    files += [source_root / name for name in ("LICENSE", "README.md", "pyproject.toml", "setup.py") if (source_root / name).is_file()]
    wanted = {path.relative_to(source_root).as_posix(): path for path in files}
    checks = {
        "PKG-INFO": lambda raw: _metadata(raw, project),
        "setup.cfg": lambda raw: [] if raw.decode() == _SETUP_CFG else ["it is not the one that the build writes"],
        f"{egg}/PKG-INFO": lambda raw: _metadata(raw, project),
        f"{egg}/SOURCES.txt": lambda raw: _sources(raw, inside),
        f"{egg}/entry_points.txt": lambda raw: _entry_points(raw, project),
        f"{egg}/requires.txt": lambda raw: _requires(raw, project),
        f"{egg}/top_level.txt": lambda raw: _top_level(raw, project),
        f"{egg}/dependency_links.txt": lambda raw: ["it names a link"] if raw.strip() else [],
    }
    return [f"{name}: outside of {prefix}" for name in outside] + _compared(inside, wanted, checks)


def _compared(entries: Mapping[str, bytes], wanted: Mapping[str, Path], checks: Mapping[str, Any]) -> list[str]:
    folders = {above.as_posix() for name in (*wanted, *checks) for above in Path(name).parents}
    problems = [f"{name}: missing" for name in sorted((wanted.keys() | checks.keys()) - entries.keys())]
    for name, data in sorted(entries.items()):
        if name in wanted:
            if data != wanted[name].read_bytes():
                problems.append(f"{name}: differs from its source file")
        elif name in checks:
            try:
                problems += [f"{name}: {problem}" for problem in checks[name](data)]
            except (ValueError, KeyError, configparser.Error, csv.Error) as exc:
                problems.append(f"{name}: not readable ({exc})")
        elif data or name not in folders:
            problems.append(f"{name}: not expected")
    return problems


def _metadata(raw: bytes, project: Project) -> list[str]:
    message = BytesParser().parsebytes(raw)
    stated = Counter((k, _one_spelling(k, str(v))) for k, v in message.items() if k not in _FORM_HEADERS)
    wanted = Counter(_headers(project))
    problems = [f"header {k}: {v!r} is not of pyproject.toml" for k, v in (stated - wanted).elements()]
    problems += [f"header {k}: {v!r} is missing" for k, v in (wanted - stated).elements()]
    readme = (project.root / project.meta["readme"]).read_bytes()
    body = raw.replace(b"\r\n", b"\n").partition(b"\n\n")[2]
    return problems + ([] if body.strip() == readme.replace(b"\r\n", b"\n").strip() else [f"its text is not {project.meta['readme']}"])


def _one_spelling(header: str, value: str) -> str:
    if header != "Requires-Dist":
        return value
    requirement, _, extra = value.partition("; extra == ")
    return f"{_spelled(requirement)}; extra == {extra}" if extra else _spelled(requirement)


def _headers(project: Project) -> Iterator[tuple[str, str]]:
    meta = project.meta
    yield from {"Name": meta["name"], "Version": meta["version"], "Summary": meta["description"]}.items()
    yield "Author-email", ", ".join(f"{a['name']} <{a['email']}>" for a in meta["authors"])
    yield "License", meta["license"]["text"]
    yield "Keywords", ",".join(meta["keywords"])
    yield "Requires-Python", meta["requires-python"]
    yield "Description-Content-Type", "text/markdown"
    yield "License-File", "LICENSE"
    yield from (("Project-URL", f"{name}, {url}") for name, url in meta.get("urls", {}).items())
    yield from (("Classifier", text) for text in meta.get("classifiers", ()))
    yield from (("Provides-Extra", extra) for extra in meta.get("optional-dependencies", ()))
    yield from (("Requires-Dist", f'{wanted}; extra == "{extra}"' if extra else wanted) for extra, wanted in project.requirements())


def _wheel_file(raw: bytes) -> list[str]:
    stated = [tuple(line.split(": ", 1)) for line in raw.decode().splitlines() if line.strip()]
    others = [pair for pair in stated if pair[0] != "Generator"]
    return [] if sorted(others) == sorted(_WHEEL_LINES.items()) else [f"it says {others}, a pure wheel says {_WHEEL_LINES}"]


def _record(raw: bytes, entries: Mapping[str, bytes], own_name: str) -> list[str]:
    rows = [tuple(row) for row in csv.reader(io.StringIO(raw.decode())) if row]
    wanted: list[tuple[str, ...]] = [(own_name, "", "")]
    for name, data in entries.items():
        if name != own_name and (data or not any(other.startswith(f"{name}/") for other in entries)):
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            wanted.append((name, f"sha256={digest}", str(len(data))))
    wrong = sorted({row[0] for row in (Counter(rows) - Counter(wanted)) + (Counter(wanted) - Counter(rows))})
    return [f"it does not hold the digest and size of {', '.join(wrong[:5])}"] if wrong else []


def _entry_points(raw: bytes, project: Project) -> list[str]:
    parser = configparser.ConfigParser(delimiters=("=",), interpolation=None)
    parser.optionxform = str  # type: ignore[assignment,method-assign]
    parser.read_string(raw.decode())
    stated = {section: dict(parser[section]) for section in parser.sections()}
    wanted = {"console_scripts": project.meta["scripts"]}
    return [] if stated == wanted and not parser.defaults() else ["its commands are not those of pyproject.toml"]


def _top_level(raw: bytes, project: Project) -> list[str]:
    wanted = sorted({*project.modules, *(package.split("/")[0] for package in project.packages)})
    return [] if sorted(raw.decode().split()) == wanted else [f"it does not name {wanted}"]


def _requires(raw: bytes, project: Project) -> list[str]:
    extra, stated = "", []
    for line in filter(None, map(str.strip, raw.decode().splitlines())):
        if line.startswith("["):
            extra = line.strip("[]")
        else:
            stated.append((extra, _spelled(line)))
    return [] if Counter(stated) == Counter(project.requirements()) else ["its requirements are not those of pyproject.toml"]


def _sources(raw: bytes, entries: Mapping[str, bytes]) -> list[str]:
    strange = sorted(set(raw.decode().splitlines()) - entries.keys())
    return [f"it names files that are not there: {', '.join(strange[:5])}"] if strange else []
