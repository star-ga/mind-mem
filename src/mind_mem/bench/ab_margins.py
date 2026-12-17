"""The frozen non-inferiority margin file.

``benchmarks/margins.toml`` holds one ``delta`` per benchmark, as an exact
fraction string, with a one-line reason.  The run reads the file before any
arm executes and records its SHA-256; the report recomputes the hash, so a
margin edited after the result was seen is caught instead of silently used.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Mapping

try:  # tomllib is stdlib from 3.11; requires-python allows 3.10
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - 3.10 only
    import tomli as tomllib  # type: ignore[no-redef]


class MarginError(ValueError):
    """The margin file is unreadable, malformed, or has no entry for the benchmark."""


@dataclass(frozen=True)
class Margin:
    benchmark: str
    delta: Fraction
    reason: str


@dataclass(frozen=True)
class Margins:
    path: str
    sha256: str
    entries: Mapping[str, Margin]


def _parse_entry(name: str, raw: Any) -> Margin:
    if not isinstance(raw, dict):
        raise MarginError(f"margin entry {name!r} must be a table")
    reason = raw.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise MarginError(f"margin entry {name!r} needs a one-line reason")
    text = raw.get("delta")
    if not isinstance(text, str):
        raise MarginError(f'margin entry {name!r}: delta must be an exact fraction string like "3/100", not a float')
    try:
        delta = Fraction(text)
    except (ValueError, ZeroDivisionError) as error:
        raise MarginError(f"margin entry {name!r}: delta {text!r} is not a fraction") from error
    if not 0 < delta < 1:
        raise MarginError(f"margin entry {name!r}: delta must lie strictly between 0 and 1")
    return Margin(name, delta, reason.strip())


def load_margins(path: str) -> Margins:
    """Read the margin file and hash its exact bytes."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
        parsed = tomllib.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise MarginError(f"cannot read margin file {path}: {error}") from error
    entries = {name: _parse_entry(name, table) for name, table in parsed.items()}
    return Margins(path=path, sha256=hashlib.sha256(raw).hexdigest(), entries=entries)


def margin_for(margins: Margins, benchmark: str) -> Margin:
    """The frozen margin of one benchmark; no entry means no verdict."""
    entry = margins.entries.get(benchmark)
    if entry is None:
        raise MarginError(f"no margin entry for benchmark {benchmark!r} in {margins.path}; no non-inferiority verdict is given")
    return entry
