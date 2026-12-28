# Copyright 2026 STARGA, Inc.
"""The one place absolute host paths are removed from user-scope replies.

A bound or user-scope caller must never learn where the workspace or the
operator's home directory sits on the host. Every tool that has to name a
location uses this module rather than editing a string by hand:

* :func:`workspace_label` -- the workspace as a short, non-absolute label;
* :func:`holds_host_path` / :func:`withholds` / :func:`public_cause` --
  withhold an error's text when it can hold such a path or a secret-shaped value;
* :func:`config_value` -- a value of ``mind-mem.json`` in a reply or an error: only a plain name is shown;
* :func:`redacted_cause` -- an error's text for the local log and the printed log of an apply, with no secret-shaped value;
* :func:`redact_host_paths` -- rewrite any text so that the resolved forms of
  paths the caller supplied come back in the caller's OWN spelling, the
  workspace becomes workspace-relative, and ``$HOME`` becomes ``~``.

Pure functions: no I/O beyond reading ``$HOME`` and no logging, so a flag-off
probe may call them freely. The secret detectors load with the first error text.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, overload

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .compliance.detectors import Detector

__all__ = [
    "VALUE_NOT_SHOWN",
    "config_value",
    "root_label",
    "holds_host_path",
    "public_cause",
    "redact_host_paths",
    "redacted_cause",
    "supplied_pairs",
    "withholds",
    "workspace_label",
]

# A path is only "that path" when the next character cannot extend a path
# component, so ``/a/ws`` does not match inside ``/a/ws-other``.
_END = r"(?![\w.\-])"

# An absolute path in free text: POSIX, ``~``, a drive letter or UNC, at the start or after a character that
# cannot belong to a relative path. ``a/b`` and ``https://host`` do not match.
_HOST_PATH = re.compile(r"(?:^|[^\w.~/\\-])(?:~?/[^\s/]|~\\|[A-Za-z]:[\\/]|\\\\\w)")


def holds_host_path(text: str) -> bool:
    """True when *text* holds something that reads as an absolute host path."""
    return _HOST_PATH.search(text) is not None


#: What Python writes when a text is no number. It repeats the text, which can be any stored or configured value.
_NO_NUMBER = re.compile(r"invalid literal for \w+\(\)|could not convert string to ")


def _secret_detectors() -> tuple[Detector, ...]:
    from .compliance.detectors import CATEGORY_SECRET, registered_detectors

    return tuple(found for found in registered_detectors() if found.category == CATEGORY_SECRET)


def withholds(text: str) -> bool:
    """True when *text* may not reach a caller: an absolute host path, a secret-shaped value or a refused number is in it."""
    from .compliance.detectors import scan_text

    return holds_host_path(text) or _NO_NUMBER.search(text) is not None or bool(scan_text(text, _secret_detectors()))


def public_cause(exc: BaseException) -> str:
    """``Type: text`` of *exc* for a published record; the type alone when :func:`withholds` the text."""
    name, text = type(exc).__name__, str(exc)
    return name if not text or withholds(text) else f"{name}: {text}"


#: What a reply says in place of a configuration value that is no plain name; the text around it names the field.
VALUE_NOT_SHOWN = "<value not shown>"
_PLAIN_NAME = re.compile(r"[A-Za-z0-9_-]{1,40}")


def config_value(value: object) -> str:
    """A value of ``mind-mem.json`` as a reply or an error may show it: a plain name, else :data:`VALUE_NOT_SHOWN`.

    An operator can put a key or a DSN into the wrong field, so any other text stays on the server.
    """
    text = str(value)
    return text if _PLAIN_NAME.fullmatch(text) and not withholds(text) else VALUE_NOT_SHOWN


@overload
def config_number(config: Mapping[str, Any], key: str, default: float) -> float: ...
@overload
def config_number(config: Mapping[str, Any], key: str, default: int, kind: type[int]) -> int: ...


def config_number(config: Mapping[str, Any], key: str, default: float, kind: type[float] | type[int] = float) -> float:
    """The number at *key* of a settings block. A wrong value is an error that names the key, by the rule of :func:`config_value`."""
    value = config.get(key, default)
    try:
        return kind(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"the setting {key!r} must be a number, not {config_value(value)}") from None


def root_label(path: str) -> str:
    """A configured folder as a reply may name it: its last part, by the rule of :func:`config_value`, never its path."""
    return config_value(workspace_label(path))


def redacted_cause(exc: BaseException, workspace: str) -> str:
    """``Type: text`` of *exc* for the local log: paths relative to *workspace*, each secret-shaped value replaced."""
    from .compliance.redaction import MODE_REDACT, redact

    text = redact_host_paths(f"{type(exc).__name__}: {exc}", workspace=workspace)
    return redact(text, mode=MODE_REDACT, detectors=_secret_detectors()).text


def workspace_label(workspace: str) -> str:
    """The workspace's directory name -- never the absolute path."""
    return os.path.basename(str(workspace).rstrip("/\\")) or "."


def supplied_pairs(*supplied: str) -> dict[str, str]:
    """``{host spelling: caller spelling}`` for each path the caller passed.

    Both the ``~``-expanded and the fully resolved forms map back to the
    caller's own text, so a message built from either is echoed exactly as
    supplied (trailing slashes, ``//`` and ``~`` included).
    """
    out: dict[str, str] = {}
    for raw in supplied:
        if not isinstance(raw, str) or not raw:
            continue
        expanded = os.path.expanduser(raw)
        for form in (expanded, os.path.realpath(expanded)):
            if form and form != raw:
                out[form.rstrip("/") or form] = raw
    return out


def _forms(path: str) -> list[str]:
    seen: list[str] = []
    plain = (str(path), os.path.realpath(str(path)))
    for form in (*plain, *(form.replace("\\", "\\\\") for form in plain)):  # an OS error quotes a path by repr()
        form = form.rstrip("/")
        if len(form) > 1 and form not in seen:
            seen.append(form)
    return seen


def _literal(text: str) -> Callable[[re.Match[str]], str]:
    """A re.sub replacement that inserts *text* verbatim (no backslash or group expansion)."""
    return lambda _m: text


def redact_host_paths(
    text: str,
    *,
    workspace: str | None = None,
    supplied: Mapping[str, str] | None = None,
) -> str:
    """Return *text* with absolute host paths removed.

    Order matters and is deliberate: caller-supplied paths first (they are
    echoed verbatim), then the workspace (becomes workspace-relative; the bare
    root becomes ``.``), then ``$HOME`` (becomes ``~``).
    """
    if not text:
        return text
    out = text
    for host, mine in sorted((supplied or {}).items(), key=lambda kv: -len(kv[0])):
        if not host or host == "/":
            continue
        keep = mine if mine.endswith("/") else mine + "/"
        out = re.sub(re.escape(host) + "/", _literal(keep), out)
        out = re.sub(re.escape(host) + _END, _literal(mine), out)
    if workspace:
        for form in sorted(_forms(workspace), key=len, reverse=True):
            out = re.sub(re.escape(form) + "/", "", out)
            out = re.sub(re.escape(form) + _END, ".", out)
    home = os.path.expanduser("~")
    if home and home != "~":
        for form in sorted(_forms(home), key=len, reverse=True):
            out = re.sub(re.escape(form) + _END, "~", out)
    return out
