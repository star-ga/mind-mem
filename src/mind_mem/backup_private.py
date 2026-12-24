# Copyright 2026 STARGA, Inc.
"""What keeps the text of a backup or an export private: files that only their owner reads, and a config without passwords."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from .operator_text import redact_dsn, redact_one_dsn

__all__ = ["config_for_archive", "open_owner_only"]

_SECRET_KEY = re.compile(r"(?:^|_)(?:password|passphrase|secret|token|api_key)$", re.IGNORECASE)
_URL = re.compile(r"[a-z][a-z0-9+.\-]*://", re.IGNORECASE)


def open_owner_only(path: str, flags: int) -> int:
    """An ``opener`` for :func:`open`: a file that it creates or empties has mode 0600, whatever the umask is."""
    fd = os.open(path, flags | getattr(os, "O_BINARY", 0), 0o600)
    if hasattr(os, "fchmod"):  # the file was there: its mode is one of an earlier run
        os.fchmod(fd, 0o600)
    return fd


def _masked(value: Any, name: str, at: str, found: list[str], is_dsn: bool = False) -> Any:
    is_dsn = is_dsn or name.endswith("dsn") or name == "replicas"
    if isinstance(value, dict):
        return {key: _masked(item, str(key), f"{at}.{key}" if at else str(key), found, is_dsn) for key, item in value.items()}
    if isinstance(value, list):
        return [_masked(item, "", f"{at}[{index}]", found, is_dsn) for index, item in enumerate(value)]
    if not isinstance(value, str) or not value:
        return value
    if _SECRET_KEY.search(name):
        masked = "***"
    elif is_dsn or _URL.match(value):
        masked = redact_one_dsn(value)
    else:
        return value
    if masked != value:
        found.append(at)
    return masked


def config_for_archive(path: str) -> tuple[bytes, list[str]]:
    """The bytes of the config *path* for an archive, and the names of the settings whose secret is masked in them.

    A config with no secret goes in byte for byte. The live file is only read."""
    with open(path, "rb") as handle:
        raw = handle.read()
    found: list[str] = []
    try:
        masked = _masked(json.loads(raw), "", "", found)
    except (ValueError, RecursionError):  # no JSON: what the text shows of a connection string is masked
        text = raw.decode("utf-8", "surrogateescape")
        return (raw, []) if (safe := redact_dsn(text)) == text else (safe.encode("utf-8", "surrogateescape"), [os.path.basename(path)])
    return (json.dumps(masked, indent=2) + "\n").encode("utf-8") if found else raw, found
