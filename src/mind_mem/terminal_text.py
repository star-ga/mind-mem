# Copyright 2026 STARGA, Inc.
"""Text that a command prints reaches the terminal as text: no stored control character acts on it.

A stored block can hold an escape sequence that clears the screen, writes the
clipboard or paints over what stands above it. :func:`plain_output` puts one
filter in front of ``stdout`` and ``stderr`` of a command, so no print can
forget it. Each control character is shown as its escape (``\\u001b``), which
is also valid inside of a JSON or YAML string. The colours of the command
itself go through :func:`styled`. Standard library only.
"""

from __future__ import annotations

import contextlib
import os
import re
import sys
from collections.abc import Iterator
from typing import Any

#: Control characters except tab and line end, a carriage return that ends no line, and the signs that turn the
#: reading direction, which can show a line in another order than it is stored.
_ACTS = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]|\r(?!\n)")
#: Stands for the escape character of the command's own colours until the filter writes them. New for each process, so
#: that no stored text can hold it.
_OWN = f"<{os.urandom(16).hex()}>"


def plain(text: str) -> str:
    """*text* with each acting character as its ``\\uXXXX`` escape."""
    return _ACTS.sub(lambda found: f"\\u{ord(found.group()):04x}", text)


def styled(text: str, *codes: str) -> str:
    """*text* in the colours *codes* (such as ``"1"`` or ``"31"``)."""
    escape = _OWN if isinstance(sys.stdout, _PlainStream) else "\x1b"
    return "".join(f"{escape}[{code}m" for code in codes) + text + f"{escape}[0m"


class _PlainStream:
    """*stream*, with every written text through :func:`plain`; anything else is asked of the stream itself."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    def write(self, text: str) -> int:
        self._stream.write("\x1b".join(plain(part) for part in text.split(_OWN)))
        return len(text)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def exact(self) -> Any:
        """The stream for a text that is asked for as stored; a terminal still gets it filtered."""
        return self if self._stream.isatty() else self._stream

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _filtered(stream: Any) -> Any:
    return _PlainStream(stream) if stream and not isinstance(stream, _PlainStream) else stream


@contextlib.contextmanager
def plain_output() -> Iterator[None]:
    """Filter what the body prints on ``stdout`` and ``stderr``. Also a decorator of a command's ``main``."""
    before = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _filtered(before[0]), _filtered(before[1])
    try:
        yield
    finally:
        sys.stdout, sys.stderr = before


def write_exact(text: str) -> None:
    """Write a stored text to ``stdout`` as it is, for a file or a pipe; a terminal gets it filtered."""
    out: Any = sys.stdout
    (out.exact() if isinstance(out, _PlainStream) else out).write(text)


__all__ = ["plain", "plain_output", "styled", "write_exact"]
