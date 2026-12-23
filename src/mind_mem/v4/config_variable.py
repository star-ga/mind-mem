"""``MIND_MEM_CONFIG`` names a file that holds no usable config.

The variable is an explicit order: read the feature switches from this file.
When the file is missing, is a folder, cannot be read or holds no JSON object,
every switch reads as off, the ones that protect data included (redaction, the
tenant key, provenance). So a start refuses instead of running without them.

* A server and a command of the package refuse the start: :func:`require_usable`
  raises, :func:`exit_unless_usable` prints one ``ERROR:`` line and exits 1.
* ``mind-mem-init`` warns (:func:`warn_unless_usable`): it can be the command
  that makes the file.
* ``mm doctor`` runs and reports the failed check ``config_variable``.

An empty variable is the same as no variable: the search order goes on to the
config of the workspace.

Copyright STARGA, Inc.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from ..file_share import read_text
from ..path_redact import public_cause

VARIABLE = "MIND_MEM_CONFIG"
#: What the line says after the fault: the effect and the repair.
ADVICE = "Every v4 feature switch would read as off. Name a file with a JSON object, or unset the variable."


class ConfigVariableError(RuntimeError):
    """``MIND_MEM_CONFIG`` is set and names no usable config file."""


def problem_of(path: Path) -> str:
    """What is wrong with the config file *path*, in a few words, or ``""``. Holds no path and no content of the file."""
    if path.is_dir():
        return "is a folder"
    try:
        data = json.loads(read_text(path))
    except FileNotFoundError:
        return "does not exist"
    except (OSError, ValueError, RecursionError) as exc:
        return f"{'cannot be read' if isinstance(exc, OSError) else 'holds no valid JSON'} ({public_cause(exc)})"
    return "" if isinstance(data, dict) else "holds no JSON object"


def problem() -> str:
    """What is wrong with the file that ``MIND_MEM_CONFIG`` names, with the variable and the path; ``""`` when nothing is."""
    named = os.environ.get(VARIABLE)
    fault = problem_of(Path(named)) if named else ""
    return f"{VARIABLE} names {named!r}, which {fault}" if fault else ""


def require_usable() -> None:
    """The first step of a server start: raise :class:`ConfigVariableError` when the variable names no usable config."""
    if fault := problem():
        raise ConfigVariableError(f"{fault}. {ADVICE}")


def exit_unless_usable() -> None:
    """The first step of a command: the ``ERROR:`` line on stderr and exit status 1 in place of a traceback."""
    if fault := problem():
        print(f"ERROR: {fault}. {ADVICE}", file=sys.stderr)
        raise SystemExit(1)


def warn_unless_usable() -> None:
    """The same line as a warning, for the command that can make the file."""
    if fault := problem():
        print(f"WARNING: {fault}. {ADVICE}", file=sys.stderr)
