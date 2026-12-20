"""The command and environment of a child interpreter that runs a module.

Every place where mind-mem starts a Python child to run one of its own
modules (the auto-update refresh worker, the pip upgrade, the validator and
the intelligence scan of a governed apply, each scheduled job) builds its
command here, and nowhere else. ``tests/test_module_spawn_pin.py`` fails on
a spawn of a module that does not.

Why one helper. ``python -m <module>`` puts the working directory of the
child first on ``sys.path``. A ``mind_mem/`` (or ``pip/``) folder in that
directory then shadows the installed package, and its code runs as the user.
The working directory of a child is the one of its parent: the folder in
which the user typed ``mm``, or the project folder in which an agent host
started the server. So:

* ``-P`` keeps the working directory off ``sys.path`` (Python 3.11 and
  later; the project needs 3.11). Never ``-I``: it also drops
  ``PYTHONPATH`` and the user site, and a ``pip install --user`` copy or a
  source checkout then does not import.
* ``PYTHONPATH`` starts with the folder that holds the imported
  ``mind_mem`` package (``site-packages``, or ``src`` of a checkout), so
  the child imports the same package as its parent. Only an absolute entry
  of the inherited ``PYTHONPATH`` is kept: an empty entry means the working
  directory, and ``.`` or any other relative entry is read from it.
* The working directory is not changed: a relative workspace argument
  must keep its meaning.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping
from typing import NamedTuple

#: The interpreter flag that keeps the working directory off ``sys.path``.
SAFE_PATH_FLAG = "-P"

_MODULE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\Z")


class ModuleCommand(NamedTuple):
    """The argv and the environment of one child interpreter."""

    argv: list[str]
    env: dict[str, str]


def package_parent() -> str:
    """The folder that holds the imported ``mind_mem`` package."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def child_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """A copy of *env* (default: this process) whose ``PYTHONPATH`` is :func:`package_parent`, then its absolute entries."""
    result = dict(os.environ if env is None else env)
    root = package_parent()
    rest = [entry for entry in result.get("PYTHONPATH", "").split(os.pathsep) if os.path.isabs(entry) and entry != root]
    result["PYTHONPATH"] = os.pathsep.join([root, *rest])
    return result


def module_command(module: str, *args: str, env: Mapping[str, str] | None = None) -> ModuleCommand:
    """``[sys.executable, "-P", "-m", module, *args]`` and the environment to run it with.

    Raises :class:`ValueError` when *module* is not a dotted module name.
    """
    if not _MODULE_RE.match(module):
        raise ValueError(f"not a module name: {module!r}")
    return ModuleCommand([sys.executable, SAFE_PATH_FLAG, "-m", module, *args], child_env(env))
