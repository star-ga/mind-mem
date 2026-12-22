"""Start-up file of the package surface audit for child Python processes.

A child finds this file first when this folder leads its PYTHONPATH. When the
audit log variable is set, it installs the audit hook of
``scripts/package_surface_runtime.py`` before anything else runs, and then runs
the ``sitecustomize`` that it shadows, if there is one, so the child starts as
it would without it.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name: str, path: str) -> object:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[name] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


if os.environ.get("MIND_MEM_SURFACE_AUDIT_LOG"):
    runtime = sys.modules.get("package_surface_runtime") or _load(
        "package_surface_runtime", os.path.join(os.path.dirname(_HERE), "package_surface_runtime.py")
    )
    runtime.install()  # type: ignore[attr-defined]

_shadowed = importlib.machinery.PathFinder.find_spec(
    "sitecustomize", [p for p in sys.path if os.path.realpath(p or os.curdir) != os.path.realpath(_HERE)]
)
if _shadowed is not None and _shadowed.origin and os.path.realpath(_shadowed.origin) != os.path.realpath(__file__):
    _module = importlib.util.module_from_spec(_shadowed)
    _shadowed.loader.exec_module(_module)  # type: ignore[union-attr]
