"""Start-up file of the package surface audit for child Python processes.

A child finds this file first when this folder leads its PYTHONPATH. When the
audit log variable is set, it installs the audit hook of
``scripts/package_surface_runtime.py`` before anything else runs, and then runs
the ``sitecustomize`` that it shadows, if there is one, so the child starts as
it would without it.
"""

from __future__ import annotations

import sys

_BEFORE = frozenset(sys.modules)  # what the child holds before this file imports anything

import importlib.machinery  # noqa: E402
import importlib.util  # noqa: E402
import os  # noqa: E402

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

# The hook keeps the modules it imported; the child imports its own, from its own
# path, as it would without this file. ``threading`` stays: a second copy of it
# would not know the running threads.
for _name in [n for n in sys.modules if n not in _BEFORE and n not in ("threading", "package_surface_runtime", "package_surface_programs")]:
    if str(getattr(sys.modules[_name], "__file__", "") or "").endswith(".py"):
        del sys.modules[_name]

_shadowed = importlib.machinery.PathFinder.find_spec(
    "sitecustomize", [p for p in sys.path if os.path.realpath(p or os.curdir) != os.path.realpath(_HERE)]
)
if _shadowed is not None and _shadowed.origin and os.path.realpath(_shadowed.origin) != os.path.realpath(__file__):
    _module = importlib.util.module_from_spec(_shadowed)
    _shadowed.loader.exec_module(_module)  # type: ignore[union-attr]
