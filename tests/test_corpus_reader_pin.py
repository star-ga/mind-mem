# Copyright 2026 STARGA, Inc.
"""Pin: code in ``src/mind_mem`` reads a corpus file only with a reader that came from a started store.

``parse_file`` is used only in the parser, the stores, the factory and the seam
(``storage/corpus_files.py``), which give each walk its reader after the store
starts; ``parse_bytes`` (the parse of bytes already read and looked at) only in
the parser, the encrypted store and the seam; every other reader takes ``start_reader`` (reader S) or ``reader_of``
(reader D). Names are resolved by module and name (see ``tests/_pin_resolver.py``).
Fail-closed, with no tunable: a new use outside the allowed files and the class N
rows fails the build until it has a row.
"""

from __future__ import annotations

import ast
import shutil
import sys
from pathlib import Path

import pytest
from _pin_resolver import Resolver, reflective_calls, violations

import mind_mem

SRC = Path(mind_mem.__file__).resolve().parent
MODULE, NAME = "mind_mem.block_parser", "parse_file"
ALLOWED = frozenset({"block_parser.py", "storage/__init__.py", "storage/corpus_files.py"})
#: The files that parse bytes they read themselves: the encrypted store and its id lookup decrypt them, the seam looks
#: at their header.
BYTES_ALLOWED = frozenset({"block_parser.py", "block_store_encrypted.py", "sealed_ids.py", "storage/corpus_files.py"})
#: Class N rows ``(file, function)``: a reader of a file that is never a corpus file. None outside the allowed files today
#: (``block_parser.main`` parses one file that the operator names, in an allowed file).
CLASS_N: frozenset[tuple[str, str]] = frozenset()
#: Each ``import_module`` with a computed name of today: the module it can load is not resolvable, so each one has a row.
COMPUTED_IMPORTS = {
    ("api/grpc_server.py", "handle_governance"): "loads the module of a governance tool from a fixed dispatch table",
    ("compliance/detectors.py", "load_external_detector"): "loads the external detector module that the operator names",
    ("mcp/infra/__init__.py", "__getattr__"): "lazy export of an infra module from the fixed _EXPORTS table",
}
ROWS = CLASS_N | frozenset(COMPUTED_IMPORTS)
#: Each ``type(e)(...)`` / ``e.__class__(...)`` call of today, with the class it builds. A new one fails until it has a row.
REFLECTIVE = {
    ("init_workspace.py", "_validate_config", "type(default)"): "the int or float type of a config default",
    ("mcp/infra/raised_errors.py", "_guarded", "type(error)"): "the error type of the MCP library, raised again with a public text",
}


def test_parse_file_is_used_only_by_the_seam_the_stores_and_the_parser() -> None:
    assert violations(SRC, MODULE, NAME, ALLOWED, ROWS) == {}, "read a corpus file through storage.corpus_files"


def test_parse_bytes_is_used_only_by_the_seam_the_encrypted_store_and_the_parser() -> None:
    assert violations(SRC, MODULE, "parse_bytes", BYTES_ALLOWED, ROWS) == {}, "parse corpus bytes through storage.corpus_files"


@pytest.mark.parametrize(("name", "allowed"), [("parse_file", ALLOWED), ("parse_bytes", BYTES_ALLOWED)])
def test_the_allowed_files_still_use_the_reader(name: str, allowed: frozenset[str]) -> None:
    resolver = Resolver(SRC, MODULE, name)
    for rel in allowed - {"block_parser.py"}:
        mod = "mind_mem." + rel.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
        assert resolver.hits(mod), rel


def test_each_reflective_construction_has_a_row() -> None:
    assert reflective_calls(SRC) == set(REFLECTIVE)


PLANTED = {
    "direct": "from .block_parser import parse_file\nparse_file(p)\n",
    "import alias": "from .block_parser import parse_file as pf\npf(p)\n",
    "assignment alias": "from . import block_parser\nread = block_parser.parse_file\n",
    "conditional alias": "from . import block_parser\nread = block_parser.parse_file if x else None\n",
    "tuple alias": "from . import block_parser as bp\nread, other = bp.parse_file, 1\n",
    "default argument": "from . import block_parser as bp\ndef f(read=bp.parse_file):\n    return read(p)\n",
    "dict value": "from . import block_parser as bp\nTABLE = {'r': bp.parse_file}\n",
    "list value": "from . import block_parser as bp\nTABLE = [bp.parse_file]\n",
    "module attribute": "from mind_mem import block_parser\nblock_parser.parse_file(p)\n",
    "star import": "from .block_parser import *\nparse_file(p)\n",
    "getattr by name": "from . import block_parser as bp\ngetattr(bp, 'parse_file')(p)\n",
    "vars": "from . import block_parser as bp\nvars(bp)['parse_file'](p)\n",
    "computed getattr": "from . import block_parser as bp\ngetattr(bp, name)(p)\n",
    "string constant": "import operator\nfrom . import block_parser as bp\noperator.attrgetter('parse_file')(bp)(p)\n",
    "local def": "def parse_file(path):\n    return []\n",
    "dunder dict": "from . import block_parser as bp\nbp.__dict__[name](p)\n",
    "computed name on import_module": "import importlib\ngetattr(importlib.import_module('mind_mem.block_parser'), 'parse' + '_file')(p)\n",
    "dunder dict of __import__": "__import__('mind_mem.block_parser', fromlist=['x']).__dict__['parse' + '_file'](p)\n",
    "attribute of a relative import_module": "import importlib\nimportlib.import_module('.block_parser', 'mind_mem').parse_file(p)\n",
    "attribute of sys.modules[...]": "import sys\nsys.modules['mind_mem.block_parser'].parse_file(p)\n",
    "attribute of sys.modules.get(...)": "import sys\nsys.modules.get('mind_mem.block_parser').parse_file(p)\n",
    "computed getattr on sys.modules[...]": "import sys\ngetattr(sys.modules['mind_mem.block_parser'], 'parse' + '_file')(p)\n",
    "attribute of an imported modules mapping": "from sys import modules\nmodules['mind_mem.block_parser'].parse_file(p)\n",
    "dotted import": "import mind_mem.block_parser\nmind_mem.block_parser.parse_file(p)\n",
    "dotted import in a function": "def f(p):\n    import mind_mem.block_parser\n    return mind_mem.block_parser.parse_file(p)\n",
    "package attribute chain": "import mind_mem\nmind_mem.block_parser.parse_file(p)\n",
    "computed getattr on a dotted module": "import mind_mem.block_parser\ngetattr(mind_mem.block_parser, name)(p)\n",
    "module assigned to a name": "from . import block_parser\nm = block_parser\nm.parse_file(p)\n",
    "module in a conditional": "from . import block_parser\nm = block_parser if x else None\nm.parse_file(p)\n",
    "module in a dict value": "from . import block_parser\nD = {'k': block_parser}\nD['k'].parse_file(p)\n",
    "module in a list": "from . import block_parser\nL = [block_parser]\nL[0].parse_file(p)\n",
    "alias of a module alias": "from . import block_parser\nm = block_parser\nn = m or None\nn.parse_file(p)\n",
    "module alias in a function": "def f(p, ws):\n    from . import block_parser\n    m = block_parser\n    return m.parse_file(p)\n",
    "dotted module assigned to a name": "import mind_mem.block_parser\nm = mind_mem.block_parser\nm.parse_file(p)\n",
    "package assigned then an attribute chain": "import mind_mem\npk = mind_mem\npk.block_parser.parse_file(p)\n",
    "__import__ then the attribute chain": "__import__('mind_mem.block_parser').block_parser.parse_file(p)\n",
    "__import__ of the package then the chain": "__import__('mind_mem').block_parser.parse_file(p)\n",
    "__import__ assigned to a name": "pk = __import__('mind_mem.block_parser')\npk.block_parser.parse_file(p)\n",
}


def _planted_tree(tmp_path: Path, files: dict[str, str]) -> Path:
    tree = tmp_path / "mind_mem"
    shutil.copytree(SRC, tree, ignore=shutil.ignore_patterns("__pycache__"))
    for name, text in files.items():
        (tree / name).write_text(text, encoding="utf-8")
    return tree


@pytest.mark.parametrize("label", sorted(PLANTED))
def test_control_each_planted_form_is_found(tmp_path, label) -> None:
    tree = _planted_tree(tmp_path, {"planted.py": PLANTED[label]})
    assert "planted.py" in violations(tree, MODULE, NAME, ALLOWED, ROWS), f"the pin misses a planted {label}"


def test_control_a_re_export_is_followed_to_its_use_in_another_module(tmp_path) -> None:
    tree = _planted_tree(
        tmp_path,
        {"planted_a.py": "from .block_parser import parse_file as read\n", "planted_b.py": "from .planted_a import read\nread(p)\n"},
    )
    found = violations(tree, MODULE, NAME, ALLOWED, ROWS)
    assert set(found) == {"planted_a.py", "planted_b.py"}


def test_control_a_dotted_alias_is_followed_to_its_use_in_another_module(tmp_path) -> None:
    tree = _planted_tree(
        tmp_path,
        {
            "planted_a.py": "import mind_mem.block_parser\nread = mind_mem.block_parser.parse_file\n",
            "planted_b.py": "from .planted_a import read\nread(p)\n",
        },
    )
    assert set(violations(tree, MODULE, NAME, ALLOWED, ROWS)) == {"planted_a.py", "planted_b.py"}


def test_control_a_module_alias_is_followed_to_its_use_in_another_module(tmp_path) -> None:
    tree = _planted_tree(
        tmp_path,
        {"planted_a.py": "from . import block_parser\nM = block_parser\n", "planted_b.py": "from .planted_a import M\nM.parse_file(p)\n"},
    )
    assert "planted_b.py" in violations(tree, MODULE, NAME, ALLOWED, ROWS)


@pytest.mark.parametrize(
    ("call", "module"),
    [
        ("__import__('mind_mem.block_parser')", "mind_mem"),  # Python returns the top package
        ("__import__('mind_mem.block_parser', fromlist=['x'])", "mind_mem.block_parser"),
        ("__import__('mind_mem.block_parser', None, None, ('parse_file',))", "mind_mem.block_parser"),
        ("__import__('mind_mem.block_parser', fromlist=[])", "mind_mem"),
        ("__import__('block_parser', globals(), None, [], 1)", "mind_mem.block_parser"),
    ],
)
def test_the_resolver_models_dunder_import_as_python_runs_it(call, module) -> None:
    from _pin_resolver import _receiver_module

    node = ast.parse(call, mode="eval").body
    assert _receiver_module(node, {}, "mind_mem.planted", {"mind_mem", "mind_mem.block_parser"}) == {module}


def test_control_an_alias_in_one_module_does_not_pin_the_same_bare_name_elsewhere(tmp_path) -> None:
    """Resolution is by module and name: a ``read = parse_file`` in one file is not each ``read`` of the package."""
    tree = _planted_tree(
        tmp_path,
        {
            "planted_a.py": "def g():\n    from .block_parser import parse_file\n    read = parse_file\n",
            "planted_c.py": "def read(p):\n    return p\nread(1)\n",
        },
    )
    assert "planted_c.py" not in violations(tree, MODULE, NAME, ALLOWED, ROWS)


def test_control_a_direct_read_planted_in_a_copy_of_the_package_fails_the_pin(tmp_path, monkeypatch) -> None:
    tree = _planted_tree(tmp_path, {})
    path = tree / "lint.py"
    path.write_text(
        path.read_text(encoding="utf-8")
        + "\n\ndef planted(ws):\n    from .block_parser import parse_file\n\n    return parse_file(ws + '/decisions/DECISIONS.md')\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys.modules[__name__], "SRC", tree)
    assert set(violations(tree, MODULE, NAME, ALLOWED, ROWS)) == {"lint.py"}


def test_control_a_planted_reflective_construction_fails(tmp_path) -> None:
    tree = _planted_tree(
        tmp_path,
        {"planted.py": "def f(store, ws):\n    return type(store)(ws)\n", "planted2.py": "def g(s, ws):\n    return s.__class__(ws)\n"},
    )
    extra = reflective_calls(tree) - set(REFLECTIVE)
    assert {(f, fn) for f, fn, _t in extra} == {("planted.py", "f"), ("planted2.py", "g")}
