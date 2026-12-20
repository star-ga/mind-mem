# Copyright 2026 STARGA, Inc.
"""Pin: the plain Markdown store is built only by the store factory and inside the encrypted store.

Every other reader takes its store from :func:`mind_mem.storage.get_block_store`
or :func:`mind_mem.storage.corpus_store`, so a failed encrypted start can never
be passed by a plain store built on the side. The walk resolves names, not only
the literal: an import alias, an assignment alias, a module attribute
(``block_store.MarkdownBlockStore``), a ``getattr`` by name and a subclass (in any
module) are each the class. Any use of such a name other than an ``isinstance``
or ``issubclass`` check or a type annotation counts as a construction, because a
reference passed as a value (``functools.partial``, a factory table) constructs
later. Fail-closed: a construction outside the allowed files fails the build,
with no tunable.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
from _pin_resolver import Resolver, violations
from test_corpus_reader_pin import COMPUTED_IMPORTS

import mind_mem

SRC = Path(mind_mem.__file__).resolve().parent
MODULE, CLASS = "mind_mem.block_store", "MarkdownBlockStore"
ALLOWED = frozenset({"storage/__init__.py", "block_store_encrypted.py"})


def _violations(src: Path) -> dict:
    return violations(src, MODULE, CLASS, ALLOWED | {"block_store.py"}, frozenset(COMPUTED_IMPORTS), exempt_checks=True)


def uses(source: str, tmp_path: Path) -> list:
    """The hits of *source* planted as one module of a copy of the package."""
    tree = tmp_path / "mind_mem"
    if not tree.exists():
        shutil.copytree(SRC, tree, ignore=shutil.ignore_patterns("__pycache__"))
    (tree / "planted.py").write_text(source, encoding="utf-8")
    return _violations(tree).get("planted.py", [])


def test_the_plain_store_is_built_only_by_the_factory_and_the_encrypted_store() -> None:
    assert _violations(SRC) == {}, "build the store through mind_mem.storage.get_block_store or corpus_store"


def test_the_allowed_files_still_hold_their_constructions() -> None:
    """The pin is not vacuous: the two allowed files construct the class today."""
    resolver = Resolver(SRC, MODULE, CLASS, exempt_checks=True)
    for rel in ALLOWED:
        assert resolver.hits("mind_mem." + rel.removesuffix(".py").removesuffix("/__init__").replace("/", ".")), rel


PLANTED = {
    "direct": "from mind_mem.block_store import MarkdownBlockStore\nMarkdownBlockStore(ws)\n",
    "import alias": "from mind_mem.block_store import MarkdownBlockStore as Plain\nPlain(ws)\n",
    "assignment alias": "from .block_store import MarkdownBlockStore\nStore = MarkdownBlockStore\nStore(ws)\n",
    "module attribute": "from mind_mem import block_store\nblock_store.MarkdownBlockStore(ws)\n",
    "getattr by name": "import mind_mem.block_store as bs\ngetattr(bs, 'MarkdownBlockStore')(ws)\n",
    "subclass": "from mind_mem.block_store import MarkdownBlockStore\nclass Mine(MarkdownBlockStore):\n    pass\nMine(ws)\n",
    "partial": "import functools\nfrom mind_mem.block_store import MarkdownBlockStore\nmake = functools.partial(MarkdownBlockStore)\n",
    "vars": "from mind_mem import block_store\nvars(block_store)['MarkdownBlockStore'](ws)\n",
    "computed getattr": "from mind_mem import block_store\ngetattr(block_store, name)(ws)\n",
    "computed name on import_module": (
        "import importlib as il\nn = 'Markdown' + 'BlockStore'\ngetattr(il.import_module('mind_mem.block_store'), n)(ws)\n"
    ),
    "dunder dict of __import__": "__import__('mind_mem.block_store', fromlist=['x']).__dict__['Markdown' + 'BlockStore'](ws)\n",
    "string constant": "import operator\nfrom mind_mem import block_store\noperator.attrgetter('MarkdownBlockStore')(block_store)(ws)\n",
    "local class": "class MarkdownBlockStore:\n    pass\nMarkdownBlockStore()\n",
    "conditional alias": "from mind_mem import block_store\nStore = block_store.MarkdownBlockStore if x else None\nStore(ws)\n",
    "attribute of sys.modules[...]": "import sys\nsys.modules['mind_mem.block_store'].MarkdownBlockStore(ws)\n",
    "attribute of sys.modules.get(...)": "import sys\nsys.modules.get('mind_mem.block_store').MarkdownBlockStore(ws)\n",
    "dotted import": "import mind_mem.block_store\nmind_mem.block_store.MarkdownBlockStore(ws)\n",
    "dotted import in a function": "def f(ws):\n    import mind_mem.block_store\n    return mind_mem.block_store.MarkdownBlockStore(ws)\n",
    "package attribute chain": "import mind_mem\nmind_mem.block_store.MarkdownBlockStore(ws)\n",
    "dotted import of the factory module": "import mind_mem.storage\nmind_mem.storage.MarkdownBlockStore(ws)\n",
    "module assigned to a name": "from . import block_store\nm = block_store\nm.MarkdownBlockStore(ws)\n",
    "module in a conditional": "from . import block_store\nm = block_store if x else None\nm.MarkdownBlockStore(ws)\n",
    "module in a dict value": "from . import block_store\nD = {'k': block_store}\nD['k'].MarkdownBlockStore(ws)\n",
    "module in a list": "from . import block_store\nL = [block_store]\nL[0].MarkdownBlockStore(ws)\n",
    "alias of a module alias": "from . import block_store\nm = block_store\nn = m or None\nn.MarkdownBlockStore(ws)\n",
    "module alias in a function": "def f(ws):\n    from . import block_store\n    m = block_store\n    return m.MarkdownBlockStore(ws)\n",
    "dotted module assigned to a name": "import mind_mem.block_store\nm = mind_mem.block_store\nm.MarkdownBlockStore(ws)\n",
    "package assigned then an attribute chain": "import mind_mem\npk = mind_mem\npk.block_store.MarkdownBlockStore(ws)\n",
    "__import__ then the attribute chain": "__import__('mind_mem.block_store').block_store.MarkdownBlockStore(ws)\n",
    "__import__ of the package then the chain": "__import__('mind_mem').block_store.MarkdownBlockStore(ws)\n",
    "__import__ assigned to a name": "pk = __import__('mind_mem.block_store')\npk.block_store.MarkdownBlockStore(ws)\n",
}


@pytest.mark.parametrize("label", sorted(PLANTED))
def test_control_each_planted_construction_is_found(tmp_path, label) -> None:
    assert uses(PLANTED[label], tmp_path), f"the pin misses a planted {label} construction"


def test_control_a_check_and_an_annotation_are_not_constructions(tmp_path) -> None:
    source = (
        "from mind_mem.block_store import MarkdownBlockStore\n"
        "def f(s: MarkdownBlockStore) -> MarkdownBlockStore:\n"
        "    return isinstance(s, MarkdownBlockStore)\n"
    )
    assert uses(source, tmp_path) == []


def test_control_a_planted_file_in_the_package_fails_the_pin(tmp_path, monkeypatch) -> None:
    """The whole walk goes red on a planted module, by a subclass in one module and a construction in another."""
    tree = tmp_path / "mind_mem"
    shutil.copytree(SRC, tree, ignore=shutil.ignore_patterns("__pycache__"))
    (tree / "planted_base.py").write_text(
        "from .block_store import MarkdownBlockStore\nclass Planted(MarkdownBlockStore):\n    pass\n", encoding="utf-8"
    )
    (tree / "planted_use.py").write_text("from .planted_base import Planted\nPlanted('.')\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "SRC", tree)
    assert set(_violations(tree)) == {"planted_base.py", "planted_use.py"}
