"""The native library and the Python path give the same categories, and an incomplete library is not used."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from mind_mem import category_distiller, mind_ffi
from mind_mem.category_distiller import CategoryDistiller
from mind_mem.mind_ffi import MindMemKernel

SOURCE = Path(__file__).resolve().parents[1] / "lib" / "kernels.c"


def _build(source: Path, target: Path) -> Path:
    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if compiler is None:
        pytest.skip("no C compiler on this machine")
    built = subprocess.run(
        [compiler, "-std=c99", "-O2", "-shared", "-fPIC", "-o", str(target), str(source), "-lm"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    if built.returncode != 0 and "windows" in built.stderr.lower():
        pytest.skip("this C compiler builds no such library here")
    assert built.returncode == 0, built.stderr
    return target


@pytest.fixture(scope="module")
def kernel(tmp_path_factory) -> MindMemKernel:
    return MindMemKernel(str(_build(SOURCE, tmp_path_factory.mktemp("native") / "libmindmem.so")))


def _blocks() -> list[dict]:
    """A block below, at and above the threshold for each category, by words and by tags, and one of no category."""
    blocks: list[dict] = [{"_id": "D-0", "Statement": "zzz"}]
    for words in CategoryDistiller().categories.values():
        for count in (1, 2, 3):
            blocks.append({"_id": f"D-{len(blocks)}", "Statement": " ".join(words[:count])})
        blocks.append({"_id": f"D-{len(blocks)}", "Statement": "x", "Tags": words[0]})
        blocks.append({"_id": f"D-{len(blocks)}", "Statement": "x", "Tags": [words[0], words[1]]})
    return blocks


def test_both_paths_give_the_same_categories(kernel: MindMemKernel, monkeypatch) -> None:
    monkeypatch.setattr(category_distiller, "_mind_ffi", kernel)
    distiller, blocks = CategoryDistiller(), _blocks()
    native = distiller._batch_categorize_mind(blocks)
    python: dict[str, list[dict]] = {}
    for block in blocks:
        for category in distiller.categorize_block(block):
            python.setdefault(category, []).append(block)
    assert native == python


def test_a_score_that_meets_the_threshold_counts(kernel: MindMemKernel, monkeypatch) -> None:
    monkeypatch.setattr(category_distiller, "_mind_ffi", kernel)
    distiller = CategoryDistiller(extra_categories={"exact": ["quasar", "nebula"]})
    block = {"_id": "D-1", "Statement": "quasar nebula"}
    assert distiller.categorize_block(block) == ["exact"]
    assert list(distiller._batch_categorize_mind([block])) == ["exact"]


def test_a_library_without_a_function_is_refused_and_the_python_path_runs(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "part.c"
    source.write_text("void rrf_fuse(void) {}\nint mindmem_" + "protected(void) { return 0; }\n", encoding="utf-8")
    part = _build(source, tmp_path / "libmindmem.so")
    with pytest.raises(OSError, match="lacks .*category_affinity"):
        MindMemKernel(str(part))
    monkeypatch.setattr(mind_ffi, "_LIB_SEARCH_PATHS", [part])
    binding = mind_ffi.load_kernels()
    assert (binding.native, binding.backend) == (None, "python")


def test_each_function_of_the_library_is_declared(kernel: MindMemKernel) -> None:
    from mind_mem.mind_ffi import _FUNCTIONS

    for name, (arguments, _result) in _FUNCTIONS.items():
        assert list(getattr(kernel._lib, name).argtypes) == arguments
