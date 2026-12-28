"""Source-bound controls for the wheel/sdist integrity release gate."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import tarfile
import zipfile
from pathlib import Path

import pytest
from _built_project import CRITICAL, FOLDER, INFO, METADATA, make, record_of, sdist_members, wheel_members

_SCRIPT = Path(__file__).parents[1] / "scripts" / "check_built_integrity.py"
_SPEC = importlib.util.spec_from_file_location("check_built_integrity", _SCRIPT)
assert _SPEC and _SPEC.loader
gate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate)


def _source(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    return make(tmp_path), {rel: hashlib.sha256(data).hexdigest() for rel, data in CRITICAL.items()}


def _manifest(digests: dict[str, str], *, extra: dict[str, str] | None = None) -> bytes:
    files = dict(digests)
    if extra:
        files.update(extra)
    return json.dumps({"version": 1, "files": files}, sort_keys=True).encode() + b"\n"


def _with(members: dict[str, bytes], changes: dict[str, bytes | None]) -> dict[str, bytes]:
    """*members* with each change; ``None`` takes a member out."""
    return {name: data for name, data in {**members, **changes}.items() if data is not None}


def _archives(
    tmp_path: Path,
    source_digests: dict[str, str],
    *,
    manifest: bytes | None = None,
    wheel_files: dict[str, bytes | None] | None = None,
    sdist_files: dict[str, bytes | None] | None = None,
    omit_sdist: bool = False,
    duplicate_wheel_name: str | None = None,
    symlink_wheel_name: str | None = None,
) -> Path:
    dist = tmp_path / "dist"
    dist.mkdir()
    manifest = manifest or _manifest(source_digests)
    (tmp_path / "src" / "mind_mem" / "_integrity_manifest.json").write_bytes(_manifest(source_digests))
    wheel = dist / "mind_mem-1.0-py3-none-any.whl"
    wf = _with(wheel_members(manifest), wheel_files or {})
    wf.setdefault(f"{INFO}/RECORD", record_of(wf))
    with zipfile.ZipFile(wheel, "w") as zf:
        for name, data in wf.items():
            zf.writestr(name, data)
        if duplicate_wheel_name:
            zf.writestr(duplicate_wheel_name, b"duplicate")
        if symlink_wheel_name:
            link = zipfile.ZipInfo(symlink_wheel_name)
            link.external_attr = 0o120777 << 16
            zf.writestr(link, b"target")
    if not omit_sdist:
        sdist = dist / "mind_mem-1.0.tar.gz"
        with tarfile.open(sdist, "w:gz") as tf:
            for name in ("mind_mem-1.0/", "mind_mem-1.0/src/", "mind_mem-1.0/src/mind_mem/"):
                directory = tarfile.TarInfo(name)
                directory.type = tarfile.DIRTYPE
                tf.addfile(directory)
            for name, data in _with(sdist_members(manifest), sdist_files or {}).items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return dist


def test_realistic_wheel_and_sdist_pass(tmp_path: Path) -> None:
    source, digests = _source(tmp_path)
    report = gate.verify_dist(_archives(tmp_path, digests), source)
    assert report["status"] == "ok"
    assert [item["checked"] for item in report["archives"]] == [2, 2]
    assert report["critical_modules"] == ["recall.py", "storage/sharded_pg.py"]


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"manifest": b'{"version":1,"files":{"recall.py":"' + b"0" * 64 + b'"}}'}, "coverage mismatch"),
        ({"wheel_files": {"mind_mem/recall.py": b"tampered\n"}}, "differ from source"),
        (
            {"manifest": b'{"version":1,"files":{"recall.py":"' + b"f" * 64 + b'","storage/sharded_pg.py":"' + b"0" * 64 + b'"}}'},
            "disagrees with current source",
        ),
        ({"omit_sdist": True}, "exactly one wheel and one sdist"),
    ],
)
def test_semantic_archive_failures_are_refused(tmp_path: Path, kwargs: dict[str, object], match: str) -> None:
    source, digests = _source(tmp_path)
    with pytest.raises(gate.IntegrityGateError, match=match):
        gate.verify_dist(_archives(tmp_path, digests, **kwargs), source)


def test_duplicate_archive_entry_is_refused(tmp_path: Path) -> None:
    source, digests = _source(tmp_path)
    # Writing the second copy is the point of the fixture, and zipfile says so;
    # asserting that warning is also the proof the archive really holds a
    # duplicate, so the refusal below cannot pass against a clean archive.
    with pytest.warns(UserWarning, match="Duplicate name: 'mind_mem/recall.py'"):
        archives = _archives(tmp_path, digests, duplicate_wheel_name="mind_mem/recall.py")
    with pytest.raises(gate.IntegrityGateError, match="duplicate archive entry"):
        gate.verify_dist(archives, source)


def test_symlink_archive_entry_is_refused(tmp_path: Path) -> None:
    source, digests = _source(tmp_path)
    with pytest.raises(gate.IntegrityGateError, match="non-regular archive entry"):
        gate.verify_dist(_archives(tmp_path, digests, symlink_wheel_name="mind_mem/link.py"), source)


@pytest.mark.skipif(os.name == "nt", reason="source symlink control requires POSIX symlink support")
def test_source_critical_symlink_is_refused(tmp_path: Path) -> None:
    source, digests = _source(tmp_path)
    critical = source / "mind_mem" / "recall.py"
    outside = tmp_path / "outside.py"
    critical.rename(outside)
    critical.symlink_to(outside)
    with pytest.raises(gate.IntegrityGateError, match="outside package"):
        gate.verify_dist(_archives(tmp_path, digests), source)


def test_manifest_size_limit_is_refused(tmp_path: Path) -> None:
    source, digests = _source(tmp_path)
    oversized = b" " * (gate._MAX_MANIFEST_BYTES + 1)
    with pytest.raises(gate.IntegrityGateError, match="manifest exceeds size limit"):
        gate.verify_dist(_archives(tmp_path, digests, manifest=oversized), source)


@pytest.mark.parametrize("limit", [1, 4])
def test_archive_entry_count_limit_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int) -> None:
    source, digests = _source(tmp_path)
    monkeypatch.setattr(gate, "_MAX_ARCHIVE_ENTRIES", limit)
    with pytest.raises(gate.IntegrityGateError, match="entry count exceeds limit"):
        gate.verify_dist(_archives(tmp_path, digests), source)


def test_archive_directory_count_limit_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, digests = _source(tmp_path)
    monkeypatch.setattr(gate, "_MAX_ARCHIVE_DIRECTORIES", 2)
    with pytest.raises(gate.IntegrityGateError, match="directory count exceeds limit"):
        gate.verify_dist(_archives(tmp_path, digests), source)


def test_missing_manifest_is_refused(tmp_path: Path) -> None:
    source, digests = _source(tmp_path)
    with pytest.raises(gate.IntegrityGateError, match="exactly one integrity manifest"):
        gate.verify_dist(
            _archives(tmp_path, digests, wheel_files={"mind_mem/_integrity_manifest.json": None}),
            source,
        )


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("mind_mem/lib/libx.so", b"text"),
        ("mind_mem/data.json", b"\x7fELF\x02\x01"),
        ("mind_mem/x.dll", b""),
        ("x.a", b"!<arch>\n"),
        ("mind_mem/x.pyc", b""),
        ("mind_mem/t", b"PK\x03\x04"),
    ],
)
@pytest.mark.parametrize("archive", ["wheel", "sdist"])
def test_compiled_code_in_an_archive_is_refused(tmp_path: Path, archive: str, name: str, data: bytes) -> None:
    source_root, digests = _source(tmp_path)
    planted = {"wheel_files": {name: data}} if archive == "wheel" else {"sdist_files": {f"mind_mem-1.0/src/{name}": data}}
    dist = _archives(tmp_path, digests, **planted)
    with pytest.raises(gate.IntegrityGateError, match=rf"{'whl' if archive == 'wheel' else 'gz'}: compiled code or a nested archive"):
        gate.verify_dist(dist, source_root, critical_modules=tuple(digests))


EGG = f"{FOLDER}/src/mind_mem.egg-info"
WRONG = {
    "a start file": ("wheel", {"x.pth": b"import os\n"}, "x.pth: not expected"),
    "a changed command module": ("wheel", {"mind_mem/mm_cli.py": b"changed\n"}, "mind_mem/mm_cli.py: differs from its source file"),
    "a missing module": ("wheel", {"mind_mem/mm_cli.py": None}, "mind_mem/mm_cli.py: missing"),
    "a changed top module": ("wheel", {"mcp_server.py": b"changed\n"}, "mcp_server.py: differs"),
    "an added module": ("wheel", {"mind_mem/more.py": b"x = 1\n"}, "mind_mem/more.py: not expected"),
    "an added empty file": ("wheel", {"mind_mem/more.py": b""}, "mind_mem/more.py: not expected"),
    "a changed template": ("wheel", {"mind_mem/templates/MEMORY.md": b"x"}, "MEMORY.md: differs"),
    "a changed kernel": ("wheel", {"mind_mem-1.0.data/data/share/mind-mem/kernels/bm25.mind": b"x"}, "bm25.mind: differs"),
    "a program": ("wheel", {"mind_mem-1.0.data/scripts/mm": b"#!python\n"}, "scripts/mm: not expected"),
    "another requirement": ("wheel", {f"{INFO}/METADATA": METADATA.replace(b"PyJWT", b"PyJVT")}, "header Requires-Dist: 'PyJVT"),
    "a requirement for all": (
        "wheel",
        {f"{INFO}/METADATA": METADATA.replace(b"Dynamic:", b"Requires-Dist: other\nDynamic:")},
        "'other' is not of",
    ),
    "another text": ("wheel", {f"{INFO}/METADATA": METADATA + b"More.\n"}, "its text is not README.md"),
    "another command": ("wheel", {f"{INFO}/entry_points.txt": b"[console_scripts]\nmm = x:main\n"}, "its commands are not"),
    "a plugin": (
        "wheel",
        {f"{INFO}/entry_points.txt": b"[console_scripts]\nmm = mind_mem.mm_cli:main\n[pytest11]\nx = y\n"},
        "its commands",
    ),
    "another tag": ("wheel", {f"{INFO}/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: py3-none-any\n"}, "a pure wheel says"),
    "a record of other bytes": (
        "wheel",
        {f"{INFO}/RECORD": record_of({"mind_mem/mm_cli.py": b"x"})},
        "RECORD: it does not hold the digest",
    ),
    "another licence": ("wheel", {f"{INFO}/licenses/LICENSE": b"none"}, "LICENSE: differs"),
    "a changed build program": ("sdist", {f"{FOLDER}/setup.py": b"import os\n"}, "setup.py: differs"),
    "a changed project file": ("sdist", {f"{FOLDER}/pyproject.toml": b"[project]\n"}, "pyproject.toml: differs"),
    "a changed test": ("sdist", {f"{FOLDER}/tests/test_one.py": b"import os\n"}, "tests/test_one.py: differs"),
    "an added file": ("sdist", {f"{FOLDER}/conftest.py": b"import os\n"}, "conftest.py: not expected"),
    "a file beside the folder": ("sdist", {"other/x.py": b"import os\n"}, "other/x.py: outside of mind_mem-1.0/"),
    "build settings": ("sdist", {f"{FOLDER}/setup.cfg": b"[options]\ninstall_requires = other\n"}, "setup.cfg: it is not the one"),
    "a missing source": ("sdist", {f"{FOLDER}/src/mind_mem/mm_cli.py": None}, "src/mind_mem/mm_cli.py: missing"),
    "other requirements": ("sdist", {f"{EGG}/requires.txt": b"other\n"}, "its requirements are not"),
    "a link": ("sdist", {f"{EGG}/dependency_links.txt": b"https://example.org/x\n"}, "it names a link"),
    "a source that is not there": ("sdist", {f"{EGG}/SOURCES.txt": b"x.py\n"}, "names files that are not there: x.py"),
}


@pytest.mark.parametrize("what", sorted(WRONG))
def test_a_member_that_the_source_tree_does_not_give_is_refused(tmp_path: Path, what: str) -> None:
    archive, changes, reason = WRONG[what]
    source, digests = _source(tmp_path)
    kind = "whl" if archive == "wheel" else "tar.gz"
    with pytest.raises(gate.IntegrityGateError) as refused:
        gate.verify_dist(_archives(tmp_path, digests, **{f"{archive}_files": changes}), source)
    said = str(refused.value)
    assert f"{kind}: does not match the source tree" in said and reason in said, said


@pytest.mark.parametrize("name", ["mind_mem-1.0.zip", "notes.txt", "mind_mem-1.0.tar.gz.asc", "folder"])
def test_a_third_file_in_the_folder_of_the_upload_is_refused(tmp_path: Path, name: str) -> None:
    source, digests = _source(tmp_path)
    dist = _archives(tmp_path, digests)
    assert gate.verify_dist(dist, source)["status"] == "ok"
    (dist / name).mkdir() if name == "folder" else (dist / name).write_bytes(b"x")
    with pytest.raises(gate.IntegrityGateError, match="more than the one wheel and the one sdist.*" + name):
        gate.verify_dist(dist, source)


def test_a_source_file_that_the_build_left_out_is_named(tmp_path: Path) -> None:
    source, digests = _source(tmp_path)
    (source / "mind_mem" / "late.py").write_bytes(b"x = 1\n")
    with pytest.raises(gate.IntegrityGateError, match="mind_mem/late.py: missing"):
        gate.verify_dist(_archives(tmp_path, digests), source)


def test_a_source_tree_without_a_project_file_proves_nothing(tmp_path: Path) -> None:
    source, digests = _source(tmp_path)
    (tmp_path / "pyproject.toml").unlink()
    with pytest.raises(gate.IntegrityGateError, match="cannot be read for the comparison: FileNotFoundError"):
        gate.verify_dist(_archives(tmp_path, digests), source)
