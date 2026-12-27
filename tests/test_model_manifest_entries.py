"""What the manifest walk refuses: entries that are not files, and names a manifest line cannot hold.

Every entry under a checkpoint is a regular file, a link to a regular file
or a folder. Anything else (a link to a folder, a dangling link, a link
loop, a pipe, a socket) is ``unsupported_entry`` with its relative path, at
signing and at verifying; so is a name with a control character or one that
is not UTF-8. An entry that cannot be read is ``unreadable_entry``. None of
these is a pass and none is a traceback.
"""

from __future__ import annotations

import os
import socket
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from _model_signing_speed import make_tiny_checkpoint, one_signing_key  # noqa: F401  (fixture)

from mind_mem import model_manifest, model_signing
from mind_mem.model_signature_files import parse_json
from mind_mem.model_signing import ManifestEntryError, compute_manifest_text, sign_model, verify_model


def _link(target: Path, at: Path) -> None:
    try:
        at.symlink_to(target, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"this platform cannot make a link: {exc}")


def _folder_link(root: Path) -> str:
    outside = root.parent / "outside"
    outside.mkdir()
    (outside / "evil.py").write_text("print('x')\n", encoding="utf-8")
    _link(outside, root / "linked")
    return "linked"


def _dangling(root: Path) -> str:
    _link(root / "gone", root / "dangling")
    return "dangling"


def _loop(root: Path) -> str:
    _link(root / "loop", root / "loop")
    return "loop"


def _pipe(root: Path) -> str:
    if not hasattr(os, "mkfifo"):
        pytest.skip("no named pipes here")
    os.mkfifo(root / "pipe")
    return "pipe"


def _socket(root: Path) -> str:
    if not hasattr(socket, "AF_UNIX") or len(str(root / "sock")) > 100:
        pytest.skip("no short Unix socket path here")
    s = socket.socket(socket.AF_UNIX)
    s.bind(str(root / "sock"))
    s.close()
    return "sock"


def _name(raw: str) -> Callable[[Path], str]:
    def make(root: Path) -> str:
        try:
            (root / raw).write_bytes(b"x")
        except (OSError, ValueError) as exc:
            pytest.skip(f"this file system refuses the name: {exc}")
        return raw

    return make


def _not_utf8(root: Path) -> str:
    if sys.platform in ("darwin", "win32"):
        pytest.skip("this file system keeps only valid Unicode names")
    fd = os.open(os.fsencode(root) + b"/bad\xff.bin", os.O_WRONLY | os.O_CREAT, 0o600)
    os.close(fd)
    return os.fsdecode(b"bad\xff.bin")


ENTRIES: dict[str, Callable[[Path], str]] = {
    "a link to a folder": _folder_link,
    "a dangling link": _dangling,
    "a link loop": _loop,
    "a named pipe": _pipe,
    "a socket": _socket,
    "a line break in a name": _name("c.json\n" + "0" * 64 + "  w.bin"),
    "a tab in a name": _name("a\tb.bin"),
    "a DEL in a name": _name("a\x7fb.bin"),
    "a name that is not UTF-8": _not_utf8,
}


@pytest.fixture
def ckpt(tmp_path: Path) -> Path:
    return make_tiny_checkpoint(tmp_path / "ckpt")


@pytest.mark.parametrize("make", list(ENTRIES), ids=list(ENTRIES))
def test_signing_refuses_the_entry_and_names_it(ckpt: Path, make: str, one_signing_key: dict[str, bytes]) -> None:  # noqa: F811
    rel = ENTRIES[make](ckpt)
    with pytest.raises(ManifestEntryError) as caught:
        sign_model(ckpt, one_signing_key)
    assert caught.value.kind == "unsupported_entry"
    assert repr(rel)[1:-1] in str(caught.value) or rel in str(caught.value)
    assert not (ckpt / "MODEL_SIGNATURE.json").exists()


@pytest.mark.parametrize("make", list(ENTRIES), ids=list(ENTRIES))
def test_verifying_refuses_the_entry_added_after_signing(ckpt: Path, make: str, one_signing_key: dict[str, bytes]) -> None:  # noqa: F811
    sign_model(ckpt, one_signing_key)
    ENTRIES[make](ckpt)
    result = verify_model(ckpt)
    assert not result.passed and result.error_kind == "unsupported_entry"
    assert set(result.signatures.values()) == {"not_checked"}


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such file name")
def test_the_line_break_name_cannot_stand_in_for_a_removed_file(ckpt: Path, one_signing_key: dict[str, bytes]) -> None:  # noqa: F811
    (ckpt / "sub").mkdir()
    (ckpt / "sub" / "c.json").write_text("{}", encoding="utf-8")
    (ckpt / "w.bin").write_bytes(b"weights")
    text, by_path = compute_manifest_text(ckpt)
    sign_model(ckpt, one_signing_key)
    (ckpt / "w.bin").unlink()
    (ckpt / "sub" / "c.json").unlink()
    forged = "c.json\n" + by_path["w.bin"] + "  w.bin"
    (ckpt / "sub" / forged).write_text("{}", encoding="utf-8")
    assert not verify_model(ckpt).passed


def test_a_link_to_a_regular_file_is_hashed_as_its_content(ckpt: Path, one_signing_key: dict[str, bytes]) -> None:  # noqa: F811
    blob = ckpt.parent / "blob"
    blob.write_bytes(b"cached weights")
    _link(blob, ckpt / "weights.bin")
    text, by_path = compute_manifest_text(ckpt)
    assert "weights.bin" in by_path
    sign_model(ckpt, one_signing_key)
    assert verify_model(ckpt).passed
    blob.write_bytes(b"other weights")
    assert verify_model(ckpt).error_kind == "manifest_mismatch"


def test_a_file_that_cannot_be_read_is_an_error_kind(
    ckpt: Path,
    one_signing_key: dict[str, bytes],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sign_model(ckpt, one_signing_key)
    real_open = model_manifest.open_regular

    def refuse(path, **kwargs):
        if str(path).endswith("config.json"):
            raise PermissionError(13, "Permission denied")
        return real_open(path, **kwargs)

    monkeypatch.setattr(model_manifest, "open_regular", refuse)
    result = verify_model(ckpt)
    assert not result.passed and result.error_kind == "unreadable_entry" and "config.json" in (result.error_detail or "")
    with pytest.raises(ManifestEntryError) as caught:
        sign_model(ckpt, one_signing_key)
    assert caught.value.kind == "unreadable_entry"


def test_a_folder_that_cannot_be_listed_is_an_error_kind(ckpt: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (ckpt / "sub").mkdir()
    (ckpt / "sub" / "a.bin").write_bytes(b"a")
    real_scandir = os.scandir

    def refuse(path="."):
        if str(path).endswith("sub"):
            raise PermissionError(13, "Permission denied")
        return real_scandir(path)

    monkeypatch.setattr(model_signing.os, "scandir", refuse)
    with pytest.raises(ManifestEntryError) as caught:
        compute_manifest_text(ckpt)
    assert caught.value.kind == "unreadable_entry" and "sub" in str(caught.value)


def test_the_manifest_of_plain_files_and_folders_keeps_its_form(ckpt: Path) -> None:
    (ckpt / "sub").mkdir()
    (ckpt / "sub" / "b.bin").write_bytes(b"b")
    text, by_path = compute_manifest_text(ckpt)
    assert text == "".join(f"{by_path[p]}  {p}\n" for p in sorted(by_path))
    assert sorted(by_path) == ["config.json", "model.safetensors", "sub/b.bin"]


def test_deeply_nested_json_is_bad_format_not_a_recursion_error(ckpt: Path, one_signing_key: dict[str, bytes]) -> None:  # noqa: F811
    from mind_mem.model_signature_files import FormatError

    with pytest.raises(FormatError):
        parse_json(b"[" * 60_000, "MODEL_SIGNATURE.json")
    sign_model(ckpt, one_signing_key)
    (ckpt / "MODEL_SIGNATURE.json").write_bytes(b"[" * 60_000)
    assert verify_model(ckpt).error_kind == "bad_format"


def test_the_three_file_names_are_skipped_only_at_the_root(ckpt: Path) -> None:
    (ckpt / "sub").mkdir()
    (ckpt / "sub" / "MODEL_SIGNATURE.json").write_text("{}", encoding="utf-8")
    assert "sub/MODEL_SIGNATURE.json" in compute_manifest_text(ckpt)[1]


def _remove_chain(ckpt: Path) -> None:
    """Remove ``d/d/.../leaf.bin`` one level at a time: ``shutil.rmtree`` recurses on Python 3.12."""
    top, lifted = ckpt / "d", ckpt / "lifted"
    while top.exists():
        (top / "leaf.bin").unlink(missing_ok=True)
        if (top / "d").exists():
            (top / "d").rename(lifted)
        top.rmdir()
        if lifted.exists():
            lifted.rename(top)


def test_a_deep_folder_tree_is_walked_without_a_recursion_error(ckpt: Path) -> None:
    if os.mkdir not in os.supports_dir_fd:
        pytest.skip("no mkdir relative to a folder handle here")
    fd, levels = os.open(ckpt, os.O_RDONLY), sys.getrecursionlimit() + 50
    try:
        for _ in range(levels):  # one level at a time: pathlib's own mkdir recurses
            os.mkdir("d", dir_fd=fd)
            fd, old = os.open("d", os.O_RDONLY, dir_fd=fd), fd
            os.close(old)
        leaf = os.open("leaf.bin", os.O_WRONLY | os.O_CREAT, 0o600, dir_fd=fd)
        os.close(leaf)
    finally:
        os.close(fd)
    try:
        if len(f"{ckpt}/leaf.bin") + 2 * levels >= os.pathconf(ckpt, "PC_PATH_MAX"):  # macOS: 1024, so no program can name the leaf
            with pytest.raises(ManifestEntryError, match="unreadable_entry"):
                compute_manifest_text(ckpt)
            return
        assert any(p.endswith("/leaf.bin") for p in compute_manifest_text(ckpt)[1])
    finally:
        _remove_chain(ckpt)


def test_the_model_gate_refuses_a_folder_the_manifest_cannot_hold(ckpt: Path) -> None:
    from mind_mem.model_gate import gate_check

    _folder_link(ckpt)
    decision = gate_check(ckpt, trust_without_audit=True)
    assert not decision.passed and decision.reason == "unsupported_entry" and "linked" in decision.detail


ROOT_NAMES = ("MODEL_MANIFEST.txt", "MODEL_SIGNATURE.json", "MODEL_PUBKEY.json")


def _odd(root: Path, name: str, shape: str) -> None:
    target = root / name
    if target.exists():
        target.unlink()
    if shape == "folder":
        target.mkdir()
        (target / "evil.py").write_text("print('x')\n", encoding="utf-8")
    else:
        real = root.parent / f"real-{name}"
        real.write_text("{}", encoding="utf-8")
        _link(real, target)


@pytest.mark.parametrize("shape", ["folder", "link"])
@pytest.mark.parametrize("name", ROOT_NAMES)
def test_signing_refuses_a_root_name_that_is_not_a_regular_file(
    ckpt: Path,
    name: str,
    shape: str,
    one_signing_key: dict[str, bytes],  # noqa: F811
) -> None:
    _odd(ckpt, name, shape)
    with pytest.raises(ManifestEntryError) as caught:
        sign_model(ckpt, one_signing_key)
    assert caught.value.kind == "unsupported_entry" and name in str(caught.value)
    if shape == "link":
        assert (ckpt.parent / f"real-{name}").read_text(encoding="utf-8") == "{}"  # never written through


@pytest.mark.parametrize("pinned", [False, True], ids=["folder-key", "pinned-key"])
@pytest.mark.parametrize("shape", ["folder", "link"])
@pytest.mark.parametrize("name", ROOT_NAMES)
def test_verifying_refuses_a_root_name_that_is_not_a_regular_file(
    ckpt: Path,
    name: str,
    shape: str,
    pinned: bool,
    one_signing_key: dict[str, bytes],  # noqa: F811
) -> None:
    sign_model(ckpt, one_signing_key)
    key = (ckpt / "MODEL_PUBKEY.json").read_bytes() if pinned else None
    _odd(ckpt, name, shape)
    result = verify_model(ckpt, public_key=key)
    assert not result.passed and result.error_kind == "unsupported_entry" and name in (result.error_detail or "")


def test_a_pinned_key_notes_a_folder_key_of_other_keys(ckpt: Path, one_signing_key: dict[str, bytes]) -> None:  # noqa: F811
    from mind_mem.model_signature_files import canonical, public_key_document
    from mind_mem.model_signing import public_keys_from_seeds

    sign_model(ckpt, one_signing_key)
    key = (ckpt / "MODEL_PUBKEY.json").read_bytes()
    assert verify_model(ckpt, public_key=key).warning is None  # the same keys: nothing to note
    other = public_keys_from_seeds({"ML-DSA-87": os.urandom(32), "SLH-DSA-SHAKE-256s": os.urandom(96)})
    (ckpt / "MODEL_PUBKEY.json").write_bytes(canonical(public_key_document(other)))
    result = verify_model(ckpt, public_key=key)
    assert result.passed and "other keys" in (result.warning or "")
    (ckpt / "MODEL_PUBKEY.json").write_text("not a key", encoding="utf-8")
    assert "other keys" in (verify_model(ckpt, public_key=key).warning or "")


def test_the_signer_never_writes_through_a_link(ckpt: Path) -> None:
    real = ckpt.parent / "elsewhere.txt"
    real.write_text("keep", encoding="utf-8")
    _link(real, ckpt / "MODEL_MANIFEST.txt")
    model_signing._write(ckpt / "MODEL_MANIFEST.txt", "x")
    assert real.read_text(encoding="utf-8") == "keep"
    assert not (ckpt / "MODEL_MANIFEST.txt").is_symlink() and (ckpt / "MODEL_MANIFEST.txt").read_bytes() == b"x"


@pytest.mark.parametrize("name", ROOT_NAMES)
def test_the_walk_itself_refuses_a_folder_at_a_root_name(ckpt: Path, name: str) -> None:
    """The model gate hashes with the walk alone, so the walk refuses it too, not only the writer."""
    _odd(ckpt, name, "folder")
    with pytest.raises(ManifestEntryError):
        compute_manifest_text(ckpt)
