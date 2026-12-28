"""``mm sign-model --generate-key`` and the private key file it writes.

The key file is created 0600 by the ``open`` itself, with ``O_EXCL``: an
existing file is never replaced and never reused. A file system that will
not keep the key owner-only gets no key, and the CLI line never claims a
mode the file does not have. A key that others can read is refused, a
32-byte Ed25519 key is refused with the words to sign again, and the
content of a key file is in no message.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import os
import re
import stat
from pathlib import Path

import pytest
from _model_signing_speed import make_tiny_checkpoint, one_signing_key  # noqa: F401  (fixture)
from _platform_compat import assert_owner_only, posix_creation_modes_honored

from mind_mem.mm_cli import _cmd_sign_model
from mind_mem.model_signature_files import FormatError, private_key_document, read_private_key, write_private_key
from mind_mem.model_signing_doors import KeyFileError, generate_key, load_private_key

_SEEDS = {"ML-DSA-87": b"\x11" * 32, "SLH-DSA-SHAKE-256s": b"\x22" * 96}
posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")


def _sign(tmp_path: Path, **kw: str) -> tuple[int, str]:
    err = io.StringIO()
    args = argparse.Namespace(path=str(make_tiny_checkpoint(tmp_path / "ckpt")), key_file="", generate_key="", no_sidecars=True, json=False)
    for name, value in kw.items():
        setattr(args, name, value)
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        rc = _cmd_sign_model(args)
    return rc, err.getvalue()


def _refuse_chmod(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "chmod", lambda *a, **k: (_ for _ in ()).throw(PermissionError(1, "Operation not permitted")))


@pytest.mark.unit
def test_the_cli_line_never_claims_a_mode_the_key_does_not_have(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    one_signing_key: dict[str, bytes],  # noqa: F811
) -> None:
    _refuse_chmod(monkeypatch)
    old_umask = os.umask(0)
    try:
        rc, line = _sign(tmp_path, generate_key=str(tmp_path / "key"))
    finally:
        os.umask(old_umask)
    assert rc == 0
    mode = stat.S_IMODE((tmp_path / "key.key.json").stat().st_mode)
    claimed = re.search(r"\(private, (\d{4})\)", line) or re.search(r"\(mode (\d{4})\)", line)
    assert claimed and int(claimed.group(1), 8) == mode, line
    if posix_creation_modes_honored(tmp_path):
        assert mode == 0o600  # the creation mode was the only protection left
    assert (tmp_path / "key.pub.json").is_file()


@pytest.mark.unit
def test_the_key_is_owner_only_even_under_a_permissive_umask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _refuse_chmod(monkeypatch)
    old_umask = os.umask(0)
    try:
        write_private_key(tmp_path / "k.key.json", _SEEDS)
    finally:
        os.umask(old_umask)
    assert_owner_only(tmp_path / "k.key.json")
    assert read_private_key(tmp_path / "k.key.json") == _SEEDS


@pytest.mark.unit
@posix_only
def test_a_key_the_file_system_left_readable_is_removed_and_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_open = os.open

    def open_ignoring_mode(file, flags, mode=0o777, *args, **kwargs):
        return real_open(file, flags, 0o644, *args, **kwargs)  # a mount that ignores the creation mode

    monkeypatch.setattr(os, "open", open_ignoring_mode)
    old_umask = os.umask(0)
    try:
        with pytest.raises(PermissionError, match="0644"):
            generate_key(str(tmp_path / "k"), tmp_path / "ckpt")
    finally:
        os.umask(old_umask)
    assert not (tmp_path / "k.key.json").exists(), "a key we could not secure was left on disk"
    assert not (tmp_path / "k.pub.json").exists()


@pytest.mark.unit
def test_an_existing_key_file_is_never_replaced(tmp_path: Path) -> None:
    path = tmp_path / "k.key.json"
    path.write_bytes(b"stale")
    with pytest.raises(FileExistsError):
        write_private_key(path, _SEEDS)
    assert path.read_bytes() == b"stale"


@pytest.mark.unit
def test_an_existing_public_key_stops_a_new_pair(tmp_path: Path) -> None:
    (tmp_path / "k.pub.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        generate_key(str(tmp_path / "k"), tmp_path / "ckpt")
    assert not (tmp_path / "k.key.json").exists()


@pytest.mark.unit
@posix_only
def test_a_key_others_can_read_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "k.key.json"
    write_private_key(path, _SEEDS)
    os.chmod(path, 0o640)
    with pytest.raises(KeyFileError) as caught:
        load_private_key(str(path), tmp_path / "ckpt")
    assert caught.value.kind == "bad_format" and "0640" in str(caught.value)


@pytest.mark.unit
def test_an_ed25519_key_file_is_refused_with_the_words_to_sign_again(tmp_path: Path) -> None:
    old = tmp_path / "old.sk"
    old.write_bytes(b"\x05" * 32)
    os.chmod(old, 0o600)
    rc, line = _sign(tmp_path, key_file=str(old))
    assert rc == 2 and "Ed25519 is retired" in line and "--generate-key" in line


@pytest.mark.unit
def test_the_content_of_a_key_file_is_in_no_message(tmp_path: Path) -> None:
    path = tmp_path / "k.key.json"
    doc = private_key_document(_SEEDS)
    doc["seeds"]["ML-DSA-87"] = base64.b64encode(b"\x33" * 31).decode()  # one byte short
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.write(fd, json.dumps(doc).encode())
    os.close(fd)
    with pytest.raises(FormatError) as caught:
        read_private_key(path)
    for secret in doc["seeds"].values():
        assert secret not in str(caught.value)
