"""What the signing doors refuse: a private key in the checkpoint, a key that nobody pinned, a file swapped under a check."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from _model_signing_speed import make_tiny_checkpoint, one_signing_key  # noqa: F401  (fixture)

from mind_mem import model_manifest, model_signature_files, model_signing_doors, slh_dsa
from mind_mem.audit_pinned import PinnedConfigError, audit_pinned, format_pinned_report_text, load_pinned_models
from mind_mem.mcp.tools.model import sign_model_tool
from mind_mem.mm_cli import main
from mind_mem.model_manifest import ManifestEntryError, compute_manifest_text
from mind_mem.model_signature_files import (
    ML_DSA,
    SLH_DSA,
    FormatError,
    open_regular,
    public_key_document,
    read_private_key,
    write_private_key,
)
from mind_mem.model_signing import public_keys_from_seeds, sign_model, verify_model
from mind_mem.model_signing_doors import KeyFileError, generate_key, load_private_key, load_public_key, sign_report, sign_with_new_key

SEEDS = {ML_DSA: bytes(range(32)), SLH_DSA: bytes(range(96))}
OTHER = {ML_DSA: bytes(range(1, 33)), SLH_DSA: bytes(range(1, 97))}
POSIX = pytest.mark.skipif(os.name != "posix", reason="POSIX modes, links and pipes")
NOT_ROOT = pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root reads every folder")


@pytest.fixture
def ckpt(tmp_path: Path) -> Path:
    return make_tiny_checkpoint(tmp_path / "ckpt")


@pytest.fixture
def owner_key(tmp_path: Path, one_signing_key: dict[str, bytes]) -> Path:  # noqa: F811
    path = tmp_path / "keys" / "owner.pub.json"
    path.parent.mkdir()
    path.write_text(json.dumps(public_key_document(public_keys_from_seeds(one_signing_key))), encoding="utf-8")
    return path


# --- the private key stays outside the checkpoint ---------------------------------


@pytest.mark.parametrize("where", ["release", "sub/release"])
def test_a_new_key_inside_the_checkpoint_is_refused_before_it_is_written(ckpt: Path, where: str, capsys) -> None:
    (ckpt / "sub").mkdir()
    before = sorted(ckpt.rglob("*"))
    assert main(["sign-model", str(ckpt), "--generate-key", str(ckpt / where)]) == 2
    assert "inside the checkpoint" in capsys.readouterr().err and sorted(ckpt.rglob("*")) == before


def test_a_relative_prefix_from_inside_the_folder_is_refused(ckpt: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ckpt)
    with pytest.raises(KeyFileError) as caught:
        generate_key("release", ".")
    assert caught.value.kind == "key_in_checkpoint" and not list(ckpt.glob("release*"))


@POSIX
def test_a_link_does_not_hide_that_a_key_is_inside(ckpt: Path, tmp_path: Path) -> None:
    (tmp_path / "alias").symlink_to(ckpt, target_is_directory=True)
    write_private_key(ckpt / "k.key.json", SEEDS)
    (tmp_path / "k.key.json").symlink_to(ckpt / "k.key.json")
    for path in (tmp_path / "alias" / "k.key.json", tmp_path / "k.key.json"):
        with pytest.raises(KeyFileError) as caught:
            load_private_key(str(path), ckpt)
        assert caught.value.kind == "key_in_checkpoint"


def test_a_folder_that_holds_a_private_key_under_any_name_is_not_signed(ckpt: Path) -> None:
    (ckpt / "sub").mkdir()
    write_private_key(ckpt / "sub" / "notes.txt", OTHER)
    with pytest.raises(ManifestEntryError) as caught:
        sign_model(ckpt, SEEDS)
    assert caught.value.kind == "private_key_in_checkpoint" and "sub/notes.txt" in str(caught.value)
    assert not (ckpt / "MODEL_SIGNATURE.json").exists()


def test_a_failed_public_file_leaves_no_private_key(tmp_path: Path, ckpt: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_seeds: dict[str, bytes]) -> dict[str, bytes]:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(model_signing_doors, "public_keys_from_seeds", refuse)
    with pytest.raises(OSError, match="No space"):
        generate_key(str(tmp_path / "k"), ckpt)
    assert not list(tmp_path.glob("k.*"))


# --- audit-pinned checks who signed -----------------------------------------------


def _config(tmp_path: Path, **entry: object) -> Path:
    path = tmp_path / "mind-mem.json"
    path.write_text(json.dumps({"audit_pinned_models": [{"path": "ckpt", **entry}]}), encoding="utf-8")
    return path


def test_the_pinned_audit_refuses_a_folder_that_another_key_signed(ckpt: Path, tmp_path: Path, owner_key: Path) -> None:
    config = _config(tmp_path, verify=True, pubkey="keys/owner.pub.json")
    sign_model(ckpt, SEEDS)
    good = audit_pinned(config, workspace=tmp_path)
    assert good.passed and good.findings[0].verify_key_source == "pinned"
    assert good.to_dict()["findings"][0]["verify_signatures"] == {ML_DSA: "valid", SLH_DSA: "valid"}
    (ckpt / "config.json").write_text('{"model_type":"qwen3","base_model":"Qwen/Qwen3-8B","x":1}', encoding="utf-8")
    sign_model(ckpt, OTHER)
    assert verify_model(ckpt).passed, "control: the folder agrees with its own key"
    bad = audit_pinned(config, workspace=tmp_path)
    assert not bad.passed and bad.findings[0].verify_error_kind == "bad_signature"
    text = format_pinned_report_text(bad)
    assert "verify FAIL" in text and "note:" in text and text.endswith("overall: FAIL")


def test_a_pinned_key_inside_the_checkpoint_does_not_count(ckpt: Path, tmp_path: Path, one_signing_key) -> None:  # noqa: F811
    sign_model(ckpt, one_signing_key)
    report = audit_pinned(_config(tmp_path, verify=True, pubkey="ckpt/MODEL_PUBKEY.json"), workspace=tmp_path)
    assert not report.passed and report.findings[0].verify_error_kind == "key_in_checkpoint"


def test_a_pinned_key_that_is_not_there_fails(ckpt: Path, tmp_path: Path) -> None:
    report = audit_pinned(_config(tmp_path, pubkey="keys/none.pub.json"), workspace=tmp_path)
    assert not report.passed and report.findings[0].verify_error_kind == "missing_file"


@pytest.mark.parametrize(
    "entry",
    [
        {"verify": True},
        {"verify": False, "pubkey": "k.pub.json"},
        {"verify": "true", "pubkey": "k.pub.json"},
        {"verify": True, "pubkey": ""},
        {"verify": True, "pub_key": "k.pub.json"},
    ],
    ids=["no key", "key but no verify", "not a boolean", "empty key", "misspelled field"],
)
def test_an_entry_that_would_check_less_than_it_says_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: dict) -> None:
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(tmp_path))  # the command opens the workspace first
    config = _config(tmp_path, **entry)
    with pytest.raises(PinnedConfigError):
        load_pinned_models(config)
    assert main(["audit-pinned", "--config", str(config)]) == 2


def test_an_empty_pubkey_option_is_an_error_not_the_folders_own_key(ckpt: Path, one_signing_key, capsys) -> None:  # noqa: F811
    sign_model(ckpt, one_signing_key)
    assert main(["verify-model", str(ckpt)]) == 0
    capsys.readouterr()
    assert main(["verify-model", str(ckpt), "--pubkey", ""]) == 2
    assert "OK" not in capsys.readouterr().out


# --- files that change or cannot be read ------------------------------------------


@POSIX
@NOT_ROOT
def test_a_folder_that_may_not_be_searched_is_unreadable_and_no_path_is_shown(tmp_path: Path) -> None:
    real = make_tiny_checkpoint(tmp_path / "real-server-name")
    (tmp_path / "alias").symlink_to(real, target_is_directory=True)
    real.chmod(0o600)
    try:
        result = verify_model(tmp_path / "alias")
    finally:
        real.chmod(0o700)
    assert not result.passed and result.error_kind == "unreadable_entry"
    assert "real-server-name" not in (result.error_detail or "")


@POSIX
def test_the_mode_that_is_checked_is_the_mode_of_the_file_that_is_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key, shared = tmp_path / "k.key.json", tmp_path / "shared.json"
    write_private_key(key, SEEDS)
    write_private_key(shared, OTHER)
    shared.chmod(0o644)
    real = model_signature_files.open_regular

    def swapped_first(path, **kw):  # the file is replaced after every check by name
        os.replace(shared, key)
        return real(path, **kw)

    monkeypatch.setattr(model_signature_files, "open_regular", swapped_first)
    with pytest.raises(FormatError, match="read by others"):
        read_private_key(key)


@POSIX
def test_a_pipe_is_refused_at_once(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "pipe")
    code = f"from mind_mem.model_signature_files import open_regular\nopen_regular({str(tmp_path / 'pipe')!r})"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 1 and "not a regular file" in done.stderr


@POSIX
def test_signing_does_not_write_through_a_hard_link(ckpt: Path, tmp_path: Path, one_signing_key) -> None:  # noqa: F811
    victim = tmp_path / "victim.txt"
    victim.write_text("mine", encoding="utf-8")
    for name in ("MODEL_MANIFEST.txt", "MODEL_SIGNATURE.json", "MODEL_PUBKEY.json"):
        os.link(victim, ckpt / name)
    sign_model(ckpt, one_signing_key)
    assert victim.read_text(encoding="utf-8") == "mine" and verify_model(ckpt).passed
    assert not list(ckpt.glob(".*.tmp"))


def test_open_regular_gives_the_status_of_the_open_file(tmp_path: Path) -> None:
    (tmp_path / "f").write_bytes(b"a\r\nb")
    handle, info = open_regular(tmp_path / "f")
    with handle:
        assert handle.read() == b"a\r\nb" and info.st_size == 4


@POSIX
def test_files_are_counted_by_manifest_line_and_c1_controls_are_refused(ckpt: Path, one_signing_key) -> None:  # noqa: F811
    (ckpt / "a\u2028b.txt").write_text("x", encoding="utf-8")
    assert compute_manifest_text(ckpt)[0].count("\n") == 3
    (ckpt / "a\u2028b.txt").unlink()
    assert sign_report(sign_model(ckpt, one_signing_key, write_sidecars=False))["files_signed"] == 2
    (ckpt / "a\u0085b.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ManifestEntryError, match="control character"):
        compute_manifest_text(ckpt)


# --- the gate and the randomness ----------------------------------------------------


def test_the_model_gate_works_without_the_signature_library(ckpt: Path, tmp_path: Path) -> None:
    code = (
        "import sys; sys.modules['cryptography'] = None\n"
        "from mind_mem.model_gate import gate_check\n"
        f"print(gate_check({str(ckpt)!r}, trust_without_audit=True).passed)\n"
        "try:\n    import mind_mem.model_signing\nexcept ImportError as exc:\n    print(exc)\n"
    )
    env = {**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path)}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8", timeout=120, check=False, env=env)
    lines = done.stdout.splitlines()
    assert lines[:1] == ["True"] and "cryptography 49 or later" in lines[1], done.stderr


def test_a_signature_and_a_key_take_fresh_randomness(monkeypatch: pytest.MonkeyPatch) -> None:
    drawn: list[int] = []

    def urandom(size: int) -> bytes:
        drawn.append(size)
        return bytes([len(drawn)]) * size

    monkeypatch.setattr(slh_dsa.os, "urandom", urandom)
    monkeypatch.setattr(slh_dsa, "sign_internal", lambda _msg, _sk, addrnd: addrnd)
    monkeypatch.setattr(slh_dsa, "keygen_internal", lambda *seeds: seeds)
    sk = bytes(slh_dsa.SK_BYTES)
    assert [slh_dsa.sign(sk, b"m", b""), slh_dsa.sign(sk, b"m", b"")] == [b"\x01" * 32, b"\x02" * 32]
    assert slh_dsa.keygen() == (b"\x03" * 32,) * 3 and drawn == [32, 32, 96]


# --- one rule for "inside", and no trace of a refused signing ----------------------


@POSIX
def test_a_link_in_the_checkpoint_to_an_outside_key_does_not_count_as_pinned(ckpt: Path, tmp_path: Path, owner_key: Path) -> None:
    (ckpt / "signer.json").symlink_to(owner_key)
    sign_model(ckpt, SEEDS)
    report = audit_pinned(_config(tmp_path, pubkey="ckpt/signer.json"), workspace=tmp_path)
    assert not report.passed and report.findings[0].verify_error_kind == "key_in_checkpoint"


def test_the_same_folder_under_another_name_is_inside(ckpt: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real, other = os.path.samefile, tmp_path / "CKPT"
    monkeypatch.setattr(os.path, "samefile", lambda a, b: Path(a) == other or real(a, b))
    assert model_manifest.is_inside(other / "k.json", ckpt)
    assert not model_manifest.is_inside(tmp_path / "k.json", ckpt)


@POSIX
@NOT_ROOT
def test_a_key_in_a_locked_folder_is_named_without_its_path(ckpt: Path, tmp_path: Path) -> None:
    locked = tmp_path / "server-home"
    locked.mkdir()
    write_private_key(locked / "k.json", SEEDS)
    locked.chmod(0o600)
    try:
        for load in (lambda: load_private_key(str(locked / "k.json"), ckpt), lambda: load_public_key(str(locked / "k.json"))):
            with pytest.raises(KeyFileError, match="cannot be read") as caught:
                load()
            assert "server-home" not in str(caught.value)
    finally:
        locked.chmod(0o700)


@POSIX
def test_a_checkpoint_path_that_is_a_link_loop_is_no_folder(tmp_path: Path) -> None:
    (tmp_path / "a").symlink_to(tmp_path / "b")
    (tmp_path / "b").symlink_to(tmp_path / "a")
    with pytest.raises(NotADirectoryError):
        verify_model(tmp_path / "a")


def test_a_file_that_a_killed_signer_left_is_not_signed(ckpt: Path, one_signing_key) -> None:  # noqa: F811
    left = ckpt / ".MODEL_MANIFEST.txt.0123456789abcdef.tmp"
    left.write_text("half", encoding="utf-8")
    (ckpt / ".mine.tmp").write_text("keep", encoding="utf-8")
    listed = sign_model(ckpt, one_signing_key).manifest_text
    assert not left.exists() and "MODEL_MANIFEST" not in listed and ".mine.tmp" in listed


def test_a_refused_signing_leaves_no_new_key(ckpt: Path, tmp_path: Path) -> None:
    write_private_key(ckpt / "old.txt", OTHER)
    for _ in range(2):
        with pytest.raises(ManifestEntryError):
            sign_with_new_key(str(ckpt), str(tmp_path / "k"))
        assert not list(tmp_path.glob("k.*"))


@pytest.mark.parametrize(
    ("name", "data", "refused"),
    [("release.sk", b"\x07" * 32, True), ("README.md", b"see mind-mem/model-private-key/v2", False)],
)
def test_what_counts_as_a_private_key_file(
    ckpt: Path,
    one_signing_key: dict[str, bytes],  # noqa: F811
    name: str,
    data: bytes,
    refused: bool,
) -> None:
    (ckpt / name).write_bytes(data)
    if refused:
        with pytest.raises(ManifestEntryError, match="private key"):
            sign_model(ckpt, one_signing_key, write_sidecars=False)
    else:
        assert name in sign_model(ckpt, one_signing_key, write_sidecars=False).manifest_text


@pytest.mark.parametrize("field", ["key_file", "generate_key_prefix"])
def test_the_tool_refuses_a_nul_byte_and_names_the_argument(ckpt: Path, field: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    assert json.loads(sign_model_tool(str(ckpt), **{field: "a\x00b"}))["error"] == f"{field} contains NUL byte"
    inside = json.loads(sign_model_tool(str(ckpt), **{field: str(ckpt / "k")}))
    assert inside["error_kind"] == "key_in_checkpoint" and inside["error"].endswith(f"({ckpt / 'k'})")
