# Copyright 2026 STARGA, Inc.
"""The pickle check of ``mm audit-model`` reads a stream as an unpickler reads it, and passes only imports that it knows."""

from __future__ import annotations

import collections
import io
import pickle
import struct
import tarfile
import time
import zipfile
from pathlib import Path

import pytest

from mind_mem import pickle_scan
from mind_mem.model_audit import check_pickle_safety

#: An import with a call, as one line of opcodes. Nothing in this file ever loads a stream.
CALL = b"cos\nsystem\n(X\x04\x00\x00\x00truetR."


def _check(folder: Path, data: bytes, name: str = "training_args.bin"):
    (folder / name).write_bytes(data)
    return check_pickle_safety(folder)


class _As:
    """Pickles as a call of the class *name* in *module*: the names of a library that is not installed here."""

    def __init__(self, module: str, name: str) -> None:
        self.stream = b"\x80\x04\x8c" + bytes([len(module)]) + module.encode() + b"\x8c" + bytes([len(name)]) + name.encode() + b"\x93)R."


STREAMS = {
    "a plain import": b"\x80\x02" + CALL,
    "a short string that holds length bytes": b"\x80\x02U\x05X\x7f\x7f\x7f\x3f0" + CALL,
    "a short bytes object that holds a length": b"\x80\x03C\x05B\xff\xff\xff\x3f0" + CALL,
    "a float that holds an opcode": b"\x80\x02G\x8c\xff\x00\x00\x00\x00\x00\x000" + CALL,
    "a long that holds an opcode": b"\x80\x02\x8a\x02\x8c\xff0" + CALL,
    "a line that holds an opcode": b"I1\n0" + CALL,
    "a frame with the import behind it": b"\x80\x04\x95" + struct.pack("<Q", 2) + b"N0" + CALL,
    "both names from the memo": b"\x80\x04\x8c\x02os\x94\x8c\x06system\x940h\x00h\x01\x93)R.",
    "names as old string opcodes": b"\x80\x04U\x02osU\x06system\x93)R.",
    "names as long unicode": b"\x80\x04\x8d" + struct.pack("<Q", 2) + b"os\x8d" + struct.pack("<Q", 6) + b"system\x93)R.",
    "a duplicate of a name": b"\x80\x04\x8c\x06system2\x93.",
    "an instance by its class line": b"(S'true'\nios\nsystem\n.",
    "a module of the standard library that nobody listed": b"\x80\x02ccode\ninteract\n(tR.",
    "an attribute path below a known class": b"\x80\x04\x8c\x0bcollections\x8c\x19OrderedDict.__init__.__cl\x93)R.",
    "a number of the extension registry": b"\x80\x02\x82\x01)R.",
}


@pytest.mark.parametrize("stream", STREAMS.values(), ids=STREAMS)
def test_an_import_is_found_whatever_stands_before_it(tmp_path: Path, stream: bytes) -> None:
    result = _check(tmp_path, stream)
    assert not result.passed and "training_args.bin" in result.evidence[0]


BROKEN = {
    "empty": b"",
    "no end": b"\x80\x04N",
    "a length past the end": b"\x80\x04X\xff\xff\xff\x7fab.",
    "no such opcode": b"\x80\x04\xff.",
    "a cut line": b"c",
    "an empty stack": b"0.",
    "bytes behind it": b"N.\x00\x01",
    "no memo": b"h\x05.",
    "no names": b"\x80\x04\x93.",
    "no value": b".",
}


@pytest.mark.parametrize("stream", BROKEN.values(), ids=BROKEN)
def test_a_stream_that_does_not_parse_to_its_end_is_not_a_pass(tmp_path: Path, stream: bytes) -> None:
    result = _check(tmp_path, stream)
    assert not result.passed and "cannot be checked to its end" in result.evidence[0]


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_plain_values_pass_in_each_protocol_that_names_itself(tmp_path: Path, protocol: int) -> None:
    value = {"rate": 0.001, "steps": 10**30, "name": "Ёж " * 200, "raw": b"\x00\xff" * 300, "on": True, "none": None}
    value["nested"] = [(1,), (1, 2), (1, 2, 3), (1, 2, 3, 4), [], {}, {1, 2}, frozenset({3}), 1 + 2j, -5, 70000]
    value["order"] = collections.OrderedDict(a=1)
    result = _check(tmp_path, pickle.dumps(value, protocol=protocol))
    assert result.passed == (protocol > 1), "0 and 1 have no mark at their start, so another form can stand there"
    assert result.passed or "does not start with the mark of a protocol" in result.evidence[0]


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("transformers.training_args", "TrainingArguments"),
        ("transformers.trainer_utils", "IntervalStrategy"),
        ("accelerate.state", "PartialState"),
        ("trl.trainer.sft_config", "SFTConfig"),
        ("trl.trainer.dpo_config", "FDivergenceType"),
        ("transformers.debug_utils", "DebugOption"),
        ("torch", "device"),
    ],
)
def test_the_classes_of_a_trainer_config_pass(tmp_path: Path, module: str, name: str) -> None:
    assert _check(tmp_path, _As(module, name).stream).passed


def _torch_file(path: Path, *members: tuple[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members:
            archive.writestr(name, data)


def test_the_stream_inside_a_torch_file_is_read(tmp_path: Path) -> None:
    good = pickle.dumps({"rate": 0.001}, protocol=2)
    where = tmp_path / "training_args.bin"
    _torch_file(where, ("training_args/data.pkl", good), ("training_args/version", b"3\n"))
    assert check_pickle_safety(tmp_path).passed
    _torch_file(where, ("training_args/data.pkl", b"\x80\x02" + CALL), ("training_args/version", b"3\n"))
    assert "os.system" in check_pickle_safety(tmp_path).evidence[0]
    _torch_file(where, ("training_args/version", b"3\n"))
    assert not check_pickle_safety(tmp_path).passed  # no stream in it: nothing was inspected


def test_a_torch_file_with_two_streams_of_one_name_is_not_a_pass(tmp_path: Path) -> None:
    good = pickle.dumps({"rate": 0.001}, protocol=2)
    with pytest.warns(UserWarning, match="Duplicate name"):
        _torch_file(tmp_path / "training_args.bin", ("a/data.pkl", good), ("a/data.pkl", good))
    assert not check_pickle_safety(tmp_path).passed


def test_a_torch_file_of_the_old_form_is_read_through_its_five_streams(tmp_path: Path) -> None:
    head = [pickle.dumps(v, protocol=2) for v in (0x1950A86A20F9469CFC6C, 1001, {"little_endian": True})]
    good = pickle.dumps({"rate": 0.001}, protocol=2)
    assert _check(tmp_path, b"".join([*head, good, pickle.dumps([], protocol=2), b"\x00\x01raw"])).passed
    assert not _check(tmp_path, b"".join([*head, b"\x80\x02" + CALL, pickle.dumps([], protocol=2)])).passed


def test_a_frame_that_is_longer_than_its_stream_hides_no_other_stream(tmp_path: Path) -> None:
    """A loader takes a whole frame from the file, so its next stream starts behind the frame and not behind STOP."""
    first = b"\x8a\x0a" + (0x1950A86A20F9469CFC6C).to_bytes(10, "little") + b"."
    many = 300_000
    body = first + b"\x80\x02N." * 3 + b"\x80\x02B" + struct.pack("<I", many) + bytes(many) + b"."
    ran = tmp_path / "ran"
    evil = b"\x80\x02cos\nmkdir\nX" + struct.pack("<I", len(str(ran))) + str(ran).encode() + b"\x85R."
    data = b"\x80\x04\x95" + struct.pack("<Q", len(body)) + body + evil
    assert pickle_scan.imports_of(evil)[0] == [("os", "mkdir")]
    result = _check(tmp_path, data)
    assert not result.passed and "frame" in result.evidence[0]
    reader = io.BytesIO(data)
    pickle.load(reader), pickle.load(reader)
    assert ran.is_dir(), "the loader reads what the frame hides"


@pytest.mark.parametrize(
    ("data", "passes"),
    [
        (b"\x80\x04\x95" + struct.pack("<Q", 2) + b"N.", True),
        (b"\x80\x04\x95" + struct.pack("<Q", 1) + b"N.", True),  # STOP behind the frame: the loader reads on from the file
        (b"\x80\x04\x95" + struct.pack("<Q", 3) + b"N." + b"N.", False),
        (b"\x80\x04\x95" + struct.pack("<Q", 2) + b"K\x01\x01.", True),
        (b"\x80\x04\x95" + struct.pack("<Q", 1) + b"K\x01.", False),  # an opcode across the end
        (b"\x80\x04\x95" + struct.pack("<Q", 11) + b"\x95" + struct.pack("<Q", 2) + b"N.", False),  # a frame in a frame
        (b"\x80\x04\x95" + struct.pack("<Q", 99) + b"N.", False),
    ],
)
def test_a_frame_ends_where_an_opcode_ends(tmp_path: Path, data: bytes, passes: bool) -> None:
    assert _check(tmp_path, data).passed is passes


@pytest.mark.parametrize("protocol", [4, 5])
def test_large_values_that_stand_outside_of_a_frame_pass(tmp_path: Path, protocol: int) -> None:
    assert _check(tmp_path, pickle.dumps([bytes(200_000), "x" * 200_000, list(range(50_000))], protocol)).passed


def test_the_ending_of_the_name_is_read_in_any_case(tmp_path: Path) -> None:
    assert not _check(tmp_path, b"\x80\x02" + CALL, name="extra.PKL").passed


# -- a file that has two forms ------------------------------------------------------------------------------------------------

GOOD = pickle.dumps({"rate": 0.001}, protocol=2)
EVIL = b"\x80\x02X" + struct.pack("<I", 200) + b"p" * 200 + b"0" + CALL


@pytest.mark.parametrize("start", [b"X", b"\x80\x02X"])
def test_a_tar_archive_that_also_reads_as_a_stream_is_not_a_pass(tmp_path: Path, start: bytes) -> None:
    held = io.BytesIO()
    with tarfile.open(fileobj=held, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name in ("A" * 16, "storages", "tensors", "pickle"):
            info = tarfile.TarInfo(name)
            info.size = len(EVIL)
            tar.addfile(info, io.BytesIO(EVIL))
    raw = bytearray(held.getvalue())
    head = start + struct.pack("<I", len(raw) - len(start) - 4)  # one string, up to the end of the archive
    raw[: len(head)] = head
    raw[148:156] = b" " * 8
    raw[148:156] = b"%06o\0 " % sum(raw[:512])
    (tmp_path / "training_args.bin").write_bytes(bytes(raw) + b".")
    with tarfile.open(tmp_path / "training_args.bin", "r:") as tar:
        assert tar.extractfile("storages").read() == EVIL, "a loader finds the call"
    result = check_pickle_safety(tmp_path)
    assert not result.passed and "tar archive" in result.evidence[0]


def _parts(data: bytes) -> tuple[bytes, bytes, bytes]:
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as archive:
        archive.writestr("a/data.pkl", data)
    raw = held.getvalue()
    end = raw.rfind(b"PK\x05\x06")
    size, at = struct.unpack("<LL", raw[end + 12 : end + 20])
    return raw[:at], raw[at : at + size], raw[end:]


def test_a_zip_archive_with_two_directories_is_not_a_pass(tmp_path: Path) -> None:
    evil, evil_names, _end = _parts(EVIL)
    good, good_names, end = _parts(GOOD)
    names = good_names[:42] + struct.pack("<L", len(evil) - len(good)) + good_names[46:]  # as Python shifts it
    raw = evil + evil_names + good + names + end[:16] + struct.pack("<L", len(evil)) + end[20:]
    where = tmp_path / "training_args.bin"
    where.write_bytes(raw)
    with zipfile.ZipFile(where) as archive:
        assert archive.read("a/data.pkl") == GOOD, "Python finds one directory"
    assert raw[len(evil) :][:4] == b"PK\x01\x02", "and the end record names the other one"
    result = check_pickle_safety(tmp_path)
    assert not result.passed and "two readers" in result.evidence[0]


@pytest.mark.parametrize("large", [False, True])
@pytest.mark.parametrize("change", ["none", "bytes before it", "bytes behind it", "a comment", "another offset"])
def test_only_an_archive_with_one_directory_passes(tmp_path: Path, change: str, large: bool) -> None:
    files, names, end = _parts(GOOD)
    if large:  # as torch writes it: the large end record and its locator stand before the plain one
        wide = struct.pack("<4sQ2H2L4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, 1, 1, len(names), len(files) + (change == "another offset"))
        end = wide + struct.pack("<4sLQL", b"PK\x06\x07", 0, len(files) + len(names), 1) + end
    elif change == "another offset":
        end = end[:16] + struct.pack("<L", len(files) + 1) + end[20:]
    raw = files + names + end
    if change == "a comment":
        raw = raw[:-2] + b"\x01\x00x"
    raw = (files[:30] if change == "bytes before it" else b"") + raw + (b"\x00" if change == "bytes behind it" else b"")
    (tmp_path / "training_args.bin").write_bytes(raw)
    assert check_pickle_safety(tmp_path).passed == (change == "none")


# -- limits, and names of the user ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("form", ["a stream", "an archive", "many streams in an archive"])
def test_a_small_file_with_many_opcodes_is_refused_soon(tmp_path: Path, monkeypatch, form: str) -> None:
    monkeypatch.setattr(pickle_scan, "MAX_OPCODES", 100_000, raising=False)
    where, long = tmp_path / "training_args.bin", b"\x80\x02" + b"N0" * 1_000_000 + b"N."
    if form == "a stream":
        where.write_bytes(long)
    else:
        streams = [long] if form == "an archive" else [b"\x80\x02" + b"N0" * 1_000 + b"N."] * 1_000
        with zipfile.ZipFile(where, "w", zipfile.ZIP_DEFLATED) as archive:
            for number, data in enumerate(streams):
                archive.writestr(f"a/{number}.pkl", data)
    start = time.process_time()
    result = check_pickle_safety(tmp_path)
    assert not result.passed and "more than 100000 opcodes" in result.evidence[0] and time.process_time() - start < 5


def test_the_streams_of_one_archive_have_one_limit(tmp_path: Path) -> None:
    where, one = tmp_path / "training_args.bin", b"\x80\x02B" + struct.pack("<I", 23 << 20) + bytes(23 << 20) + b"."
    with zipfile.ZipFile(where, "w", zipfile.ZIP_DEFLATED) as archive:
        for number in range(3):
            archive.writestr(f"a/{number}.pkl", one)
    result = check_pickle_safety(tmp_path)
    assert not result.passed and "more than 67108864 bytes" in result.evidence[0]


def test_the_user_can_add_a_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stream = _As("my_trainer.config", "MyConfig").stream
    assert "my_trainer.config.MyConfig" in _check(tmp_path, stream).evidence[0]
    monkeypatch.setenv("MIND_MEM_KNOWN_PICKLE_IMPORTS", " my_trainer.config.MyConfig, other.Name ")
    assert _check(tmp_path, stream).passed
    assert not _check(tmp_path, _As("my_trainer.config", "MyOther").stream).passed
    monkeypatch.setenv("MIND_MEM_KNOWN_PICKLE_IMPORTS", "my_trainer.*")
    assert "is no module.name" in _check(tmp_path, stream).evidence[0]
