# Copyright 2026 STARGA, Inc.
"""The pickle check of ``mm audit-model`` reads a stream as an unpickler reads it, and passes only imports that it knows."""

from __future__ import annotations

import collections
import pickle
import struct
import zipfile
from pathlib import Path

import pytest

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
    assert not result.passed and "cannot be read to its end" in result.evidence[0]


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_plain_values_pass_in_each_protocol(tmp_path: Path, protocol: int) -> None:
    value = {"rate": 0.001, "steps": 10**30, "name": "Ёж " * 200, "raw": b"\x00\xff" * 300, "on": True, "none": None}
    value["nested"] = [(1,), (1, 2), (1, 2, 3), (1, 2, 3, 4), [], {}, {1, 2}, frozenset({3}), 1 + 2j, -5, 70000]
    value["order"] = collections.OrderedDict(a=1)
    assert _check(tmp_path, pickle.dumps(value, protocol=protocol)).passed


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("transformers.training_args", "TrainingArguments"),
        ("transformers.trainer_utils", "IntervalStrategy"),
        ("accelerate.state", "PartialState"),
        ("trl.trainer.sft_config", "SFTConfig"),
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


def test_the_ending_of_the_name_is_read_in_any_case(tmp_path: Path) -> None:
    assert not _check(tmp_path, b"\x80\x02" + CALL, name="extra.PKL").passed
