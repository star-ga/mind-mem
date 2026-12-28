# Copyright 2026 STARGA, Inc.
"""What a pickle file would import, read from its opcodes. Nothing is loaded and nothing is called.

The walk takes each opcode with the length of its argument from the table of the standard library, and keeps the names on
the stack and in the memo, so a name counts at the place where an unpickler uses it. A stream that this walk cannot read to
its end is a problem and not a pass: nobody knows what an unpickler makes of it.

Only the imports of :data:`KNOWN` pass. A list of forbidden modules is never whole: any import can be a call.

A loader looks at the form of a file before it reads the stream, so a file that has two forms can show one stream here and
another one there. Two forms pass: a stream that starts with PROTO, as each protocol since 2 does, and a zip archive that
has one directory, where its end record says (:mod:`mind_mem.pickle_archive`). A tar archive, which old loaders open, is
refused. ``MIND_MEM_KNOWN_PICKLE_IMPORTS`` adds names to the known ones: ``module.name``, with commas between them.
"""

from __future__ import annotations

import itertools
import mmap
import os
import pickletools
import re
import zipfile
from pathlib import Path
from typing import Any

from .path_redact import public_cause
from .pickle_archive import UnreadablePickle, check_directory, refuse_tar

__all__ = ["KNOWN", "MORE_ENV", "UnreadablePickle", "imports_of", "more_known", "problems_of"]

#: The imports of plain values and of the configuration that a trainer saves (``training_args.bin``), with their exact names.
KNOWN: dict[str, frozenset[str]] = {
    module: frozenset(names.split())
    for module, names in {
        "__builtin__": "set frozenset bytes bytearray complex object range slice",
        "builtins": "set frozenset bytes bytearray complex object range slice",
        "_codecs": "encode",
        "copy_reg": "_reconstructor",
        "copyreg": "_reconstructor",
        "collections": "OrderedDict defaultdict deque",
        "datetime": "date datetime time timedelta timezone",
        "numpy": "dtype ndarray",
        "numpy.core.multiarray": "_reconstruct scalar",
        "numpy._core.multiarray": "_reconstruct scalar",
        "torch": "Size bfloat16 device dtype float16 float32 float64 int16 int32 int64 int8 uint8 bool BFloat16Storage BoolStorage "
        "ByteStorage CharStorage DoubleStorage FloatStorage HalfStorage IntStorage LongStorage ShortStorage",
        "torch._utils": "_rebuild_parameter _rebuild_tensor _rebuild_tensor_v2",
        "torch.serialization": "_get_layout",
        "transformers.debug_utils": "DebugOption",
        "transformers.generation.configuration_utils": "GenerationConfig",
        "transformers.integrations.deepspeed": "HfDeepSpeedConfig HfTrainerDeepSpeedConfig",
        "transformers.trainer_pt_utils": "AcceleratorConfig",
        "transformers.trainer_utils": "EvaluationStrategy FSDPOption HubStrategy IntervalStrategy SaveStrategy SchedulerType "
        "ShardedDDPOption",
        "transformers.training_args": "OptimizerNames ParallelMode TrainingArguments",
        "transformers.training_args_seq2seq": "Seq2SeqTrainingArguments",
        "accelerate.state": "AcceleratorState PartialState",
        "accelerate.utils.dataclasses": "DeepSpeedPlugin DistributedType FullyShardedDataParallelPlugin GradientAccumulationPlugin "
        "PrecisionType",
        "peft.utils.peft_types": "PeftType TaskType",
        "trl.trainer.dpo_config": "FDivergenceType",
    }.items()
}
#: A training configuration of the ``trl`` package: one class for each module, both named after the method.
_TRL_CONFIG = (re.compile(r"trl\.trainer\.[a-z0-9_]+_config"), re.compile(r"[A-Z][A-Za-z0-9]*Config"))

_OPCODES = {ord(op.code): op for op in pickletools.opcodes}
#: The width of the length that stands before an argument, by the code of the opcode table.
_LENGTH_BYTES = {
    pickletools.TAKEN_FROM_ARGUMENT1: 1,
    pickletools.TAKEN_FROM_ARGUMENT4: 4,
    pickletools.TAKEN_FROM_ARGUMENT4U: 4,
    pickletools.TAKEN_FROM_ARGUMENT8U: 8,
}
_TEXT = {"STRING", "BINSTRING", "SHORT_BINSTRING", "UNICODE", "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8"}
_GET, _PUT = {"GET", "BINGET", "LONG_BINGET"}, {"PUT", "BINPUT", "LONG_BINPUT"}
_MARK = object()

#: The first number of a file that ``torch.save`` wrote in its old form: five streams, then the bytes of the tensors.
_OLD_TORCH, _OLD_TORCH_STREAMS = (0x1950A86A20F9469CFC6C).to_bytes(10, "little"), 5
#: The most opcodes and the most bytes of all streams of one file. The tensors are not in the streams, and the index of a
#: checkpoint with 10,000 tensors has less than a tenth of it. More of them would take minutes and gigabytes to walk.
MAX_OPCODES, MAX_STREAM_BYTES = 4_000_000, 64 * 1024 * 1024
#: The setting that adds names to :data:`KNOWN`.
MORE_ENV = "MIND_MEM_KNOWN_PICKLE_IMPORTS"
_NAME = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)+")

Raw = bytes | mmap.mmap


class _Budget:
    """What is left of the limits of one file."""

    def __init__(self) -> None:
        self.opcodes, self.size = MAX_OPCODES, MAX_STREAM_BYTES

    def take_opcode(self, code: int) -> pickletools.OpcodeInfo:
        self.opcodes -= 1
        if self.opcodes < 0:
            raise UnreadablePickle(f"it has more than {MAX_OPCODES} opcodes")
        if (op := _OPCODES.get(code)) is None:
            raise UnreadablePickle(f"there is no opcode {code:#04x}")
        return op

    def take_bytes(self, size: int) -> None:
        self.size -= size
        if self.size < 0:
            raise UnreadablePickle(f"its streams have more than {MAX_STREAM_BYTES} bytes")


def _argument(raw: Raw, at: int, name: str, kind: Any) -> tuple[list[bytes], int]:
    """The raw argument of the opcode *name*, which starts at *at*, and where the next opcode starts."""
    if kind is None:
        return [], at
    if kind.n == pickletools.UP_TO_NEWLINE:
        lines = []
        for _ in range(2 if name in ("GLOBAL", "INST") else 1):
            end = raw.find(b"\n", at)
            if end < 0 or end - at > MAX_STREAM_BYTES:
                raise UnreadablePickle(f"a line of {name} has no end")
            lines.append(raw[at:end])
            at = end + 1
        return lines, at
    size = kind.n
    if size < 0:
        width = _LENGTH_BYTES[size]
        size, at = int.from_bytes(raw[at : at + width], "little"), at + width
    if at + size > len(raw):
        raise UnreadablePickle(f"{name} is longer than the file")
    if size > MAX_STREAM_BYTES:
        raise UnreadablePickle(f"{name} has more than {MAX_STREAM_BYTES} bytes")
    return [raw[at : at + size]], at + size


def _text(name: str, value: bytes) -> str:
    if name == "STRING":  # a quoted line
        value = value.strip()[1:-1]
    return value.decode("utf-8", errors="replace")


def _pop(stack: list[Any], op: Any) -> None:
    """Take from *stack* what the opcode *op* takes: its values, or all of them down to the last mark."""
    before = [kind.name for kind in op.stack_before]
    if "mark" in before:
        while stack and stack[-1] is not _MARK:
            stack.pop()
        if not stack:
            raise UnreadablePickle(f"{op.name} has no mark")
        stack.pop()
        before = list(itertools.takewhile(lambda kind: kind != "mark", before))
    if len(stack) < len(before):
        raise UnreadablePickle(f"{op.name} needs more values than there are")
    del stack[len(stack) - len(before) :]


def _slot(name: str, value: bytes) -> int:
    try:
        return int(value) if name in ("GET", "PUT") else int.from_bytes(value, "little")
    except ValueError as exc:
        raise UnreadablePickle(f"{name} has no number") from exc


def imports_of(raw: Raw, at: int = 0, budget: _Budget | None = None) -> tuple[list[tuple[str, str]], int]:
    """Each ``(module, name)`` that the stream at *at* of *raw* imports, in order, and where the stream ends.

    Raises:
        UnreadablePickle: the stream does not parse to its end, or the names of an import cannot be told.
    """
    found: list[tuple[str, str]] = []
    stack: list[Any] = []
    memo: dict[int, Any] = {}
    budget = budget or _Budget()
    frame_end = 0  # a reader takes a whole frame from the file, so the next stream starts behind it
    if raw[at : at + 1] != b"\x80":
        raise UnreadablePickle("it has no mark of a protocol from 2 on: write it again with protocol 2 or later")
    while at < len(raw):
        op = budget.take_opcode(raw[at])
        name, start = op.name, at
        values, at = _argument(raw, at + 1, name, op.arg)
        if start < frame_end and (at > frame_end or name == "FRAME" or (name == "STOP" and at != frame_end)):
            raise UnreadablePickle(f"{name} does not fit the frame that it stands in")
        if name == "FRAME":
            frame_end = at + int.from_bytes(values[0], "little")
        if name in _GET:
            slot = _slot(name, values[0])
            if slot not in memo:
                raise UnreadablePickle(f"{name} names an empty place of the memo")
            stack.append(memo[slot])
            continue
        if name in _PUT or name == "MEMOIZE":
            if not stack:
                raise UnreadablePickle(f"{name} has no value")
            memo[len(memo) if name == "MEMOIZE" else _slot(name, values[0])] = stack[-1]
            continue
        if name == "DUP" and stack:
            stack.append(stack[-1])
            continue
        if name == "POP" and stack:  # also a mark
            stack.pop()
            continue
        if name in ("GLOBAL", "INST"):
            found.append((values[0].decode("utf-8", errors="replace"), values[1].decode("utf-8", errors="replace")))
        elif name == "STACK_GLOBAL":
            module, attribute = stack[-2:] if len(stack) > 1 else (None, None)
            if not isinstance(module, str) or not isinstance(attribute, str):
                raise UnreadablePickle("the names of an import are made while it loads")
            found.append((module, attribute))
        elif name.startswith("EXT"):
            raise UnreadablePickle("an import is named by a number of the extension registry")
        _pop(stack, op)
        if name == "STOP":
            return found, at
        if name == "MARK":
            stack.append(_MARK)
        else:
            stack.extend([_text(name, values[0]) if name in _TEXT else None] * len(op.stack_after))
    raise UnreadablePickle("it has no end")


def more_known() -> dict[str, set[str]]:
    """The names of the setting :data:`MORE_ENV`, by module.

    Raises:
        UnreadablePickle: an entry is no ``module.name``.
    """
    out: dict[str, set[str]] = {}
    for entry in filter(None, (part.strip() for part in os.environ.get(MORE_ENV, "").split(","))):
        if not _NAME.fullmatch(entry):
            raise UnreadablePickle(f"{MORE_ENV} holds {entry!r}, which is no module.name")
        module, _, name = entry.rpartition(".")
        out.setdefault(module, set()).add(name)
    return out


def _is_known(module: str, name: str, more: dict[str, set[str]]) -> bool:
    if name in KNOWN.get(module, ()) or name in more.get(module, ()):
        return True
    return bool(_TRL_CONFIG[0].fullmatch(module) and _TRL_CONFIG[1].fullmatch(name))


def _streams_of_file(raw: Raw, budget: _Budget) -> list[tuple[str, str]]:
    """The imports of a file of streams: one, or the five of an old torch file with the tensors behind them."""
    found, at = imports_of(raw, 0, budget)
    budget.take_bytes(at)
    count = 1
    old_torch = _OLD_TORCH in raw[:at]
    while at < len(raw) and not (old_torch and count == _OLD_TORCH_STREAMS):
        more, end = imports_of(raw, at, budget)
        budget.take_bytes(end - at)
        found, at = found + more, end
        count += 1
    return found


def _streams_of_archive(path: Path, budget: _Budget) -> list[tuple[str, str]]:
    """The imports of each stream in a torch file, which is a zip archive."""
    check_directory(path)
    found: list[tuple[str, str]] = []
    with zipfile.ZipFile(path) as archive:
        names = [info.filename for info in archive.infolist()]
        streams = [info for info in archive.infolist() if info.filename.lower().endswith(".pkl")]
        if not streams or len(set(names)) != len(names):
            raise UnreadablePickle("the archive has no stream" if not streams else "two members of the archive have one name")
        if sum(info.file_size for info in streams) > budget.size:  # before the first one is unpacked
            budget.take_bytes(budget.size + 1)
        for info in streams:
            found += _streams_of_file(archive.read(info), budget)
    return found


def _imports_of_path(path: Path) -> list[tuple[str, str]]:
    refuse_tar(path)
    with open(path, "rb") as handle:
        if handle.read(4) == b"PK\x03\x04":
            return _streams_of_archive(path, _Budget())
        if os.fstat(handle.fileno()).st_size == 0:
            raise UnreadablePickle("it is empty")
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as raw:  # the tensors of an old torch file stay on the disk
            return _streams_of_file(raw, _Budget())


def problems_of(path: Path) -> list[str]:
    """Why the pickle file *path* does not pass, in words; empty when each of its imports is one of :data:`KNOWN`."""
    try:
        more = more_known()
        found = _imports_of_path(path)
    except UnreadablePickle as exc:
        return [f"cannot be checked to its end ({exc})"]
    except Exception as exc:  # a file or an archive that cannot be read was not inspected
        return [f"failed to read ({public_cause(exc)})"]
    unknown = sorted({f"{module}.{name}" for module, name in found if not _is_known(module, name, more)})
    return [f"imports that are not on the list of known ones: {', '.join(unknown)}"] if unknown else []
