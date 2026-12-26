# Copyright 2026 STARGA, Inc.
"""What a pickle file would import, read from its opcodes. Nothing is loaded and nothing is called.

The walk takes each opcode with the length of its argument from the table of the standard library, and keeps the names on
the stack and in the memo, so a name counts at the place where an unpickler uses it. A stream that this walk cannot read to
its end is a problem and not a pass: nobody knows what an unpickler makes of it.

Only the imports of :data:`KNOWN` pass. A list of forbidden modules is never whole: any import can be a call.
"""

from __future__ import annotations

import itertools
import pickletools
import re
import zipfile
from pathlib import Path
from typing import Any

from .path_redact import public_cause

__all__ = ["KNOWN", "UnreadablePickle", "imports_of", "problems_of"]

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
#: The most bytes of one stream inside a torch file. The tensors are in members of their own.
_MAX_MEMBER = 256 * 1024 * 1024


class UnreadablePickle(ValueError):
    """The stream does not parse to its end."""


def _argument(raw: bytes, at: int, name: str, kind: Any) -> tuple[list[bytes], int]:
    """The raw argument of the opcode *name*, which starts at *at*, and where the next opcode starts."""
    if kind is None:
        return [], at
    if kind.n == pickletools.UP_TO_NEWLINE:
        lines = []
        for _ in range(2 if name in ("GLOBAL", "INST") else 1):
            end = raw.find(b"\n", at)
            if end < 0:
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


def imports_of(raw: bytes, at: int = 0) -> tuple[list[tuple[str, str]], int]:
    """Each ``(module, name)`` that the stream at *at* of *raw* imports, in order, and where the stream ends.

    Raises:
        UnreadablePickle: the stream does not parse to its end, or the names of an import cannot be told.
    """
    found: list[tuple[str, str]] = []
    stack: list[Any] = []
    memo: dict[int, Any] = {}
    while at < len(raw):
        op = _OPCODES.get(raw[at])
        if op is None:
            raise UnreadablePickle(f"there is no opcode {raw[at]:#04x}")
        name = op.name
        values, at = _argument(raw, at + 1, name, op.arg)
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


def _is_known(module: str, name: str) -> bool:
    return name in KNOWN.get(module, ()) or bool(_TRL_CONFIG[0].fullmatch(module) and _TRL_CONFIG[1].fullmatch(name))


def _streams_of_file(raw: bytes) -> list[tuple[str, str]]:
    """The imports of a file of streams: one, or the five of an old torch file with the tensors behind them."""
    found, at = imports_of(raw)
    count = 1
    old_torch = _OLD_TORCH in raw[:at]
    while at < len(raw) and not (old_torch and count == _OLD_TORCH_STREAMS):
        more, at = imports_of(raw, at)
        found += more
        count += 1
    return found


def _streams_of_archive(path: Path) -> list[tuple[str, str]]:
    """The imports of each stream in a torch file, which is a zip archive."""
    found: list[tuple[str, str]] = []
    with zipfile.ZipFile(path) as archive:
        names = [info.filename for info in archive.infolist()]
        streams = [info for info in archive.infolist() if info.filename.lower().endswith(".pkl")]
        if not streams or len(set(names)) != len(names):
            raise UnreadablePickle("the archive has no stream" if not streams else "two members of the archive have one name")
        for info in streams:
            if info.file_size > _MAX_MEMBER:
                raise UnreadablePickle(f"a stream of the archive is larger than {_MAX_MEMBER} bytes")
            found += _streams_of_file(archive.read(info))
    return found


def problems_of(path: Path) -> list[str]:
    """Why the pickle file *path* does not pass, in words; empty when each of its imports is one of :data:`KNOWN`."""
    try:
        with open(path, "rb") as handle:
            is_archive = handle.read(4) == b"PK\x03\x04"
        found = _streams_of_archive(path) if is_archive else _streams_of_file(path.read_bytes())
    except UnreadablePickle as exc:
        return [f"cannot be read to its end ({exc})"]
    except Exception as exc:  # a file or an archive that cannot be read was not inspected
        return [f"failed to read ({public_cause(exc)})"]
    unknown = sorted({f"{module}.{name}" for module, name in found if not _is_known(module, name)})
    return [f"imports that are not on the list of known ones: {', '.join(unknown)}"] if unknown else []
