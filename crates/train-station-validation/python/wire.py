"""Bounded TSFX/worker V1 primitives and completed logical tensor bytes."""

import math
import struct
from dataclasses import dataclass

MAX_FRAME = 512 * 1024 * 1024
MAX_ELEMENTS = 64 * 1024 * 1024
MAX_TENSORS = 4096
DTYPE_WIDTHS = {
    "bool": 1,
    "i8": 1,
    "u8": 1,
    "i16": 2,
    "u16": 2,
    "i32": 4,
    "u32": 4,
    "i64": 8,
    "u64": 8,
    "f16": 2,
    "bf16": 2,
    "f32": 4,
    "f64": 8,
    "c64": 8,
    "c128": 16,
}


class Reader:
    def __init__(self, data: bytes) -> None:
        if len(data) > MAX_FRAME:
            raise ValueError("protocol size limit")
        self.data = data
        self.offset = 0

    def take(self, count: int) -> bytes:
        end = self.offset + count
        if count < 0 or end > len(self.data):
            raise ValueError("truncated protocol data")
        result = self.data[self.offset : end]
        self.offset = end
        return result

    def integer(self, code: str) -> int:
        return struct.unpack("<" + code, self.take(struct.calcsize("<" + code)))[0]

    def blob(self, code: str = "I") -> bytes:
        return self.take(self.integer(code))

    def text(self, code: str = "I") -> str:
        result = self.blob(code)
        if len(result) > 256:
            raise ValueError("identifier size limit")
        return result.decode("utf-8")

    def count(self) -> int:
        count = self.integer("I")
        if count > MAX_TENSORS:
            raise ValueError("tensor count limit")
        return count

    def shape(self) -> tuple[int, ...]:
        rank = self.integer("I")
        if rank > 17:
            raise ValueError("rank limit")
        shape = tuple(self.integer("Q") for _ in range(rank))
        if math.prod(shape) > MAX_ELEMENTS:
            raise ValueError("element limit")
        return shape

    def finish(self) -> None:
        if self.offset != len(self.data):
            raise ValueError("trailing protocol data")


@dataclass(frozen=True)
class Operand:
    shape: tuple[int, ...]
    data: bytes


def blob(data: bytes, code: str = "I") -> bytes:
    return struct.pack("<" + code, len(data)) + data


def frame(kind: int, payload: bytes) -> bytes:
    result = blob(bytes([1, kind]) + payload)
    if len(result) > MAX_FRAME:
        raise ValueError("frame size limit")
    return result


def encode_admission(
    engine: str,
    identities: tuple[bytes, bytes, bytes],
    workers: int,
) -> bytes:
    if any(len(identity) != 32 for identity in identities) or workers <= 0:
        raise ValueError("admission receipt identities or worker budget differ")
    return frame(
        5, b"TSAR0001" + blob(engine.encode()) + b"".join(identities) + struct.pack("<I", workers)
    )


def take_frame(reader: Reader, expected_kind: int) -> bytes:
    payload = Reader(reader.blob())
    if payload.take(2) != bytes([1, expected_kind]):
        raise ValueError("worker frame version/kind mismatch or failed completion")
    return payload.take(len(payload.data) - payload.offset)


def tensor_bytes(tensor: Operand) -> bytes:
    return (
        struct.pack("<I", len(tensor.shape))
        + b"".join(struct.pack("<Q", extent) for extent in tensor.shape)
        + blob(tensor.data)
    )


def read_tensor(reader: Reader) -> Operand:
    return Operand(reader.shape(), reader.blob())


def validate_tensor(tensor: Operand, dtype: str) -> None:
    if (
        dtype not in DTYPE_WIDTHS
        or len(tensor.data) != math.prod(tensor.shape) * DTYPE_WIDTHS[dtype]
    ):
        raise ValueError("tensor dtype/byte count mismatch")


def encode_output(case_id: str, output: Operand) -> bytes:
    return frame(
        3, blob(case_id.encode(), "H") + b"\0" + struct.pack("<I", 1) + tensor_bytes(output)
    )


def encode_checked(
    case_id: str, tensors: tuple[tuple[Operand, ...], tuple[Operand | None, ...]]
) -> bytes:
    outputs, gradients = tensors
    payload = blob(case_id.encode(), "H") + b"\2" + struct.pack("<I", len(outputs))
    payload += b"".join(tensor_bytes(output) for output in outputs)
    payload += struct.pack("<I", len(gradients))
    for gradient in gradients:
        payload += b"\0" if gradient is None else b"\1" + tensor_bytes(gradient)
    return frame(3, payload + struct.pack("<I", 0))


def decode_checked(
    encoded: bytes, case_id: str
) -> tuple[tuple[Operand, ...], tuple[Operand | None, ...], tuple[int, ...]]:
    stream = Reader(encoded)
    reader = Reader(take_frame(stream, 3))
    stream.finish()
    if reader.text("H") != case_id:
        raise ValueError("worker case identity mismatch")
    tag = reader.integer("B")
    if tag not in (0, 2):
        raise ValueError("expected completed correctness output")
    outputs = tuple(read_tensor(reader) for _ in range(reader.count()))
    gradients = []
    workers = []
    if tag == 2:
        for _ in range(reader.count()):
            present = reader.integer("B")
            if present not in (0, 1):
                raise ValueError("invalid gradient presence tag")
            gradients.append(read_tensor(reader) if present else None)
        for _ in range(reader.count()):
            reader.text("H")
            reader.text("H")
            reader.text("H")
            worker_count = reader.integer("I")
            if worker_count == 0:
                raise ValueError("invalid selected worker count")
            workers.append(worker_count)
    reader.finish()
    return outputs, tuple(gradients), tuple(workers)


def decode_output(encoded: bytes, case_id: str) -> Operand:
    """The original B2 single F32 forward-output contract."""
    outputs, gradients, workers = decode_checked(encoded, case_id)
    if len(outputs) != 1 or gradients:
        raise ValueError("expected one completed forward output")
    validate_tensor(outputs[0], "f32")
    if encoded[6 + 2 + len(case_id.encode())] == 2 and not workers:
        raise ValueError("missing candidate dispatch proof")
    if any(count != 1 for count in workers):
        raise ValueError("smoke must use a one-worker path")
    return outputs[0]


@dataclass(frozen=True)
class Ticket:
    raw: bytes
    scope: int
    mutant: int
    warmup: int
    iterations: int
    workers: int
    owners: int
    tracking: int
    pattern: int
    input_shapes: tuple[tuple[int, ...], ...] = ()


def read_ticket(reader: Reader) -> Ticket:
    start = reader.offset
    if reader.take(4) != b"TSTM":
        raise ValueError("missing lifecycle ticket")
    scope, mutant, warmup = reader.integer("B"), reader.integer("B"), reader.integer("H")
    iterations, workers = reader.integer("I"), reader.integer("I")
    ranks = (reader.integer("B"), reader.integer("B"))
    dimensions = tuple(reader.integer("I") for _ in range(6))
    owners, tracking, pattern = reader.integer("I"), reader.integer("B"), reader.integer("B")
    if (
        scope not in range(1, 7)
        or mutant != 0
        or iterations == 0
        or any(rank > 3 for rank in ranks)
        or owners > MAX_TENSORS
        or pattern > 22
    ):
        raise ValueError("invalid or faulted lifecycle ticket")
    for rank, shape in zip(ranks, (dimensions[:3], dimensions[3:])):
        if math.prod(shape[:rank]) > MAX_ELEMENTS:
            raise ValueError("lifecycle shape element limit")
    return Ticket(
        reader.data[start : reader.offset],
        scope,
        mutant,
        warmup,
        iterations,
        workers,
        owners,
        tracking,
        pattern,
        (tuple(dimensions[: ranks[0]]), tuple(dimensions[3 : 3 + ranks[1]])),
    )
