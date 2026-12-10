"""Hash-bound nonexecuting recipe/lifecycle metadata, separate from completed work."""

import math
import struct
from dataclasses import dataclass
from types import ModuleType

from provenance import ENGINE_ID, digest
from wire import DTYPE_WIDTHS, Reader, Ticket, read_ticket, take_frame


@dataclass(frozen=True)
class TensorMetadata:
    dtype: str
    device: str
    base_id: str
    base_shape: tuple[int, ...]
    byte_count: int
    content_sha256: bytes
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int
    leaf_id: str
    recipe: str


@dataclass(frozen=True)
class FixtureMetadata:
    tensors: tuple[TensorMetadata, ...]
    ordinals: tuple[int, ...]


@dataclass(frozen=True)
class StageMetadata:
    attributes: bytes
    inputs: FixtureMetadata
    seed: FixtureMetadata | None


@dataclass(frozen=True)
class Header:
    case_id: str
    operation: str
    semantic_version: str
    attributes: bytes
    run_kind: int
    force: tuple[str, str, str, int] | None
    ticket: Ticket


@dataclass(frozen=True)
class SeedMetadata:
    shape: tuple[int, ...]
    byte_count: int
    content_sha256: bytes


@dataclass(frozen=True)
class Admission:
    header: Header
    request_sha256: bytes
    fixture_sha256: bytes
    outer_seed: SeedMetadata | None
    permission: int
    stages: tuple[StageMetadata, ...]


def _fixture(reader: Reader) -> FixtureMetadata:
    tensors = []
    for _ in range(reader.count()):
        dtype, device, base_id = reader.text(), reader.text(), reader.text()
        base_shape = reader.shape()
        byte_count, content = reader.integer("Q"), reader.take(32)
        shape = reader.shape()
        strides = tuple(reader.integer("q") for _ in shape)
        offset, leaf_id, recipe = reader.integer("Q"), reader.text(), reader.text()
        if (
            dtype not in DTYPE_WIDTHS
            or byte_count != math.prod(base_shape) * DTYPE_WIDTHS[dtype]
            or device != "cpu"
            or not base_id
        ):
            raise ValueError("admission storage shape/dtype/device/length differs")
        low = offset + sum(min(0, (extent - 1) * stride) for extent, stride in zip(shape, strides))
        high = offset + sum(max(0, (extent - 1) * stride) for extent, stride in zip(shape, strides))
        if 0 not in shape and (low < 0 or high + DTYPE_WIDTHS[dtype] > byte_count):
            raise ValueError("admission view exceeds hash-bound storage")
        tensors.append(
            TensorMetadata(
                dtype,
                device,
                base_id,
                base_shape,
                byte_count,
                content,
                shape,
                strides,
                offset,
                leaf_id,
                recipe,
            )
        )
    ordinals = tuple(reader.integer("I") for _ in range(reader.count()))
    if not ordinals or len(set(ordinals)) != len(ordinals):
        raise ValueError("admission output ordinals differ")
    return FixtureMetadata(tuple(tensors), ordinals)


def _header(encoded: bytes) -> Header:
    stream = Reader(encoded)
    reader = Reader(take_frame(stream, 2))
    stream.finish()
    case_id, operation, version = reader.text("H"), reader.text("H"), reader.text("H")
    attributes, fixture = reader.blob(), reader.blob()
    if fixture or not case_id or not operation:
        raise ValueError("admission header must have identities and no numerical payload")
    run_kind, force_tag = reader.integer("B"), reader.integer("B")
    force = None
    if force_tag in (1, 2):
        name, force_version = reader.text("H"), reader.text("H")
        configuration = reader.text("H") if force_tag == 2 else ""
        workers = reader.integer("I") if force_tag == 2 else 0
        if not name or force_tag == 2 and not workers:
            raise ValueError("admission forced identity/budget differs")
        force = (name, force_version, configuration, workers)
    elif force_tag != 0:
        raise ValueError("admission force tag differs")
    if reader.integer("B") != 0:
        raise ValueError("admission forbids outer cotangent payload")
    ticket = read_ticket(reader)
    reader.finish()
    if ticket is None or run_kind not in (0, 1, 3) or ticket.mutant != 0:
        raise ValueError("admission needs an unfaulted lifecycle")
    versions = {
        "uniform": "splitmix-substreams-v1",
        "normal": "splitmix-substreams-v1",
        "randint": "splitmix-substreams-v1",
        "randperm": "splitmix-substreams-v1",
        "empty": "allocation-1.0.0",
        "empty_like": "allocation-1.0.0",
        "ones_like": "allocation-1.0.0",
        "zeros_like": "allocation-1.0.0",
        "full_like": "allocation-1.0.0",
        "ones": "typed-1.0.0",
        "full": "typed-1.0.0",
    }
    expected = versions.get(operation, "1.0.0")
    if version != expected and not (operation in ("arange", "fill") and version == "typed-1.0.0"):
        raise ValueError("admission semantic version has no Python recipe")
    return Header(case_id, operation, version, attributes, run_kind, force, ticket)


def parse(encoded: bytes) -> Admission:
    stream = Reader(encoded)
    reader = Reader(take_frame(stream, 5))
    stream.finish()
    if reader.take(8) != b"TSAD0001":
        raise ValueError("admission schema differs")
    request_sha256, fixture_sha256 = reader.take(32), reader.take(32)
    header = _header(reader.blob())
    tag = reader.integer("B")
    if tag not in (0, 1):
        raise ValueError("admission outer cotangent tag differs")
    outer_seed = SeedMetadata(reader.shape(), reader.integer("Q"), reader.take(32)) if tag else None
    permission, count = reader.integer("I"), reader.integer("I")
    if permission not in (1, 2) or count > 4:
        raise ValueError("admission permission/stage count differs")
    stages = []
    for _ in range(count):
        attributes, inputs = reader.blob(), _fixture(reader)
        tag = reader.integer("B")
        if tag not in (0, 1):
            raise ValueError("admission cotangent tag differs")
        stages.append(StageMetadata(attributes, inputs, _fixture(reader) if tag else None))
    reader.finish()
    return Admission(header, request_sha256, fixture_sha256, outer_seed, permission, tuple(stages))


def validate(admission: Admission, torch: ModuleType, resolved_workers: int) -> tuple[int, str]:
    from admission_recipes import admit_lifecycle, admit_operation, admit_seed, generated

    header, ticket = admission.header, admission.header.ticket
    backward = ticket.scope in (4, 5, 6)
    if (
        admission.outer_seed
        and (header.run_kind != 1 or not backward)
        or header.run_kind == 1
        and not backward
    ):
        raise ValueError("outer cotangent requires a VJP backward lifecycle")
    count = 2 if ticket.pattern in (2, 3) else 1
    if admission.stages and (
        len(admission.stages) != count or admission.stages[0].attributes != header.attributes
    ):
        raise ValueError("admission stage count or attributes differs from lifecycle")
    device = "cpu"
    if header.force and header.force[0] in (
        "cuda-validation",
        "cuda-validation-vector",
        "cuda-transfer",
    ):
        device = "cuda:0"
    if header.operation == "graph_probe" and len(header.attributes) == 12:
        words = struct.unpack("<3I", header.attributes)
        if words[0] == 35 or words[0] == 9 and words[1] == 3 and 7 <= words[2] <= 11:
            device = "cuda:0"
    if device != "cpu" and not torch.cuda.is_available():
        raise ValueError("requested Python CUDA recipe is unavailable")
    if admission.stages:
        for stage in admission.stages:
            admit_operation(header, stage, torch)
            admit_lifecycle(admission, stage)
            admit_seed(header, stage, admission.outer_seed)
    else:
        if admission.outer_seed:
            raise ValueError("explicit cotangent requires immutable input metadata")
        stage = generated(header)
        admit_operation(header, stage, torch)
    workers = (
        1
        if admission.permission == 1
        else min(ticket.workers or resolved_workers, resolved_workers)
    )
    if workers <= 0 or ticket.iterations <= 0:
        raise ValueError("admission has zero workers or work")
    return workers, device


def receipt(admission: Admission, encoded: bytes, workers: int) -> bytes:
    from wire import encode_admission

    return encode_admission(
        ENGINE_ID,
        (admission.request_sha256, admission.fixture_sha256, bytes.fromhex(digest(encoded))),
        workers,
    )
