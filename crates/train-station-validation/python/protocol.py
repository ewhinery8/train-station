"""Immutable typed fixtures and untimed requests in the existing worker V1 format."""

import math
import struct
from dataclasses import dataclass

from wire import (
    DTYPE_WIDTHS,
    MAX_ELEMENTS,
    MAX_FRAME,
    Operand,
    Reader,
    Ticket,
    blob,
    decode_output,
    encode_output,
    frame,
    read_tensor,
    read_ticket,
    take_frame,
    validate_tensor,
)

__all__ = [
    "MAX_FRAME",
    "Operand",
    "Reader",
    "blob",
    "frame",
    "decode_output",
    "encode_output",
    "parse_request",
    "smoke_request",
]


@dataclass(frozen=True)
class StorageBase:
    name: str
    dtype: str
    tensor: Operand


@dataclass(frozen=True)
class TensorView:
    name: str
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int
    base_id: str
    leaf_id: str | None
    recipe: str


@dataclass(frozen=True)
class Fixture:
    bases: tuple[StorageBase, ...]
    views: tuple[TensorView, ...]
    output_ordinals: tuple[int, ...]


@dataclass(frozen=True)
class Stage:
    attributes: bytes
    fixture: bytes
    inputs: Fixture
    seed: Fixture | None


@dataclass(frozen=True)
class OperationRequest:
    case_id: str
    operation: str
    attributes: bytes
    fixture: bytes
    inputs: Fixture
    operands: tuple[Operand, ...]
    output_shape: tuple[int, ...] | None
    output_dtype: str | None
    device: str
    run_kind: int
    seed: Operand | None
    legacy: bool
    semantic_version: str = "1.0.0"
    force_workers: int | None = None
    ticket: Ticket | None = None
    stages: tuple[Stage, ...] = ()
    helper_permission: int | None = None
    forced_path: bool = False
    reference_control: bool = False
    reference_cache_control: bool = False


def parse_fixture(encoded: bytes) -> Fixture:
    reader = Reader(encoded)
    if reader.take(6) != b"TSFX\x01\x00" or reader.text() != "1.0.0":
        raise ValueError("fixture version mismatch")
    bases = {}
    for _ in range(reader.count()):
        name, dtype, device = reader.text(), reader.text(), reader.text()
        tensor = read_tensor(reader)
        if not name or name in bases or device != "cpu":
            raise ValueError("duplicate/empty storage identity or non-CPU fixture base")
        validate_tensor(tensor, dtype)
        if dtype == "bool" and any(value > 1 for value in tensor.data):
            raise ValueError("Bool fixture bytes must be zero or one")
        bases[name] = StorageBase(name, dtype, tensor)
    views = []
    names = set()
    leaves = {}
    for _ in range(reader.count()):
        name, shape = reader.text(), reader.shape()
        strides = tuple(reader.integer("q") for _ in shape)
        offset, base_id = reader.integer("Q"), reader.text()
        tracked = reader.integer("B")
        if tracked not in (0, 1):
            raise ValueError("invalid leaf tag")
        leaf_id = reader.text() if tracked else None
        recipe = reader.text()
        if not name or name in names or base_id not in bases:
            raise ValueError("duplicate/empty tensor identity or unknown storage base")
        names.add(name)
        base = bases[base_id]
        width = DTYPE_WIDTHS[base.dtype]
        if offset % width or any(stride % width for stride in strides):
            raise ValueError("unaligned fixture byte geometry")
        if math.prod(shape) and (
            offset
            + sum((extent - 1) * stride for extent, stride in zip(shape, strides) if stride < 0)
            < 0
            or offset
            + sum((extent - 1) * stride for extent, stride in zip(shape, strides) if stride > 0)
            + width
            > len(base.tensor.data)
        ):
            raise ValueError("fixture view is outside its storage")
        if any(stride < 0 for stride in strides) or recipe.startswith("reverse:"):
            raise ValueError("Python has no equal-layout negative-stride view recipe")
        if leaf_id is not None:
            if not leaf_id or (leaf_id in leaves and leaves[leaf_id] != base_id):
                raise ValueError("invalid leaf identity or conflicting storage")
            if base.dtype not in ("f16", "bf16", "f32", "f64", "c64", "c128"):
                raise ValueError("tracked input requires differentiable dtype")
            if recipe == "detach_alias":
                raise ValueError("detached fixture tensor cannot carry a leaf identity")
            leaves[leaf_id] = base_id
        views.append(TensorView(name, shape, strides, offset, base_id, leaf_id, recipe))
    ordinals = tuple(reader.integer("I") for _ in range(reader.count()))
    if len(set(ordinals)) != len(ordinals) or not ordinals:
        raise ValueError("empty or duplicate output ordinal list")
    generation_seed = reader.integer("B")
    if generation_seed == 1:
        reader.take(8)
    elif generation_seed != 0:
        raise ValueError("invalid fixture generation seed tag")
    reader.finish()
    return Fixture(tuple(bases.values()), tuple(views), ordinals)


def broadcast_shape(shapes: tuple[tuple[int, ...], ...]) -> tuple[int, ...]:
    rank = max(map(len, shapes), default=0)
    output = [1] * rank
    for shape in shapes:
        for axis, extent in enumerate((1,) * (rank - len(shape)) + shape):
            previous = output[axis]
            if extent != previous and extent != 1 and previous != 1:
                raise ValueError("incompatible elementwise broadcast")
            output[axis] = extent if previous == 1 else previous
    if math.prod(output) > MAX_ELEMENTS:
        raise ValueError("output element limit")
    return tuple(output)


def parse_request(encoded: bytes) -> OperationRequest:
    stream = Reader(encoded)
    request = Reader(take_frame(stream, 2))
    stream.finish()
    case_id, operation, version = request.text("H"), request.text("H"), request.text("H")
    attributes, fixture = request.blob(), request.blob()
    versions = {
        "uniform": ("splitmix-substreams-v1",),
        "normal": ("splitmix-substreams-v1",),
        "randint": ("splitmix-substreams-v1",),
        "randperm": ("splitmix-substreams-v1",),
        "arange": ("1.0.0", "typed-1.0.0"),
        "ones": ("typed-1.0.0",),
        "full": ("typed-1.0.0",),
        "fill": ("1.0.0", "typed-1.0.0"),
        **{
            name: ("allocation-1.0.0",)
            for name in ("empty", "empty_like", "ones_like", "zeros_like", "full_like")
        },
    }
    if not case_id or not operation or version not in versions.get(operation, ("1.0.0",)):
        raise ValueError("missing case/operation identity or unsupported semantic version")
    device, run_kind, seed, force_workers, ticket = "cpu", 0, None, None, None
    forced_path = False
    reference_control = False
    reference_cache_control = False
    cuda_transfer = False
    if request.offset != len(request.data):
        run_kind = request.integer("B")
        if run_kind not in (0, 1, 3):
            raise ValueError("unsupported correctness run kind")
        force = request.integer("B")
        if force in (1, 2):
            forced_path = True
            name, force_version = request.text("H"), request.text("H")
            if force == 2:
                request.text("H")
                force_workers = request.integer("I")
                if force_workers == 0:
                    raise ValueError("invalid forced worker budget")
            reference_control = (
                force == 1
                and force_version == "1.0.0"
                and name
                in (
                    "arm-shell-on",
                    "arm-shell-off",
                    "arm-memo-on",
                    "arm-memo-off",
                    "arm-spin-0",
                    "arm-spin-64",
                    "arm-spin-256",
                    "arm-spin-1024",
                    "arm-linear-flat",
                    "arm-linear-control",
                    "arm-backward-indexed",
                    "arm-backward-control",
                    "arm-conv-pack-run",
                    "arm-conv-pack-control",
                    "arm-tuning-existing",
                    "arm-tuning-control",
                    "arm-cache-64",
                    "arm-cache-256",
                    "arm-cache-512",
                    "arm-cache-control",
                    "arm-ceiling-8",
                    "arm-ceiling-16",
                    "arm-ceiling-32",
                    "arm-ceiling-control",
                    "arm-placement-unpinned",
                    "arm-placement-pinned",
                    "arm-placement-control",
                    "arm-stream-store",
                    "arm-stream-control",
                    "arm-team-gate-8192",
                    "arm-team-gate-16384",
                    "arm-team-gate-32768",
                    "arm-team-gate-65536",
                    "arm-team-gate-control",
                    "arm-cache-detect-cpuid",
                    "arm-cache-detect-control",
                    "arm-native-pack",
                    "arm-native-pack-control",
                    "arm-destination-reuse",
                    "arm-destination-control",
                    "arm-epilogue-fused",
                    "arm-epilogue-control",
                    "arm-step-stages",
                    "arm-step-control",
                )
            )
            reference_cache_control = reference_control and name in (
                "arm-cache-64",
                "arm-cache-256",
                "arm-cache-512",
                "arm-cache-control",
            )
            if name in ("cuda-validation", "cuda-validation-vector") and force_version == "1.0.0":
                device = "cuda:0"
            elif (name, force_version) == ("cuda-transfer", "1.0.0"):
                cuda_transfer = force == 1
                if operation != "graph_probe" or attributes[:8] != struct.pack("<II", 35, 1):
                    raise ValueError("CUDA transfer force differs from operation")
                device = "cuda:0"
            elif force_version != "1.0.0":
                raise ValueError("unsupported forced kernel version")
        elif force != 0:
            raise ValueError("invalid force schedule tag")
        has_seed = request.integer("B")
        if has_seed == 1:
            seed = read_tensor(request)
        elif has_seed != 0:
            raise ValueError("invalid seed tag")
        if request.offset != len(request.data):
            ticket = read_ticket(request)
        elif run_kind == 3:
            raise ValueError("DispatchProof requires a lifecycle ticket")
    request.finish()
    stages, permission = (), None
    if run_kind == 3 or (ticket is not None and fixture.startswith(b"TSPF")):
        stages, permission = parse_stages(fixture, ticket, attributes)
        if seed is not None:
            raise ValueError("staged lifecycle forbids an outer cotangent")
        inputs = stages[0].inputs
        if len(stages) == 2 and operation in ("copy", "copy_f64", "contiguous_host", "copy_host"):
            raise ValueError("alternating Copy needs a per-stage destination lifecycle owner")
    else:
        inputs = parse_fixture(fixture)
    if operation == "graph_probe" and len(attributes) == 12:
        words = struct.unpack("<III", attributes)
        if words[0] == 9 and words[1] == 3 and 7 <= words[2] <= 11:
            device = "cuda:0"
        elif words[0] == 35:
            if words[1] != 1 or words[2] > 1 or not cuda_transfer:
                raise ValueError("invalid explicit CUDA transfer selector")
            device = "cuda:0"
    bases = {base.name: base for base in inputs.bases}
    operands = tuple(Operand(view.shape, bases[view.base_id].tensor.data) for view in inputs.views)
    output_shape, output_dtype = None, None
    if operation in ("add", "mul"):
        count = 1 if len(attributes) == 8 else 2
        if len(operands) != count or (attributes and len(attributes) != 8):
            raise ValueError("Add/Mul requires two tensor inputs or one input and an F64 scalar")
        if len(inputs.output_ordinals) != 1 or inputs.output_ordinals != (0,):
            raise ValueError("Add/Mul publishes only output ordinal zero")
        output_shape = broadcast_shape(tuple(operand.shape for operand in operands))
        dtypes = {bases[view.base_id].dtype for view in inputs.views}
        if len(dtypes) == 1 and (
            not attributes or next(iter(dtypes)) in ("f16", "bf16", "f32", "f64", "c64", "c128")
        ):
            output_dtype = next(iter(dtypes))
    # A staged lifecycle carries one cotangent per stage instead of an outer seed.
    if run_kind == 1 and seed is None and not stages:
        raise ValueError("VJP request requires explicit seed")
    if run_kind == 0 and seed is not None:
        raise ValueError("forward request cannot carry a backward seed")
    legacy = (
        operation == "add"
        and not attributes
        and run_kind == 0
        and output_dtype == "f32"
        and len(inputs.bases) == 2
        and len({view.base_id for view in inputs.views}) == 2
        and all(view.recipe == "identity" and view.leaf_id is None for view in inputs.views)
    )
    if device != "cpu" and operation not in ("add", "mul", "matmul", "graph_probe"):
        raise ValueError("native CUDA recipe is unavailable for this operation")
    return OperationRequest(
        case_id,
        operation,
        attributes,
        fixture,
        inputs,
        operands,
        output_shape,
        output_dtype,
        device,
        run_kind,
        seed,
        legacy,
        semantic_version=version,
        force_workers=force_workers,
        ticket=ticket,
        stages=stages,
        helper_permission=permission,
        forced_path=forced_path,
        reference_control=reference_control,
        reference_cache_control=reference_cache_control,
    )


def parse_stages(
    encoded: bytes, ticket: Ticket, attributes: bytes
) -> tuple[tuple[Stage, ...], int]:
    reader = Reader(encoded)
    if reader.take(4) != b"TSPF" or reader.integer("I") != 1:
        raise ValueError("DispatchProof requires immutable TSPF version 1 stages")
    permission, count = reader.integer("I"), reader.integer("I")
    expected = 2 if ticket.pattern in (2, 3) else 1
    if permission not in (1, 2) or count != expected:
        raise ValueError("TSPF permission or lifecycle stage count differs")
    if count == 2 and ticket.scope != 3:
        raise ValueError("alternating TSPF lifecycle is owned only by forward_warm")
    stages = []
    for ordinal in range(count):
        if reader.integer("I") != ordinal:
            raise ValueError("TSPF stage order differs")
        stage_attributes, fixture, seed_bytes = reader.blob(), reader.blob(), reader.blob()
        inputs = parse_fixture(fixture)
        seed = parse_fixture(seed_bytes) if seed_bytes else None
        if seed is not None and (
            len(seed.bases) != 1
            or len(seed.views) != 1
            or seed.output_ordinals != (0,)
            or seed.views[0].leaf_id is not None
        ):
            raise ValueError("TSPF cotangent must be one untracked typed tensor")
        stages.append(Stage(stage_attributes, fixture, inputs, seed))
    reader.finish()
    if (
        stages[0].attributes != attributes
        or count == 2
        and any(stage.attributes != attributes for stage in stages)
    ):
        raise ValueError("TSPF attributes differ from declared lifecycle")
    if count == 2 and len(stages[0].inputs.views) != len(stages[1].inputs.views):
        raise ValueError("alternating TSPF input counts differ")
    return tuple(stages), permission


def smoke_request(device: str = "cpu") -> bytes:
    """Fixed Add bytes; CUDA uses the provider's equal-shape packed domain."""
    if device not in ("cpu", "cuda:0"):
        raise ValueError("unsupported smoke device")
    shapes = ((2, 1), (1, 3))
    values = ((1.0, 2.0), (3.0, 4.0, 5.0))
    if device == "cuda:0":
        shapes = ((2, 3), (2, 3))
        values = ((1.0, 1.0, 1.0, 2.0, 2.0, 2.0), (3.0, 4.0, 5.0, 3.0, 4.0, 5.0))
    fixture = b"TSFX\x01\x00" + blob(b"1.0.0") + struct.pack("<I", 2)
    for index, shape in enumerate(shapes):
        name = str(index).encode()
        dimensions = struct.pack("<IQQ", 2, *shape)
        data = struct.pack("<" + "f" * len(values[index]), *values[index])
        fixture += blob(name) + blob(b"f32") + blob(b"cpu") + dimensions + blob(data)
    fixture += struct.pack("<I", 2)
    for index, shape in enumerate(shapes):
        name = str(index).encode()
        fixture += blob(name) + struct.pack("<IQQqqQ", 2, *shape, shape[1] * 4, 4, 0)
        fixture += blob(name) + b"\0" + blob(b"identity")
    fixture += struct.pack("<II", 1, 0) + b"\0"
    case_id = "b2-add-broadcast-cpu-v1" if device == "cpu" else "b2-add-packed-cuda-v1"
    payload = blob(case_id.encode(), "H")
    payload += blob(b"add", "H") + blob(b"1.0.0", "H") + blob(b"") + blob(fixture)
    if device == "cuda:0":
        payload += b"\0\1" + blob(b"cuda-validation", "H") + blob(b"1.0.0", "H") + b"\0"
    return frame(2, payload)
