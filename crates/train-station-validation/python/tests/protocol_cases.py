"""Small deterministic requests for real three-role protocol verification."""

import math
import struct
from collections.abc import Iterator

from wire import DTYPE_WIDTHS, Operand, blob, frame, tensor_bytes


def values(
    dtype: str, shape: tuple[int, ...], content: tuple[float | int, ...]
) -> tuple[str, tuple[int, ...], bytes, str | None]:
    code = {"f32": "f", "f64": "d", "i64": "q", "bool": "B"}[dtype]
    if len(content) != math.prod(shape):
        raise ValueError("protocol fixture shape/value count mismatch")
    return dtype, shape, struct.pack("<" + code * len(content), *content), None


def make_request(
    case: tuple[str, str, bytes],
    inputs: tuple[tuple[str, tuple[int, ...], bytes, str | None], ...],
    seed: Operand | None = None,
) -> bytes:
    case_id, operation, attributes = case
    operation, separator, version = operation.partition("@")
    version = version if separator else "1.0.0"
    fixture = b"TSFX\x01\x00" + blob(b"1.0.0") + struct.pack("<I", len(inputs))
    for index, (dtype, shape, data, _) in enumerate(inputs):
        fixture += blob(str(index).encode()) + blob(dtype.encode()) + blob(b"cpu")
        fixture += tensor_bytes(Operand(shape, data))
    fixture += struct.pack("<I", len(inputs))
    for index, (dtype, shape, _, leaf) in enumerate(inputs):
        width = DTYPE_WIDTHS[dtype]
        strides = []
        for extent in reversed(shape):
            strides.append(width)
            width *= extent
        name = str(index).encode()
        fixture += blob(name) + struct.pack("<I", len(shape))
        fixture += b"".join(struct.pack("<Q", extent) for extent in shape)
        fixture += b"".join(struct.pack("<q", stride) for stride in reversed(strides))
        fixture += struct.pack("<Q", 0) + blob(name)
        fixture += b"\0" if leaf is None else b"\1" + blob(leaf.encode())
        fixture += blob(b"identity")
    fixture += struct.pack("<II", 1, 0) + b"\0"
    payload = (
        blob(case_id.encode(), "H") + blob(operation.encode(), "H") + blob(version.encode(), "H")
    )
    payload += blob(attributes) + blob(fixture)
    if seed is not None:
        payload += b"\1\0\1" + tensor_bytes(seed)
    return frame(2, payload)


def chain_cases() -> Iterator[tuple[str, bytes]]:
    content = tuple((((17 * index + 101) % 251) - 125) / 1024 for index in range(16))
    input = values("f32", (16,), content)
    attributes = struct.pack("<3I", 24, 1, 16)
    case_id = "b3-chain16-forward-protocol-v1"
    yield case_id, make_request((case_id, "graph_probe", attributes), (input,))
    seed = Operand((16,), struct.pack("<16f", *((index % 7 - 3) / 8 for index in range(16))))
    case_id = "b3-chain16-seeded-protocol-v1"
    yield case_id, make_request((case_id, "graph_probe", attributes), ((*input[:3], "x"),), seed)


def iteration_cases() -> Iterator[tuple[str, bytes]]:
    for dtype in ("f32", "f64"):
        for mode in range(5):
            shape = (3, 5)
            axis = 2**32 - 1 if mode == 2 else 1
            case_id = f"b3-iteration-{dtype}-mode{mode}-axis{axis}-protocol-v1"
            content = tuple((index % 17 - 8) / 8 for index in range(15))
            input = values(dtype, shape, content)
            inputs = (input,)
            if mode == 4:
                inputs += (values(dtype, shape, tuple((index % 7 - 3) / 8 for index in range(15))),)
            attributes = struct.pack("<5I", 25, 1, mode, 1, axis)
            yield case_id, make_request((case_id, "graph_probe", attributes), inputs)
        for mode in (0, 1, 2, 4):
            axis = 2**32 - 1 if mode == 2 else 0
            case_id = f"b3-iteration-{dtype}-empty-mode{mode}-protocol-v1"
            inputs = (values(dtype, (0, 3), ()),) * (2 if mode == 4 else 1)
            attributes = struct.pack("<5I", 25, 1, mode, 0, axis)
            yield case_id, make_request((case_id, "graph_probe", attributes), inputs)
        shape = (1,) * 15 + (3, 5)
        case_id = f"b3-iteration-{dtype}-heap17-sparse-protocol-v1"
        inputs = (
            values(dtype, shape, tuple((index % 17 - 8) / 8 for index in range(15))),
            values(dtype, shape, tuple((index % 7 - 3) / 8 for index in range(15))),
        )
        attributes = struct.pack("<5I", 25, 1, 4, 7, 16)
        yield case_id, make_request((case_id, "graph_probe", attributes), inputs)


def mlp_case() -> tuple[str, bytes]:
    # First update changes all parameters by an exactly representable half; later
    # updates are zero-gradient controls with positive clocks and finite denominators.
    settings = tuple(
        struct.unpack("<I", struct.pack("<f", value))[0] for value in (0.75, 0, 0, 1, 0)
    )
    words = (19, 15, 14, 4, 0, 2, 0, 1, 1, 1, 0, 0, 0, *settings, 2, 1, 2, 1)
    parameters = (
        values("f32", (1, 1), (1,)),
        values("f32", (1,), (0,)),
        values("f32", (1, 1), (1,)),
        values("f32", (1,), (0,)),
    )
    inputs = parameters
    for step, rows in enumerate((2, 1, 2, 1)):
        inputs += (
            values("f32", (rows, 1), (1,) * rows),
            values("f32", (rows, 1), ((0 if step == 0 else -0.5),) * rows),
        )
    case_id = "b3-mlp-scheduled-four-update-protocol-v1"
    return case_id, make_request(
        (case_id, "graph_probe", struct.pack("<" + "I" * len(words), *words)), inputs
    )


def ordinary_cases() -> Iterator[tuple[str, bytes]]:
    case_id = "b3-sum-dims-protocol-v1"
    yield (
        case_id,
        make_request(
            (case_id, "sum_dims", struct.pack("<BIq", 0, 1, 1)),
            (values("f32", (2, 3), (1, 2, 3, 4, 5, 6)),),
        ),
    )
    case_id = "b3-gather-protocol-v1"
    yield (
        case_id,
        make_request(
            (case_id, "gather", struct.pack("<q", 1)),
            (values("f32", (2, 3), (1, 2, 3, 4, 5, 6)), values("i64", (2, 2), (2, 0, 1, 1))),
        ),
    )
    case_id = "b3-conv2d-protocol-v1"
    yield (
        case_id,
        make_request(
            (case_id, "conv2d", struct.pack("<8q", 1, 1, 0, 0, 1, 1, 1, 0)),
            (values("f32", (1, 1, 3, 3), (1,) * 9), values("f32", (1, 1, 2, 2), (1,) * 4)),
        ),
    )
    case_id = "b3-layer-norm-affine-protocol-v1"
    attributes = struct.pack("<QQd", 1, 3, 3)
    yield (
        case_id,
        make_request(
            (case_id, "layer_norm", attributes),
            (
                values("f32", (2, 2), (1, -1, 1, -1)),
                values("f32", (2,), (2, 2)),
                values("f32", (2,), (0.25, 0.25)),
            ),
        ),
    )
    case_id = "b3-softmax-axis-protocol-v1"
    yield (
        case_id,
        make_request(
            (case_id, "softmax_f64", struct.pack("<q", -1)), (values("f64", (2, 2), (0, 0, 0, 0)),)
        ),
    )
    case_id = "b3-linear-bias-protocol-v1"
    yield (
        case_id,
        make_request(
            (case_id, "linear", b""),
            (
                values("f32", (1, 2), (1, 2)),
                values("f32", (1, 2), (2, 1)),
                values("f32", (1,), (0.25,)),
            ),
        ),
    )
    case_id = "b3-where-mask-protocol-v1"
    yield (
        case_id,
        make_request(
            (case_id, "where_cond", b""),
            (
                values("f32", (4,), (1, 2, 3, 4)),
                values("bool", (4,), (1, 0, 1, 0)),
                values("f32", (4,), (-1, -2, -3, -4)),
            ),
        ),
    )


def cases() -> Iterator[tuple[str, bytes]]:
    yield from chain_cases()
    yield from iteration_cases()
    yield mlp_case()
    yield from ordinary_cases()


def constructor_cases() -> Iterator[tuple[str, bytes]]:
    for count in (0, 17):
        case_id = f"b3-ones-{count}-typed-protocol-v1"
        attributes = struct.pack("<6Q", count, 1, 0, 0, 0, 0)
        yield case_id, make_request((case_id, "ones@typed-1.0.0", attributes), ())
    case_id = "b3-full-signed-zero-protocol-v1"
    attributes = struct.pack("<6Q", 17, 4, 1, 0, 0, 0)
    yield case_id, make_request((case_id, "full@typed-1.0.0", attributes), ())
    case_id = "b3-empty-like-completed-fill-protocol-v1"
    attributes = struct.pack("<6Q", 3, 1, 0, 0, 0, 0)
    yield (
        case_id,
        make_request(
            (case_id, "empty_like@allocation-1.0.0", attributes), (values("f32", (17,), (0,) * 17),)
        ),
    )


def owning_constructor_cases() -> Iterator[tuple[str, bytes]]:
    for count in (0, 1, 16):
        case_id = f"b3-owning-import-{count}-protocol-v1"
        attributes = struct.pack("<4I", 27, 1, 0, count)
        input = values("f32", (count,), tuple((index % 17 - 8) / 8 for index in range(count)))
        yield case_id, make_request((case_id, "graph_probe", attributes), (input,))
    case_id = "b3-owning-full-quarter-protocol-v1"
    attributes = struct.pack("<4I", 27, 1, 3, 16)
    yield case_id, make_request((case_id, "graph_probe", attributes), ())


def optimizer_cases() -> Iterator[tuple[str, bytes]]:
    shapes = ((64, 64), (64,), (8, 64))
    for variant in range(3):
        inputs = []
        for ordinal in range(60):
            shape = shapes[ordinal % 12 % 3]
            content = tuple(
                (
                    ((17 * index + 13 * (ordinal if ordinal < 12 else ordinal - 12) + 101) % 251)
                    - 125
                )
                / 1024
                for index in range(math.prod(shape))
            )
            if ordinal >= 12 and ordinal % 12 == 10:
                content = (0.0,) * math.prod(shape)
            inputs.append(values("f32", shape, content))
        case_id = f"b3-adamw-variant{variant}-absent-and-zero-protocol-v1"
        attributes = struct.pack("<4I", 26, 1, variant, 3)
        yield case_id, make_request((case_id, "graph_probe", attributes), tuple(inputs))
