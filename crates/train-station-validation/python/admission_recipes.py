"""Shared metadata-only recipe and lifecycle admission. No Tensor constructors or clocks."""

import hashlib
import math
import struct
from types import ModuleType

from admission import Admission, FixtureMetadata, Header, StageMetadata, TensorMetadata
from admission_graph import admit_graph, public_paths
from operations import BINARY, DTYPE_ATTRIBUTES, UNARY, canonical_name
from wire import DTYPE_WIDTHS

_REDUCTIONS = {
    "sum",
    "sum_dims",
    "product",
    "mean",
    "min",
    "max",
    "min_dim",
    "max_dim",
    "min_all",
    "max_all",
    "argmin",
    "argmax",
    "any",
    "all",
    "norm",
    "var",
    "std",
    "logsumexp",
    "softmax",
    "log_softmax",
    "cumsum",
    "cumprod",
}


_PUBLIC_PATHS = {
    "uniform": "Tensor.uniform_",
    "linear": "nn.functional.linear",
    "silu": "nn.functional.silu",
    "gelu": "nn.functional.gelu",
    "leaky_relu": "nn.functional.leaky_relu",
    "layer_norm": "nn.functional.layer_norm",
    "rms_norm": "nn.functional.rms_norm",
    "cross_entropy": "nn.functional.cross_entropy",
    "scaled_dot_product_attention": "nn.functional.scaled_dot_product_attention",
    "conv1d": "nn.functional.conv1d",
    "conv2d": "nn.functional.conv2d",
    "shift_left": "bitwise_left_shift",
    "shift_right": "bitwise_right_shift",
    "div_floor": "div",
    "div_trunc": "div",
    "product": "prod",
    "sum_dims": "sum",
    "min": "amin",
    "max": "amax",
    "min_dim": "min",
    "max_dim": "max",
    "min_all": "min",
    "max_all": "max",
    "norm": "linalg.vector_norm",
    "pow_scalar": "pow",
    "where_cond": "where",
    "concatenate": "cat",
    "copy": "Tensor.clone",
    "compact": "Tensor.contiguous",
    "select": "Tensor.select",
    "iter_axis": "Tensor.select",
    "unfold": "Tensor.unfold",
    "index": "Tensor.__getitem__",
    "set_index": "Tensor.__setitem__",
    "view_probe": "Tensor.reshape",
    "cast": "Tensor.to",
    "cast_f32_to_f64": "Tensor.to",
    "cast_f64_to_f32": "Tensor.to",
    "fill": "Tensor.fill_",
    "masked_fill": "Tensor.masked_fill_",
    "masked_scatter": "Tensor.masked_scatter_",
}


_PLAIN = {
    "clamp",
    "stack",
    "gather",
    "index_select",
    "masked_select",
    "scatter",
    "scatter_add",
    "addcmul",
    "addcdiv",
    "lerp",
    "arange",
    "linspace",
    "normal",
    "randint",
    "randperm",
    "ones",
    "full",
    "empty",
    "empty_like",
    "ones_like",
    "zeros_like",
    "full_like",
}


def _require_callable(torch: ModuleType, path: str) -> None:
    resolved = torch
    for component in path.split("."):
        resolved = getattr(resolved, component, None)
    if not callable(resolved):
        raise ValueError(f"installed public Python recipe unavailable: {path}")


def admit_operation(header: Header, stage: StageMetadata, torch: ModuleType) -> None:
    from operations import no_attributes, reduction_attributes, scalar

    name, attributes = canonical_name(header.operation), stage.attributes
    inputs = stage.inputs.tensors
    for tensor in inputs:
        if tensor.dtype not in DTYPE_ATTRIBUTES or not hasattr(
            torch, DTYPE_ATTRIBUTES[tensor.dtype]
        ):
            raise ValueError("input dtype has no installed public Python representation")
    if name == "graph_probe":
        admit_graph(attributes, stage.inputs)
        for path in public_paths(attributes):
            _require_callable(torch, path)
        return
    if name in UNARY:
        no_attributes(attributes)
        if len(inputs) != 1:
            raise ValueError("unary admission input count differs")
        _require_callable(torch, name)
        return
    if name in BINARY:
        if (
            len(inputs) == 1
            and len(attributes) == 8
            and name in ("add", "sub", "mul", "div", "fmod", "remainder")
        ):
            scalar(attributes)
        elif len(inputs) != 2 or attributes:
            raise ValueError("binary admission input/attribute count differs")
        if name in ("add", "mul", "sub", "div") and len(inputs) == 2:
            for left, right in zip(reversed(inputs[0].shape), reversed(inputs[1].shape)):
                if left != right and left != 1 and right != 1:
                    raise ValueError("admission broadcast shapes differ")
        if name in ("matmul", "bmm"):
            left, right = inputs[0].shape, inputs[1].shape
            if not left or not right or left[-1] != right[-1 if len(right) == 1 else -2]:
                raise ValueError("admission contraction shapes differ")
        _require_callable(torch, name)
        return
    if name in _REDUCTIONS:
        _require_callable(torch, _PUBLIC_PATHS.get(name, name))
        if len(inputs) != 1:
            raise ValueError("reduction admission input count differs")
        if name in ("sum", "min_all", "max_all") and not attributes:
            return
        if name in ("softmax", "log_softmax", "cumsum", "cumprod"):
            if len(attributes) < 8:
                raise ValueError("axis attributes truncated")
        elif name == "logsumexp" and len(attributes) == 9:
            return
        else:
            reduction_attributes(
                attributes[4 if name == "norm" else 8 if name in ("var", "std") else 0 :], torch
            )
        return
    if name not in _PUBLIC_PATHS and name not in _PLAIN:
        raise ValueError(f"Python recipe is not implemented: {header.operation}")
    _require_callable(torch, _PUBLIC_PATHS.get(name, name))


def admit_lifecycle(admission: Admission, stage: StageMetadata) -> None:
    header, ticket = admission.header, admission.header.ticket
    backward = ticket.scope in (4, 5, 6)
    opcode = (
        struct.unpack_from("<I", stage.attributes)[0] if header.operation == "graph_probe" else None
    )
    if opcode == 36 and (
        ticket.scope != 3
        or ticket.pattern != 0
        or ticket.tracking != 0
        or ticket.workers != 1
        or ticket.owners > 1
        or admission.permission != 1
        or header.force
        or stage.seed
    ):
        raise ValueError("functional item VJP requires retained caller-only warm lifecycle")
    if opcode in (19, 26, 27, 31, 32, 33, 34) and (
        backward or ticket.tracking != 0 or ticket.owners > 1 or ticket.pattern != 0 or stage.seed
    ):
        raise ValueError("prepared recipe requires one forward lifecycle without outer gradients")
    if opcode in (29, 30) and (
        ticket.scope != 2
        or ticket.tracking != 0
        or ticket.owners > 1
        or ticket.pattern != 0
        or admission.permission != 2
    ):
        raise ValueError(
            "memory and handoff probes require one cold, untimed lifecycle"
            if header.run_kind == 3
            else "memory and handoff probes require one cold lifecycle"
        )
    if header.run_kind == 3:
        if (stage.seed is not None) != backward:
            raise ValueError("admission cotangent presence differs from requested lifecycle")
        for ordinal, tensor in enumerate(stage.inputs.tensors):
            if bool(tensor.leaf_id) != (backward and bool(ticket.tracking & (1 << ordinal))):
                raise ValueError("admission leaf identity differs from gradient demand")
    if stage.seed and (
        len(stage.seed.tensors) != 1 or stage.seed.ordinals != (0,) or stage.seed.tensors[0].leaf_id
    ):
        raise ValueError("admission cotangent must be one untracked typed tensor")


def generated(header: Header) -> StageMetadata:
    """Resolve the frozen generator's logical metadata without allocating its values."""
    ticket, name = header.ticket, canonical_name(header.operation)
    if name == "graph_probe":
        words = struct.unpack("<" + "I" * (len(header.attributes) // 4), header.attributes)
        if words not in ((6, 0), (6, 2), (8, 1, 1), (9, 0, 1), (9, 0, 2)):
            raise ValueError("generated graph requires its exact historical recipe owner")
    left, right = ticket.input_shapes
    dtype = (
        "f64"
        if header.operation.endswith("_f64") or header.operation == "cast_f64_to_f32"
        else "i32"
        if header.operation.endswith("_int")
        else "bool"
        if name in ("logical_and", "logical_or", "logical_not", "any", "all")
        else "f32"
    )
    shapes = [left] + ([right] if right else [])
    dtypes = [dtype] * len(shapes)
    if name in (
        "arange",
        "linspace",
        "uniform",
        "normal",
        "randint",
        "randperm",
        "ones",
        "full",
        "empty",
    ):
        shapes, dtypes = [], []
    elif name in (
        "gather",
        "index_select",
        "masked_select",
        "masked_fill",
        "scatter",
        "scatter_add",
        "masked_scatter",
    ):
        if not 14 <= ticket.pattern <= 19 or not right:
            raise ValueError("generated selection has no matching index/mask owner")
        dtypes = ["f32", "i64" if ticket.pattern <= 15 else "bool"]
        if name in ("scatter", "scatter_add", "masked_scatter"):
            shapes.append(left if name == "masked_scatter" else right)
            dtypes.append("f32")
    elif name == "conv2d":
        if len(right) != 3:
            raise ValueError("generated convolution weight dimensions differ")
        shapes[1] = (*right[:2], right[2], right[2])
    elif name in ("layer_norm", "rms_norm", "cross_entropy", "scaled_dot_product_attention"):
        if len(header.attributes) != 24:
            raise ValueError("generated training attributes differ")
        first, second, _ = struct.unpack("<3Q", header.attributes)
        shapes, dtypes = [left], ["f32"]
        if name == "scaled_dot_product_attention":
            if len(left) != 2 or len(right) < 2:
                raise ValueError("generated attention requires rank-two geometry")
            shapes += [(right[0], left[-1]), (right[0], right[1])]
            dtypes += ["f32", "f32"]
            if second:
                shapes.append((left[0], right[0]))
                dtypes.append("bool" if second == 1 else "f32")
        elif name == "cross_entropy":
            shapes.append(left[:1] + left[2:] if len(left) > 1 else ())
            dtypes.append("i64")
        else:
            if first == 0 or first > len(left):
                raise ValueError("generated normalization rank differs")
            for bit in (1, 2):
                if second & bit:
                    shapes.append(left[-first:])
                    dtypes.append("f32")
    tensors = []
    for ordinal, (shape, dtype) in enumerate(zip(shapes, dtypes)):
        strides, stride = [], DTYPE_WIDTHS[dtype]
        for extent in reversed(shape):
            strides.append(stride)
            stride *= extent
        tensors.append(
            TensorMetadata(
                dtype,
                "cpu",
                f"generated-{ordinal}",
                shape,
                math.prod(shape) * DTYPE_WIDTHS[dtype],
                bytes(32),
                shape,
                tuple(reversed(strides)),
                0,
                f"generated-{ordinal}"
                if ticket.scope in (4, 5, 6) and ticket.tracking & (1 << ordinal)
                else "",
                "identity",
            )
        )
    return StageMetadata(header.attributes, FixtureMetadata(tuple(tensors), (0,)), None)


def validate_public_lifecycle(request, resolved_workers: int) -> None:
    """Apply the same nonexecuting lifecycle contract before preparing real execution."""
    stages = []
    for stage in request.stages:
        fixtures = []
        for fixture in (stage.inputs, stage.seed):
            if fixture is None:
                fixtures.append(None)
                continue
            bases = {base.name: base for base in fixture.bases}
            tensors = []
            for view in fixture.views:
                base = bases[view.base_id]
                tensors.append(
                    TensorMetadata(
                        base.dtype,
                        "cpu",
                        base.name,
                        base.tensor.shape,
                        len(base.tensor.data),
                        hashlib.sha256(base.tensor.data).digest()
                        if stage.attributes[:4] == struct.pack("<I", 36)
                        else bytes(32),
                        view.shape,
                        view.strides,
                        view.offset,
                        view.leaf_id or "",
                        view.recipe,
                    )
                )
            fixtures.append(FixtureMetadata(tuple(tensors), fixture.output_ordinals))
        stages.append(StageMetadata(stage.attributes, fixtures[0], fixtures[1]))
    force = ("forced", "", "", 0) if request.forced_path else None
    header = Header(
        request.case_id,
        request.operation,
        request.semantic_version,
        request.attributes,
        request.run_kind,
        force,
        request.ticket,
    )
    admission = Admission(
        header, bytes(32), bytes(32), None, request.helper_permission, tuple(stages)
    )
    for stage in admission.stages:
        admit_lifecycle(admission, stage)
        if request.operation == "graph_probe" and stage.attributes[:4] == struct.pack("<I", 36):
            admit_graph(stage.attributes, stage.inputs)


def admit_seed(header: Header, stage: StageMetadata, outer) -> None:
    if stage.seed is None and outer is None:
        return
    if stage.seed is not None and outer is not None:
        raise ValueError("two cotangent owners")
    tensors = stage.inputs.tensors
    if not tensors:
        raise ValueError("cotangent has no primal metadata")
    first, name = tensors[0], canonical_name(header.operation)
    expected = None
    if name in BINARY and name not in ("matmul", "bmm") and len(tensors) == 2:
        expected = _broadcast(first.shape, tensors[1].shape)
    elif name in ("sum", "min_all", "max_all"):
        expected = ()
    elif name in ("matmul", "bmm", "linear"):
        left, right = first.shape, tensors[1].shape
        if not left or not right:
            raise ValueError("cotangent contraction rank differs")
        if name == "linear":
            if len(right) > 2:
                raise ValueError("Linear weight rank differs")
            expected = left[:-1] + ((right[0],) if len(right) == 2 else ())
        else:
            if name == "bmm" and (len(left) != 3 or len(right) != 3 or left[0] != right[0]):
                raise ValueError("Bmm batch geometry differs")
            expected = _broadcast(
                left[:-2] if len(left) >= 2 else (), right[:-2] if len(right) >= 2 else ()
            )
            expected += (left[-2],) if len(left) > 1 else ()
            expected += (right[-1],) if len(right) > 1 else ()
    elif name in UNARY | {
        "copy",
        "pow_scalar",
        "leaky_relu",
        "silu",
        "gelu",
        "clamp",
        "softmax",
        "log_softmax",
        "cumsum",
        "cumprod",
    }:
        expected = first.shape
    dtype = (
        {"c64": "f32", "c128": "f64"}.get(first.dtype, first.dtype)
        if name == "abs"
        else first.dtype
    )
    if stage.seed:
        seed = stage.seed.tensors[0]
        if (
            seed.dtype != dtype
            or seed.device != first.device
            or expected is not None
            and seed.shape != expected
        ):
            raise ValueError("cotangent shape/dtype/device differs from output")
    if outer and (
        outer.byte_count != math.prod(outer.shape) * DTYPE_WIDTHS[dtype]
        or expected is not None
        and outer.shape != expected
    ):
        raise ValueError("explicit cotangent shape/width differs from output")


def _broadcast(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...]:
    shape = [1] * max(len(left), len(right))
    for index in range(len(shape)):
        first = left[-index - 1] if index < len(left) else 1
        second = right[-index - 1] if index < len(right) else 1
        if first != second and first != 1 and second != 1:
            raise ValueError("broadcast dimensions differ")
        shape[-index - 1] = second if first == 1 else first
    return tuple(shape)
