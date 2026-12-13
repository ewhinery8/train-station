"""Public eager counterparts of the validation package's native recipe families."""

import math
import struct
from types import ModuleType
from typing import TYPE_CHECKING

from construction import apply as construction
from graph_probe import graph_operation
from views import apply as view_operation
from wire import Reader

if TYPE_CHECKING:
    import torch

UNARY = frozenset(
    "square exp exp2 expm1 log log2 log10 log1p sqrt rsqrt reciprocal abs neg sign sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh erf erfc sigmoid relu logical_not isfinite isnan isinf bitwise_not".split()
)
BINARY = frozenset(
    "add mul sub div eq ne lt le gt ge logical_and logical_or pow fmod remainder atan2 logaddexp maximum minimum bitwise_and bitwise_or bitwise_xor matmul bmm".split()
)
DTYPE_ATTRIBUTES = {
    "f32": "float32",
    "f64": "float64",
    "f16": "float16",
    "bf16": "bfloat16",
    "c64": "complex64",
    "c128": "complex128",
    "bool": "bool",
    "i8": "int8",
    "u8": "uint8",
    "i16": "int16",
    "u16": "uint16",
    "i32": "int32",
    "u32": "uint32",
    "i64": "int64",
    "u64": "uint64",
}


def canonical_name(name: str) -> str:
    if name in ("cast_f32_to_f64", "cast_f64_to_f32"):
        return name
    for suffix in ("_f64", "_f32", "_f16", "_bf16", "_int", "_primitives"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    if name in ("contiguous_host", "copy_host"):
        return "copy"
    if name in (
        "add_scalar",
        "sub_scalar",
        "mul_scalar",
        "div_scalar",
        "fmod_scalar",
        "remainder_scalar",
    ):
        return name[:-7]
    return name


def scalar(attributes: bytes) -> float:
    if len(attributes) not in (4, 8):
        raise ValueError("scalar attributes must contain one F32 or F64 value")
    return struct.unpack("<d" if len(attributes) == 8 else "<f", attributes)[0]


def no_attributes(attributes: bytes) -> None:
    if attributes:
        raise ValueError("recipe accepts no attributes")


def require_arity(inputs: list["torch.Tensor"], count: int) -> None:
    if len(inputs) != count:
        raise ValueError(f"recipe requires {count} inputs")


def dtype_suffix(attributes: bytes, torch: ModuleType) -> "torch.dtype | None":
    if not attributes:
        return None
    parts = attributes[1:].split(b"\0")
    if attributes[0] != 255 or len(parts) != 2 or parts[1] != b"1.0.0":
        raise ValueError("malformed reduction dtype suffix")
    name = parts[0].decode()
    if name not in DTYPE_ATTRIBUTES:
        raise ValueError("dtype has no public PyTorch representation")
    return getattr(torch, DTYPE_ATTRIBUTES[name])


def reduction_attributes(
    attributes: bytes, torch: ModuleType
) -> tuple[bool, tuple[int, ...], "torch.dtype | None"]:
    reader = Reader(attributes)
    keepdim = reader.integer("B")
    if keepdim not in (0, 1):
        raise ValueError("invalid reduction keepdim flag")
    count = reader.integer("I")
    if count > 16:
        raise ValueError("reduction rank limit")
    dimensions = tuple(reader.integer("q") for _ in range(count))
    dtype = dtype_suffix(reader.take(len(reader.data) - reader.offset), torch)
    return bool(keepdim), dimensions, dtype


def product(
    input: "torch.Tensor",
    configuration: tuple[bool, tuple[int, ...], "torch.dtype | None"],
    torch: ModuleType,
) -> "torch.Tensor":
    keepdim, dimensions, dtype = configuration
    if not dimensions:
        result = torch.prod(input, dtype=dtype)
        return result.reshape((1,) * input.ndim) if keepdim else result
    normalized = tuple(axis % max(input.ndim, 1) for axis in dimensions)
    if len(set(normalized)) != len(normalized) or any(
        axis < -max(input.ndim, 1) or axis >= max(input.ndim, 1) for axis in dimensions
    ):
        raise ValueError("invalid or repeated reduction axis")
    if len(dimensions) == 1:
        return torch.prod(input, dim=dimensions[0], keepdim=keepdim, dtype=dtype)
    kept = tuple(axis for axis in range(input.ndim) if axis not in normalized)
    reduced = tuple(axis for axis in range(input.ndim) if axis in normalized)
    shape = tuple(input.shape[axis] for axis in kept)
    extent = 1
    for axis in reduced:
        extent *= input.shape[axis]
    flat = input.permute(kept + reduced).contiguous().reshape(shape + (extent,))
    result = torch.prod(flat, dim=-1, dtype=dtype)
    output_shape = tuple(
        1 if axis in normalized else input.shape[axis] for axis in range(input.ndim)
    )
    return result.reshape(output_shape) if keepdim else result


def reduce_operation(
    operation: tuple[str, bytes], input: "torch.Tensor", torch: ModuleType
) -> tuple["torch.Tensor", ...]:
    name, attributes = operation
    if name in ("softmax", "log_softmax", "cumsum", "cumprod"):
        reader = Reader(attributes)
        axis = reader.integer("q")
        dtype = dtype_suffix(reader.take(len(reader.data) - reader.offset), torch)
        return (getattr(torch, name)(input, dim=axis, dtype=dtype),)
    if name == "sum" and not attributes:
        return (torch.sum(input),)
    if name in ("min_all", "max_all"):
        no_attributes(attributes)
        return (getattr(torch, name[:-4])(input),)
    if name == "norm":
        order = struct.unpack("<f", attributes[:4])[0]
        keepdim, dimensions, dtype = reduction_attributes(attributes[4:], torch)
        return (
            torch.linalg.vector_norm(
                input, ord=order, dim=dimensions or None, keepdim=keepdim, dtype=dtype
            ),
        )
    if name in ("var", "std"):
        correction = struct.unpack("<Q", attributes[:8])[0]
        keepdim, dimensions, dtype = reduction_attributes(attributes[8:], torch)
        if dtype is not None:
            raise ValueError("variance recipe has no dtype override")
        return (
            getattr(torch, name)(
                input, dim=dimensions or None, correction=correction, keepdim=keepdim
            ),
        )
    if name == "logsumexp" and len(attributes) == 9:
        axis, keepdim = struct.unpack("<qB", attributes)
        return (torch.logsumexp(input, dim=(axis,), keepdim=bool(keepdim)),)
    configuration = reduction_attributes(attributes, torch)
    keepdim, dimensions, dtype = configuration
    if name == "product":
        return (product(input, configuration, torch),)
    if name in ("sum_dims", "mean"):
        return (
            getattr(torch, "sum" if name == "sum_dims" else name)(
                input, dim=dimensions or None, keepdim=keepdim, dtype=dtype
            ),
        )
    if dtype is not None:
        raise ValueError("recipe has no dtype override")
    if name in ("min_dim", "max_dim"):
        if len(dimensions) != 1:
            raise ValueError("min/max pair requires one axis")
        return tuple(getattr(torch, name[:-4])(input, dim=dimensions[0], keepdim=keepdim))
    if name in ("argmin", "argmax"):
        if len(dimensions) > 1:
            raise ValueError("arg reduction requires at most one axis")
        return (
            getattr(torch, name)(input, dim=dimensions[0] if dimensions else None, keepdim=keepdim),
        )
    if name in ("min", "max"):
        return (
            getattr(torch, "amin" if name == "min" else "amax")(
                input, dim=dimensions, keepdim=keepdim
            ),
        )
    if name in ("any", "all"):
        if dimensions:
            return (getattr(torch, name)(input, dim=dimensions, keepdim=keepdim),)
        result = getattr(torch, name)(input)
        return (result.reshape((1,) * input.ndim) if keepdim else result,)
    if name == "logsumexp":
        return (
            torch.logsumexp(input, dim=dimensions or tuple(range(input.ndim)), keepdim=keepdim),
        )
    raise ValueError(f"unknown reduction recipe: {name}")


def apply_operation(
    operation: tuple[str, bytes], inputs: list["torch.Tensor"], torch: ModuleType
) -> tuple["torch.Tensor", ...]:
    name, attributes = operation
    name = canonical_name(name)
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
        "empty_like",
        "ones_like",
        "zeros_like",
        "full_like",
    ) or (name == "fill" and len(attributes) == 48):
        return (construction((name, attributes), inputs, torch),)
    if name in UNARY:
        no_attributes(attributes)
        require_arity(inputs, 1)
        return (getattr(torch, name)(inputs[0]),)
    if name in BINARY:
        if (
            len(inputs) == 1
            and len(attributes) == 8
            and name in ("add", "sub", "mul", "div", "fmod", "remainder")
        ):
            return (getattr(torch, name)(inputs[0], scalar(attributes)),)
        no_attributes(attributes)
        require_arity(inputs, 2)
        if (
            name == "fmod"
            and not inputs[1].dtype.is_floating_point
            and not inputs[1].dtype.is_complex
            and inputs[1].dtype != torch.bool
            and torch.iinfo(inputs[1].dtype).min < 0
        ):
            divisor = torch.where(inputs[1] == -1, torch.ones_like(inputs[1]), inputs[1])
            return (torch.fmod(inputs[0], divisor),)
        return (getattr(torch, name)(*inputs),)
    if name in ("shift_left", "shift_right", "div_floor", "div_trunc"):
        no_attributes(attributes)
        require_arity(inputs, 2)
        if name.startswith("shift_"):
            return (
                getattr(
                    torch, "bitwise_left_shift" if name == "shift_left" else "bitwise_right_shift"
                )(*inputs),
            )
        if name == "div_trunc":
            dtype = torch.result_type(*inputs)
            if not dtype.is_floating_point and not dtype.is_complex and dtype != torch.bool:
                left, right = torch.broadcast_tensors(*inputs)
                info = torch.iinfo(dtype)
                invalid = right == 0
                if info.min < 0:
                    invalid = invalid | ((left == info.min) & (right == -1))
                if invalid.numel() and invalid.any().item():
                    raise ValueError("integer division by zero or signed quotient overflow")
        return (torch.div(*inputs, rounding_mode="floor" if name == "div_floor" else "trunc"),)
    if name == "linear":
        no_attributes(attributes)
        if len(inputs) not in (2, 3):
            raise ValueError("linear requires input, weight and optional bias")
        return (torch.nn.functional.linear(*inputs),)
    if name in ("copy", "view_probe", "compact", "select", "unfold", "index", "set_index", "cast"):
        return (view_operation((name, attributes), inputs, torch),)
    if name in (
        "sum",
        "sum_dims",
        "product",
        "mean",
        "min",
        "max",
        "argmin",
        "argmax",
        "min_dim",
        "max_dim",
        "min_all",
        "max_all",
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
    ):
        require_arity(inputs, 1)
        return reduce_operation((name, attributes), inputs[0], torch)
    if name == "graph_probe":
        return (graph_operation(attributes, inputs, torch),)
    if name in ("silu", "gelu", "leaky_relu"):
        require_arity(inputs, 1)
        if name == "leaky_relu":
            return (torch.nn.functional.leaky_relu(inputs[0], negative_slope=scalar(attributes)),)
        if name == "gelu":
            if attributes not in (b"", b"\0", b"\1"):
                raise ValueError("invalid Gelu approximation flag")
            return (
                torch.nn.functional.gelu(
                    inputs[0], approximate="tanh" if attributes == b"\1" else "none"
                ),
            )
        no_attributes(attributes)
        return (torch.nn.functional.silu(inputs[0]),)
    if name == "pow_scalar":
        require_arity(inputs, 1)
        return (torch.pow(inputs[0], scalar(attributes)),)
    if name == "fill":
        require_arity(inputs, 1)
        return (inputs[0].clone().fill_(scalar(attributes)),)
    if name in ("cast_f32_to_f64", "cast_f64_to_f32"):
        no_attributes(attributes)
        require_arity(inputs, 1)
        return (inputs[0].to(torch.float64 if name.endswith("to_f64") else torch.float32),)
    if name == "where_cond":
        no_attributes(attributes)
        require_arity(inputs, 3)
        return (torch.where(inputs[1], inputs[0], inputs[2]),)
    if name in ("addcmul", "addcdiv"):
        require_arity(inputs, 3)
        if name == "addcmul":
            value = struct.unpack("<q", attributes)[0] if attributes else 1
            return (torch.addcmul(*inputs, value=value),)
        no_attributes(attributes)
        return (torch.addcdiv(*inputs, value=1),)
    if name == "lerp":
        no_attributes(attributes)
        require_arity(inputs, 2)
        return (torch.lerp(*inputs, 0.5),)
    if name == "clamp":
        require_arity(inputs, 1)
        return (clamp(attributes, inputs[0], torch),)
    if name in ("stack", "concatenate"):
        axis = struct.unpack("<q", attributes)[0]
        return (getattr(torch, "stack" if name == "stack" else "cat")(inputs, dim=axis),)
    if name in ("gather", "index_select"):
        require_arity(inputs, 2)
        axis = struct.unpack("<q", attributes)[0]
        return (getattr(torch, name)(inputs[0], axis, inputs[1]),)
    if name in ("masked_select", "masked_fill", "masked_scatter"):
        require_arity(inputs, 3 if name == "masked_scatter" else 2)
        if name == "masked_fill":
            return (inputs[0].clone().masked_fill_(inputs[1], scalar(attributes)),)
        no_attributes(attributes)
        return (
            torch.masked_select(*inputs)
            if name == "masked_select"
            else inputs[0].clone().masked_scatter_(inputs[1], inputs[2]),
        )
    if name in ("scatter", "scatter_add"):
        require_arity(inputs, 3)
        axis = struct.unpack("<q", attributes)[0]
        return (getattr(torch, name)(inputs[0], axis, inputs[1], inputs[2]),)
    if name in ("conv1d", "conv2d"):
        if len(inputs) not in (2, 3):
            raise ValueError("convolution input count")
        words = struct.unpack("<8q", attributes)
        dimensions = 2 if name == "conv2d" else 1
        if words[7] not in (0, 1, 2):
            raise ValueError("unknown convolution padding mode")
        padding = (
            words[2 : 2 + dimensions] if words[7] == 0 else "same" if words[7] == 1 else "valid"
        )
        return (
            getattr(torch.nn.functional, name)(
                inputs[0],
                inputs[1],
                inputs[2] if len(inputs) == 3 else None,
                stride=words[:dimensions],
                padding=padding,
                dilation=words[4 : 4 + dimensions],
                groups=words[6],
            ),
        )
    if name in ("layer_norm", "rms_norm", "cross_entropy", "scaled_dot_product_attention"):
        return (training_primitive((name, attributes), inputs, torch),)
    raise ValueError(f"Python public recipe is not implemented: {operation[0]}")


def clamp(attributes: bytes, input: "torch.Tensor", torch: ModuleType) -> "torch.Tensor":
    if len(attributes) not in (8, 9, 16, 17):
        raise ValueError("invalid clamp bounds")
    wide = len(attributes) in (16, 17)
    width = 16 if wide else 8
    minimum, maximum = struct.unpack("<2d" if wide else "<2f", attributes[:width])
    side = attributes[-1] if len(attributes) in (9, 17) else 0
    if side not in (0, 1, 2):
        raise ValueError("invalid clamp side")
    integral = not input.dtype.is_floating_point and not input.dtype.is_complex
    whole_minimum = (
        math.isfinite(minimum) and minimum == math.trunc(minimum) and -(2**63) <= minimum < 2**63
    )
    whole_maximum = (
        math.isfinite(maximum) and maximum == math.trunc(maximum) and -(2**63) <= maximum < 2**63
    )
    if integral and (side == 2 or whole_minimum) and (side == 1 or whole_maximum):
        minimum = int(minimum) if side != 2 else minimum
        maximum = int(maximum) if side != 1 else maximum
    return torch.clamp(
        input, min=None if side == 2 else minimum, max=None if side == 1 else maximum
    )


def training_primitive(
    operation: tuple[str, bytes], inputs: list["torch.Tensor"], torch: ModuleType
) -> "torch.Tensor":
    name, attributes = operation
    if len(attributes) != 24:
        raise ValueError("normalization/loss attributes require three U64 words")
    first, second, scalar_bits = struct.unpack("<3Q", attributes)
    value = struct.unpack("<d", struct.pack("<Q", scalar_bits))[0]
    if name == "scaled_dot_product_attention":
        flags = first & 0xFFFFFFFF
        if flags & ~7 or second > 2:
            raise ValueError("invalid attention flags")
        require_arity(inputs, 3 + (second != 0))
        dropout = struct.unpack("<f", struct.pack("<I", first >> 32))[0]
        return torch.nn.functional.scaled_dot_product_attention(
            *inputs[:3],
            attn_mask=inputs[3] if second else None,
            dropout_p=dropout,
            is_causal=bool(flags & 1),
            scale=value if flags & 2 else None,
            enable_gqa=bool(flags & 4),
        )
    if name == "cross_entropy":
        if first > 2 or len(inputs) not in (2, 3):
            raise ValueError("invalid cross entropy configuration")
        ignore_index = second if second < 2**63 else second - 2**64
        return torch.nn.functional.cross_entropy(
            inputs[0],
            inputs[1],
            weight=inputs[2] if len(inputs) == 3 else None,
            reduction=("none", "mean", "sum")[first],
            ignore_index=ignore_index,
            label_smoothing=value,
        )
    if (
        not inputs
        or first == 0
        or first > inputs[0].ndim
        or second > (3 if name == "layer_norm" else 1)
    ):
        raise ValueError("invalid normalization configuration")
    require_arity(inputs, 1 + bool(second & 1) + bool(second & 2))
    shape = inputs[0].shape[-first:]
    weight = inputs[1] if second & 1 else None
    if name == "rms_norm":
        return torch.nn.functional.rms_norm(inputs[0], shape, weight, eps=value)
    bias = inputs[1 + bool(second & 1)] if second & 2 else None
    return torch.nn.functional.layer_norm(inputs[0], shape, weight, bias, eps=value)
