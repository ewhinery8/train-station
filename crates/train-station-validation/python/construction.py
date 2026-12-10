"""Owning typed constructors and the native public sampling oracle's local generator."""

import math
import struct
from types import ModuleType
from typing import TYPE_CHECKING

from views import DTYPE_CODES

if TYPE_CHECKING:
    import torch
    from protocol import OperationRequest


def dtype(code: int, torch: ModuleType) -> "torch.dtype":
    if code not in DTYPE_CODES:
        raise ValueError("constructor dtype has no native/Python equivalent")
    return getattr(torch, DTYPE_CODES[code])


def signed(value: int) -> int:
    return value if value < 2**63 else value - 2**64


def float_word(value: int) -> float:
    return struct.unpack("<f", struct.pack("<I", value & 0xFFFFFFFF))[0]


def constant(code: int, specimen: int) -> float | int | complex | bool:
    if specimen == 0:
        return 1
    if code == 2:
        return specimen != 1
    if code in (5, 7, 9, 3):
        width = {5: 8, 7: 16, 9: 32, 3: 64}[code]
        return -(2 ** (width - 1)) if specimen == 1 else 2
    if code in (6, 8, 10, 11):
        width = {6: 8, 8: 16, 10: 32, 11: 64}[code]
        return 2**width - 1 if specimen == 1 else 2
    real = -0.0 if specimen == 1 else math.nan
    return complex(real, -2.5 if specimen == 1 else 0.0) if code in (16, 17) else real


def typed_scalar(code: int, data: bytes) -> float | int:
    low, high = struct.unpack("<2Q", data)
    if code in (5, 7, 9, 3):
        expected = 2**64 - 1 if low >= 2**63 else 0
        if high != expected:
            raise ValueError("typed arange signed payload is not canonical")
        return signed(low)
    if high:
        raise ValueError("typed arange payload is not canonical")
    if code in (6, 8, 10, 11):
        return low
    if code == 14:
        return struct.unpack("<e", struct.pack("<H", low))[0]
    if code == 15:
        return struct.unpack("<f", struct.pack("<I", low << 16))[0]
    if code == 1:
        return float_word(low)
    if code == 4:
        return struct.unpack("<d", struct.pack("<Q", low))[0]
    if code in (2, 16, 17):
        return signed(low) if code == 2 else float(low)
    raise ValueError("typed arange source has no native/Python equivalent")


def apply(
    operation: tuple[str, bytes], inputs: list["torch.Tensor"], torch: ModuleType
) -> "torch.Tensor":
    name, attributes = operation
    if name == "arange" and len(attributes) == 64:
        tag, source, target, placement = struct.unpack("<4I", attributes[:16])
        if tag != 1 or placement > 1 or inputs:
            raise ValueError("invalid typed arange tag/placement/input count")
        values = tuple(
            typed_scalar(source, attributes[16 + index * 16 : 32 + index * 16])
            for index in range(3)
        )
        return torch.arange(*values, dtype=dtype(target, torch) if target else None)
    words = struct.unpack("<6Q", attributes)
    if name in ("ones", "full", "fill"):
        count, code, specimen, *reserved = words
        if count not in (0, 1, 17) or specimen > 2 or any(reserved) or name == "ones" and specimen:
            raise ValueError("invalid typed constant attributes")
        target = dtype(code, torch)
        scalar = constant(code, specimen)
        if name == "fill":
            if len(inputs) != 1 or inputs[0].dtype != target or tuple(inputs[0].shape) != (count,):
                raise ValueError("typed fill destination differs from attributes")
            return inputs[0].clone().fill_(scalar)
        if inputs:
            raise ValueError("constant constructors have no inputs")
        return (
            torch.ones((count,), dtype=target)
            if name == "ones"
            else torch.full((count,), scalar, dtype=target)
        )
    if name in ("empty", "empty_like", "ones_like", "zeros_like", "full_like"):
        geometry, code, specimen, *reserved = words
        if geometry > 6 or specimen > 2 or any(reserved) or name != "full_like" and specimen:
            raise ValueError("invalid allocation attributes")
        shape = {0: (), 1: (0,), 2: (1,), 4: (17, 2), 6: (17, 2)}.get(geometry, (17,))
        target = dtype(code, torch)
        if name == "empty":
            if inputs:
                raise ValueError("empty constructor has no inputs")
            output = torch.empty(shape, dtype=target)
        else:
            if len(inputs) != 1 or inputs[0].dtype != target or tuple(inputs[0].shape) != shape:
                raise ValueError("allocation template differs from attributes")
            if name == "full_like":
                output = torch.full_like(
                    inputs[0], constant(code, specimen), memory_format=torch.contiguous_format
                )
            else:
                output = getattr(torch, name)(inputs[0], memory_format=torch.contiguous_format)
        if name in ("empty", "empty_like"):
            output.fill_(1)
        return output
    if inputs:
        raise ValueError("construction takes no tensor inputs")
    count = signed(words[0])
    if name == "arange":
        return torch.arange(*map(signed, words[3:6]), dtype=torch.int64)
    real_dtype = dtype(words[5], torch) if words[5] else torch.float32
    if name == "linspace":
        return torch.linspace(float_word(words[3]), float_word(words[4]), count, dtype=real_dtype)
    generator = torch.Generator(device="cpu").manual_seed(words[1] ^ words[2])
    if name == "uniform":
        low = float_word(words[3])
        high = low + float_word(words[4])
        return torch.empty((count,), dtype=real_dtype).uniform_(low, high, generator=generator)
    if name == "normal":
        return torch.normal(
            float_word(words[3]),
            float_word(words[4]),
            size=(count,),
            generator=generator,
            dtype=real_dtype,
        )
    integer_dtype = dtype(words[5], torch) if words[5] else torch.int64
    if name == "randint":
        return torch.randint(
            signed(words[3]), signed(words[4]), (count,), generator=generator, dtype=integer_dtype
        )
    if name == "randperm":
        return torch.randperm(count, generator=generator, dtype=integer_dtype)
    raise ValueError(f"unknown constructor recipe: {name}")


def prepare_owning(request: "OperationRequest") -> tuple[int, int, bytearray | None]:
    opcode, revision, mode, count = struct.unpack("<4I", request.attributes)
    if (
        opcode != 27
        or revision != 1
        or mode > 4
        or count not in (0, 1, 16, 8192, 9625000, 38500000)
    ):
        raise ValueError("invalid owning constructor recipe")
    if mode not in (0, 4):
        if request.inputs.views:
            raise ValueError("fill construction takes no inputs")
        return mode, count, None
    if len(request.inputs.views) != 1:
        raise ValueError("owning import requires one packed F32 source")
    view = request.inputs.views[0]
    base = next(base for base in request.inputs.bases if base.name == view.base_id)
    if (
        base.dtype != "f32"
        or base.tensor.shape != (count,)
        or view.shape != (count,)
        or view.recipe != "identity"
        or view.strides != (4,)
        or view.offset
    ):
        raise ValueError("owning import source must match its packed immutable fixture")
    return mode, count, bytearray(base.tensor.data)


def owning(prepared: tuple[int, int, bytearray | None], torch: ModuleType) -> "torch.Tensor":
    mode, count, source = prepared
    if mode in (0, 4):
        return (
            torch.empty((0,), dtype=torch.float32)
            if count == 0
            else torch.frombuffer(source, dtype=torch.float32).clone()
        )
    if mode == 1:
        return torch.zeros((count,), dtype=torch.float32)
    if mode == 2:
        return torch.ones((count,), dtype=torch.float32)
    return torch.full((count,), 0.25, dtype=torch.float32)


def owning_inputs(
    prepared: tuple[int, int, bytearray | None], torch: ModuleType
) -> tuple[list["torch.Tensor"], list["torch.Tensor | None"], list["torch.Tensor"]]:
    """Expose the preloaded host source for metadata without a second host allocation."""
    mode, count, source = prepared
    if mode not in (0, 4):
        return [], [], []
    view = (
        torch.empty((0,), dtype=torch.float32)
        if count == 0
        else torch.frombuffer(source, dtype=torch.float32)
    )
    return [view], [None], [view]
