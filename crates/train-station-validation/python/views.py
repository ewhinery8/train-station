"""Public view, indexing, copy and cast recipes with native attribute identities."""

import struct
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

DTYPE_CODES = {
    1: "float32",
    2: "bool",
    3: "int64",
    4: "float64",
    5: "int8",
    6: "uint8",
    7: "int16",
    8: "uint16",
    9: "int32",
    10: "uint32",
    11: "uint64",
    14: "float16",
    15: "bfloat16",
    16: "complex64",
    17: "complex128",
}


def basic_index(attributes: bytes) -> tuple[int | slice | type(Ellipsis) | None, ...]:
    if len(attributes) < 8:
        raise ValueError("index attributes are truncated")
    count = struct.unpack("<q", attributes[:8])[0]
    if count < 0 or count > 64 or len(attributes) != 8 + count * 32:
        raise ValueError("invalid index attribute count")
    specs = []
    for tag, first, second, step in struct.iter_unpack("<4q", attributes[8:]):
        if tag == 0:
            specs.append(first)
        elif tag == 1:
            specs.append(
                slice(
                    None if first == -(2**63) else first,
                    None if second == -(2**63) else second,
                    step,
                )
            )
        elif tag == 2:
            specs.append(Ellipsis)
        elif tag == 3:
            specs.append(None)
        else:
            raise ValueError("unknown index attribute tag")
    return tuple(specs)


def view_probe(attributes: bytes, input: "torch.Tensor") -> "torch.Tensor":
    if not attributes or len(attributes) % 4:
        raise ValueError("view probe attributes must be whole words")
    words = struct.unpack("<" + "I" * (len(attributes) // 4), attributes)
    if words[0] == 1 and len(words) >= 2 and len(words) == 2 + words[1]:
        return input.expand(words[2:])
    if words[0] == 4 and len(words) == 4:
        axis, start = (value if value < 2**31 else value - 2**32 for value in words[1:3])
        return input.narrow(axis, start, words[3])
    if words[0] not in (2, 3) or len(words) != (4 if words[0] == 2 else 6):
        raise ValueError("unknown or malformed view probe")
    axis, start, end = words[1:4]
    if axis >= input.ndim or start > end or end > input.shape[axis]:
        raise ValueError("view slice bounds")
    value = input.narrow(axis, start, end - start)
    return value if words[0] == 2 else value.transpose(words[4], words[5])


def cast(attributes: bytes, input: "torch.Tensor", torch: ModuleType) -> "torch.Tensor":
    code, mode = struct.unpack("<2I", attributes)
    if code not in DTYPE_CODES or mode > 2:
        raise ValueError("unsupported cast dtype/mode")
    target = getattr(torch, DTYPE_CODES[code])
    source = input.dtype
    if mode != 1 and not (target.is_floating_point or target.is_complex or source == torch.bool):
        if source.is_floating_point or source.is_complex:
            raise ValueError("exact/saturating cast has no native equivalent for this dtype pair")
        if target == torch.bool:
            raise ValueError("exact/saturating cast to Bool has no native equivalent")
        source_info, target_info = torch.iinfo(source), torch.iinfo(target)
        if target_info.min > source_info.min or target_info.max < source_info.max:
            raise ValueError("exact/saturating narrowing has no native equivalent")
    return input.to(target)


def apply(
    operation: tuple[str, bytes], inputs: list["torch.Tensor"], torch: ModuleType
) -> "torch.Tensor":
    name, attributes = operation
    if name == "copy":
        if not attributes and 1 <= len(inputs) <= 2:
            return inputs[-1].clone()
        if attributes == b"\1" and len(inputs) == 2:
            return torch.empty(
                inputs[0].shape, dtype=inputs[0].dtype, device=inputs[0].device
            ).copy_(inputs[1])
        raise ValueError("invalid owning copy recipe")
    if len(inputs) != (2 if name == "set_index" else 1):
        raise ValueError("invalid view/index input count")
    input = inputs[0]
    if name == "compact":
        if attributes:
            raise ValueError("compact accepts no attributes")
        return input.contiguous()
    if name == "view_probe":
        return view_probe(attributes, input)
    if name == "select":
        return input.select(*struct.unpack("<2q", attributes))
    if name == "unfold":
        return input.unfold(*struct.unpack("<3q", attributes))
    if name in ("index", "set_index"):
        index = basic_index(attributes)
        if name == "index":
            return input[index]
        output = input.clone()
        output[index] = inputs[1]
        return output
    if name == "cast":
        return cast(attributes, input, torch)
    raise ValueError(f"unknown view/index recipe: {name}")
