"""Iteration-v1 public views, logical traversal, retained item gradients and final drop."""

import math
import struct
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

BASE_SHAPES = ((0, 3), (3, 5), (1024, 1025), (33, 17), (18,), (17,), (1, 33), (1,) * 15 + (3, 5))


def item(view: "torch.Tensor", axis: int, index: int) -> "torch.Tensor":
    if axis >= 0:
        return view.select(axis, index)
    result = view
    trailing = view.numel()
    for extent in view.shape:
        trailing //= extent
        coordinate, index = divmod(index, trailing)
        result = result.select(0, coordinate)
    return result


def bitwords(tensor: "torch.Tensor", torch: ModuleType) -> list[int]:
    values = tensor.detach().cpu().contiguous().reshape(-1)
    if tensor.element_size() == 4:
        return [value & 0xFFFFFFFF for value in values.view(torch.int32).tolist()]
    return values.view(torch.int64).tolist()


def observe(tensor: "torch.Tensor", packet: list[int], torch: ModuleType) -> None:
    packet.extend((tensor.ndim, *tensor.shape, tensor.numel(), *bitwords(tensor, torch)))


def sparse(
    tensors: tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"],
    axis: int,
    packet: list[int],
    torch: ModuleType,
) -> None:
    base, view, seed = tensors
    if seed.shape != view.shape or seed.dtype != view.dtype:
        raise ValueError("iteration-v1 sparse seed shape/dtype mismatch")
    count = view.numel() if axis < 0 else view.shape[axis]
    if count == 0:
        packet.append(0)
        return
    indices = (0, count - 1) if count > 1 else (0,)
    selected = [item(view, axis, index) for index in indices]
    for value, index in zip(selected, indices):
        value.retain_grad()
        value.backward(item(seed, axis, index), retain_graph=True)
    packet[5] = len(selected)
    packet[6] = base.numel() + 2 * sum(value.numel() for value in selected)
    packet.append(1 + 2 * len(selected))
    observe(base.grad, packet, torch)
    for value in selected:
        observe(value, packet, torch)
        observe(value.grad, packet, torch)
    base.grad = None


def run(words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType) -> "torch.Tensor":
    if len(words) != 5 or words[:2] != (25, 1) or words[2] > 4 or words[3] > 7:
        raise ValueError("iteration-v1 requires five valid recipe words")
    _, _, mode, geometry, axis_word = words
    axis = -1 if axis_word == 2**32 - 1 else axis_word
    valid = (
        axis == -1
        if mode == 2
        else (
            axis == 0
            if geometry == 0
            else axis in (0, 1)
            if geometry in (1, 2, 3, 6)
            else axis == -1
            if geometry in (4, 5)
            else axis in (-1, 16)
        )
    )
    if not valid or (mode == 3 and geometry == 0):
        raise ValueError("inapplicable iteration-v1 axis or empty bulk")
    if geometry == 5:
        raise ValueError("iteration-v1 reverse has no equal-layout PyTorch view")
    if len(inputs) != (2 if mode == 4 else 1):
        raise ValueError("iteration-v1 input count differs from lifecycle")
    input = inputs[0]
    if (
        tuple(input.shape) != BASE_SHAPES[geometry]
        or input.dtype not in (torch.float32, torch.float64)
        or input.device.type != "cpu"
    ):
        raise ValueError("iteration-v1 base shape/dtype/device mismatch")
    packet = [1, mode, geometry, axis, input.element_size(), 0, 0]
    with torch.set_grad_enabled(mode == 4):
        base = input.detach().requires_grad_(mode == 4)
        if geometry == 3:
            view = base.transpose(0, 1)
        elif geometry == 4:
            view = base.narrow(0, 1, 17)
        elif geometry == 6:
            view = base.expand((17, 33))
        else:
            view = base
        count = view.numel() if axis < 0 else view.shape[axis]
        if mode == 0:
            packet[5] = int(count > 0)
            packet.append(packet[5])
            if count:
                value = item(view, axis, 0)
                packet[6] = value.numel()
                observe(value, packet, torch)
        elif mode == 1:
            items = [item(view, axis, index) for index in range(count)]
            packet[5], packet[6] = len(items), view.numel()
            packet.append(len(items))
            for value in items:
                observe(value, packet, torch)
        elif mode == 2:
            checksum = 0
            for index in range(view.numel()):
                value = item(view, -1, index).item()
                bits = struct.unpack(
                    "<I" if input.element_size() == 4 else "<Q",
                    struct.pack("<f" if input.element_size() == 4 else "<d", value),
                )[0]
                checksum = (checksum + bits) % 2**64
            packet[6] = math.prod(view.shape)
            packet.append(checksum if checksum < 2**63 else checksum - 2**64)
        elif mode == 3:
            items = [item(view, axis, index).square() for index in range(count)]
            output = torch.stack(items, dim=0 if axis < 0 else axis)
            packet[5], packet[6] = len(items), output.numel()
            packet.append(1)
            observe(output, packet, torch)
        else:
            sparse((base, view, inputs[1]), axis, packet, torch)
    return torch.tensor(packet, dtype=torch.int64)
