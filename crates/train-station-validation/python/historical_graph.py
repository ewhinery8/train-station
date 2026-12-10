"""Public eager equivalents of the frozen TS77 fusion and physical graph recipes."""

from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def run(words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType) -> "torch.Tensor":
    if words not in ((6, 0), (6, 2), (8, 1, 1), (9, 0, 1), (9, 0, 2)):
        raise ValueError("historical graph attributes have no matched frozen CPU recipe")
    if len(inputs) != 2:
        raise ValueError("historical graph requires two operands")
    if any(value.dtype != torch.float32 or value.device.type != "cpu" for value in inputs):
        raise ValueError("historical graph requires F32 CPU operands")
    left, right = inputs
    if words[0] == 8:
        squared = torch.square(right)
        first = torch.matmul(left, squared)
        second = torch.matmul(left, squared)
        return torch.add(first, second)
    return torch.mul(torch.add(left, right), left)
