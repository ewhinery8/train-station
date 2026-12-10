"""Public eager dispatch for composed validation graph recipes."""

import struct
from types import ModuleType
from typing import TYPE_CHECKING

from adamw import run as frozen_adamw
from functional_item import run as functional_item
from handoff_probe import handoff_lifecycle
from historical_graph import run as historical_graph
from iteration import run as iteration
from memory_probe import memory_lifecycle
from practical import practical
from workloads import deferred_chain, two_layer, workload

if TYPE_CHECKING:
    import torch


def graph_operation(
    attributes: bytes, inputs: list["torch.Tensor"], torch: ModuleType
) -> "torch.Tensor":
    if not attributes or len(attributes) % 4:
        raise ValueError("graph probe attributes must be whole U32 words")
    words = struct.unpack("<" + "I" * (len(attributes) // 4), attributes)
    if words[0] in (6, 8) or words[:2] == (9, 0):
        return historical_graph(words, inputs, torch)
    if words[0] == 9:
        if len(words) != 3 or words[1] != 3 or not 7 <= words[2] <= 11 or len(inputs) != 3:
            raise ValueError("CUDA chain requires mode3, path7..11 and three distinct inputs")
        if any(str(value.device) != "cuda:0" for value in inputs):
            raise ValueError("CUDA chain input is on the wrong device")
        return torch.mul(torch.add(inputs[0], inputs[1]), inputs[2])
    if words[0] == 35:
        if len(words) != 3 or words[1] != 1 or words[2] > 1 or len(inputs) != 1:
            raise ValueError("CUDA transfer requires revision1, direction0/1 and one input")
        source = inputs[0]
        upload = words[2] == 0
        if tuple(source.shape) != (17,) or source.dtype != torch.float32 or source.requires_grad:
            raise ValueError("CUDA transfer requires an untracked F32[17] source")
        if str(source.device) != ("cpu" if upload else "cuda:0"):
            raise ValueError("CUDA transfer source placement differs")
        return source.to("cuda:0" if upload else "cpu", non_blocking=False, copy=True)
    if words[0] in (31, 32, 33, 34):
        return practical(words, inputs, torch)
    if words[0] == 29:
        return memory_lifecycle(words, inputs, torch)
    if words[0] == 30:
        return handoff_lifecycle(words, inputs, torch)
    if words[0] == 28:
        if len(inputs) != 5:
            raise ValueError("recipe requires 5 inputs")
        return two_layer(words, inputs, torch)
    if words[0] == 26:
        return frozen_adamw(words, inputs, torch)
    if words[0] == 25:
        return iteration(words, inputs, torch)
    if words[0] == 36:
        return functional_item(words, inputs, torch)
    if words[0] == 19:
        return workload(words, inputs, torch)
    if words[0] == 24:
        if len(inputs) != 1:
            raise ValueError("recipe requires 1 inputs")
        return deferred_chain(words, inputs, torch)
    raise ValueError(f"Python graph recipe is not implemented for opcode {words[0]}")
