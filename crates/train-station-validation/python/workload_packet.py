"""Workload ABI 15 decoding and immutable per-update observation packets."""

import struct
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class Workload:
    def __init__(self, words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType):
        if len(words) < 7 or words[:2] != (19, 15):
            raise ValueError("unknown workload ABI")
        _, _, self.kind, self.steps, precision, self.optimizer, self.flags = words[:7]
        if self.steps < 3 or precision > 1 or self.flags & ~4194303:
            raise ValueError("workload requires three updates, known precision and update scope")
        if self.optimizer not in ((1, 2) if self.kind == 5 else (0,)):
            raise ValueError("workload optimizer does not match its kind")
        self.dtype = torch.float64 if precision else torch.float32
        self.words = words[7:]
        self.inputs = inputs
        self.torch = torch
        self.pieces: list["torch.Tensor"] = []
        self.capture = True

    def real(self, position: int) -> float:
        return struct.unpack("<f", struct.pack("<I", self.words[position]))[0]

    def validate(self, word_count: int, flags: int, input_count: int) -> None:
        if len(self.words) != word_count or self.flags & ~flags or len(self.inputs) != input_count:
            raise ValueError("malformed workload attributes or input count")

    def leaf(self, position: int) -> "torch.Tensor":
        return self.inputs[position].to(self.dtype).detach().clone().requires_grad_(True)

    def parameters(self, count: int) -> list["torch.Tensor"]:
        return [self.leaf(position) for position in range(count)]

    def put(self, *values: "torch.Tensor") -> None:
        if not self.capture:
            return
        for value in values:
            self.pieces.append(value.detach().clone().reshape(-1).to(self.dtype))

    def gradients(self, parameters: list["torch.Tensor"]) -> None:
        for parameter in parameters:
            self.put(self.torch.full((1,), float(parameter.grad is not None), dtype=self.dtype))
        for parameter in parameters:
            self.put(self.torch.zeros_like(parameter) if parameter.grad is None else parameter.grad)

    def sgd(self, parameters: list["torch.Tensor"], rate: float, momentum: float = 0.5):
        return self.torch.optim.SGD(
            parameters,
            lr=rate,
            momentum=momentum,
            nesterov=bool(self.flags & 2),
            foreach=False,
            fused=False,
        )

    def sgd_step(self, parameters: list["torch.Tensor"], optimizer) -> None:
        optimizer.step()
        self.put(*parameters)
        for parameter in parameters:
            state = optimizer.state[parameter]
            self.put(
                state["momentum_buffer"]
                if "momentum_buffer" in state
                else self.torch.zeros_like(parameter)
            )
        optimizer.zero_grad(set_to_none=True)

    def finish(self) -> "torch.Tensor | None":
        return self.torch.cat(self.pieces) if self.capture else None
