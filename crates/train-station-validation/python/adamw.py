"""B5's heterogeneous AdamW public separate/in-place reference lifecycles."""

import math
import struct
from types import ModuleType
from typing import TYPE_CHECKING

from iteration import observe

if TYPE_CHECKING:
    import torch

SHAPES = ((64, 64), (64,), (8, 64))


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def coefficients(step: int) -> tuple[float, ...]:
    learning_rate, beta1, beta2 = f32(0.05), f32(0.9), f32(0.99)

    def power(beta: float) -> float:
        result, factor, count = 1.0, beta, step
        while count:
            if count & 1:
                result *= factor
            factor *= factor
            count >>= 1
        return result

    return (
        beta1,
        beta2,
        f32(1 - beta1),
        f32(1 - beta2),
        f32(1 - f32(learning_rate * f32(0.2))),
        f32(1e-6),
        f32(math.sqrt(1 - power(beta2))),
        f32(learning_rate / (1 - power(beta1))),
    )


class PreparedAdamW:
    def __init__(self, words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType):
        if len(words) != 4 or words[:2] != (26, 1) or words[2] > 2 or words[3] > 3:
            raise ValueError("B5 AdamW requires opcode 26, revision 1, variant and control")
        _, _, variant, control = words
        if len(inputs) != 60:
            raise ValueError("B5 AdamW requires 12 parameters and four sets of 12 gradients")
        for ordinal, input in enumerate(inputs):
            if (
                input.dtype != torch.float32
                or input.device.type != "cpu"
                or tuple(input.shape) != SHAPES[ordinal % 12 % 3]
                or not input.is_contiguous()
                or input.storage_offset()
            ):
                raise ValueError("B5 AdamW input shape/dtype/layout mismatch")
            if (
                ordinal >= 12
                and ordinal % 12 == 10
                and control & 2
                and input.view(torch.int32).ne(0).any().item()
            ):
                raise ValueError("B5 AdamW present-zero gradient must contain positive zero")
        self._torch, self._inputs = torch, inputs
        self._variant, self._control = variant, control
        self._parameters = [input.clone() for input in inputs[:12]]
        self._first = [torch.zeros_like(parameter) for parameter in self._parameters]
        self._second = [torch.zeros_like(parameter) for parameter in self._parameters]
        self._coefficients = tuple(coefficients(update + 1) for update in range(4))
        self._snapshots = None

    def reset(self) -> None:
        with self._torch.no_grad():
            for parameter, initial, first, second in zip(
                self._parameters, self._inputs[:12], self._first, self._second, strict=True
            ):
                parameter.copy_(initial)
                first.zero_()
                second.zero_()
        self._snapshots = None

    def invoke(self, capture: bool) -> None:
        active = 11 if self._control & 1 else 12
        snapshots = [] if capture else None
        with self._torch.no_grad():
            for update in range(4):
                beta1, beta2, complement1, complement2, decay, epsilon, correction, scale = (
                    self._coefficients[update]
                )
                for index in range(active):
                    parameter, first, second = (
                        self._parameters[index],
                        self._first[index],
                        self._second[index],
                    )
                    gradient = self._inputs[12 + 12 * update + index]
                    parameter.mul_(decay)
                    if self._variant == 1:
                        first.lerp_(gradient, complement1)
                        second.mul_(beta2).addcmul_(gradient, gradient, value=complement2)
                        denominator = second.sqrt().div(correction).add(epsilon)
                        parameter.addcdiv_(first, denominator, value=-scale)
                    else:
                        first.mul_(beta1).add_(gradient.mul(complement1))
                        second.mul_(beta2).add_(gradient.square().mul(complement2))
                        denominator = second.sqrt().div(correction).add(epsilon)
                        parameter.sub_(first.div(denominator).mul(scale))
                if capture:
                    snapshots.append(
                        tuple(
                            tuple(value.clone() for value in group)
                            for group in (self._parameters, self._first, self._second)
                        )
                    )
        self._snapshots = snapshots

    def observe(self) -> "torch.Tensor":
        if self._snapshots is None:
            raise ValueError("AdamW invocation did not retain observation snapshots")
        packet = [1, self._variant, self._control, 4, 12]
        active = 11 if self._control & 1 else 12
        for update, (parameters, first, second) in enumerate(self._snapshots):
            for index in range(12):
                present = index < active
                packet.extend((update + 1 if present else 0, int(present)))
                observe(parameters[index], packet, self._torch)
                if present:
                    observe(self._inputs[12 + 12 * update + index], packet, self._torch)
                observe(first[index], packet, self._torch)
                observe(second[index], packet, self._torch)
        return self._torch.tensor(packet, dtype=self._torch.int64)


def run(words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType) -> "torch.Tensor":
    prepared = PreparedAdamW(words, inputs, torch)
    prepared.invoke(capture=True)
    return prepared.observe()
