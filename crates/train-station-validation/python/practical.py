"""Frozen public operation controls and invocation-owned mutable destinations."""

from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def _inputs(inputs: list["torch.Tensor"], torch: ModuleType) -> None:
    if any(value.dtype != torch.float32 or value.device.type != "cpu" for value in inputs):
        raise ValueError("practical recipe requires F32 CPU inputs")


class PreparedPractical:
    """Three rotating output slots or a destination reset outside warm compute."""

    def __init__(
        self, words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType
    ) -> None:
        _inputs(inputs, torch)
        if len(words) < 2 or words[1] != 1 or words[0] not in (32, 33):
            raise ValueError("prepared practical recipe requires revision 1")
        if words[0] == 32:
            if (
                len(words) != 7
                or words[2] > 1
                or words[3] > 1
                or words[4] not in (16, 8192, 16777216)
                or words[5:] != (6, 1 << 30)
                or len(inputs) != 6
            ):
                raise ValueError(
                    "rotating slots require three input pairs and six rounds under 1 GiB"
                )
            count = words[4]
        else:
            if (
                len(words) != 4
                or words[2] > 3
                or words[3] not in (16, 8192, 65536, 1048576)
                or len(inputs) != 2
            ):
                raise ValueError("destination mode or count differs from frozen definition")
            count = words[3]
        if any(tuple(value.shape) != (count,) for value in inputs):
            raise ValueError("practical input shape differs from frozen count")
        self._words, self._inputs, self._torch = words, inputs, torch
        self.reset()

    def reset(self) -> None:
        torch, words, inputs = self._torch, self._words, self._inputs
        self._outputs = []
        self._packet = None
        self._alias = self._saved = self._seed = None
        if words[0] == 32:
            self._slots = [torch.zeros_like(inputs[0]) for _ in range(3)]
            return
        target = inputs[0].detach().clone()
        mode = words[2]
        if mode == 3:
            base = torch.zeros(target.numel() + 2, dtype=target.dtype)
            base[1:-1].copy_(target)
            self._alias = base
            target = base[1:-1]
        elif mode == 2:
            with torch.enable_grad():
                target.requires_grad_(True)
                self._alias = target
                self._saved = torch.square(target)
                self._seed = torch.tensor(
                    [(index % 7 - 3) / 8 for index in range(target.numel())],
                    dtype=target.dtype,
                )
        elif mode == 1:
            self._alias = target
        self._slots = [target]

    def invoke(self, *, capture: bool = True) -> None:
        torch, words = self._torch, self._words
        self._outputs = []
        if words[0] == 32:
            sums = [None] * 3
            with torch.no_grad():
                for iteration in range(6):
                    slot = iteration % 3
                    self._slots[slot] = (
                        torch.add(self._inputs[2 * slot], self._inputs[2 * slot + 1])
                        if words[2] == 0
                        else self._inputs[2 * slot].clone()
                    )
                    if words[3]:
                        sums[slot] = torch.sum(self._slots[slot])
            self._outputs = sums if words[3] else self._slots.copy()
            self._finish(capture)
            return
        with torch.no_grad():
            if words[2] != 0:
                self._slots[0] = self._slots[0].contiguous().clone()
            self._slots[0].add_(self._inputs[1])
        self._outputs.append(self._slots[0])
        if self._alias is not None:
            self._outputs.append(self._alias)
        if self._saved is not None:
            self._saved.backward(self._seed)
            self._outputs.append(self._alias.grad)
        self._finish(capture)

    def _finish(self, capture: bool) -> None:
        with self._torch.no_grad():
            self._packet = (
                self._torch.cat([output.reshape(-1) for output in self._outputs])
                if capture
                else None
            )
        self._outputs.clear()
        self._slots.clear()
        self._alias = self._saved = self._seed = None

    def observe(self) -> "torch.Tensor":
        if self._packet is None:
            raise ValueError("practical observation requires captured invocation")
        return self._packet


def practical(
    words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType
) -> "torch.Tensor":
    _inputs(inputs, torch)
    if len(words) < 2 or words[1] != 1:
        raise ValueError("practical recipe requires revision 1")
    if words[0] in (32, 33):
        owner = PreparedPractical(words, inputs, torch)
        owner.invoke()
        return owner.observe()
    with torch.no_grad():
        if words[0] == 31:
            if (
                len(words) != 2
                or len(inputs) != 3
                or tuple(inputs[0].shape) not in ((1, 64), (256, 64))
                or tuple(inputs[1].shape) != (64, 64)
                or tuple(inputs[2].shape) != (64,)
            ):
                raise ValueError("epilogue geometry differs from frozen definition")
            return torch.relu(torch.nn.functional.linear(*inputs))
        if words[0] != 34 or len(words) != 3 or words[2] > 4:
            raise ValueError("unknown inline attribute mode")
        mode = words[2]
        if len(inputs) != (3 if mode == 1 else 2 if mode in (3, 4) else 1):
            raise ValueError("inline attribute operand count differs")
        input = inputs[0]
        if tuple(input.shape) not in ((4, 7), (16,), (256, 1024)) or (
            mode <= 1 and input.ndim != 2
        ):
            raise ValueError("inline attribute geometry differs from frozen definition")
        if mode == 0:
            return torch.softmax(input, dim=1)
        if mode == 1:
            return torch.nn.functional.layer_norm(
                input, input.shape[1:], inputs[1], inputs[2], eps=1e-5
            )
        if mode == 2:
            return torch.add(input, 0.25)
        if mode == 3:
            mask = torch.tensor(
                [index % 3 == 0 for index in range(input.numel())], dtype=torch.bool
            ).reshape(input.shape)
            return torch.where(mask, input, inputs[1])
        return torch.add(input, inputs[1])
