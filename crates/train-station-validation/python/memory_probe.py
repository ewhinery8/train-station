"""Matched memory-v1 numeric lifetimes; reference engines have no candidate pool knobs."""

from concurrent.futures import ThreadPoolExecutor
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class MemoryProbe:
    def __init__(self, case: int, torch: ModuleType) -> None:
        self._case = case
        self._torch = torch
        shape = {0: (), 5: (65, 65), 6: (2, 65, 65), 13: (262144,), 14: (524288,)}.get(
            case, (16384,)
        )
        self._left = torch.ones(shape, dtype=torch.float32, requires_grad=case in (4, 8, 9))
        self._right = torch.ones(shape, dtype=torch.float32)
        self._outputs = []
        self._retained = []

    def run(self) -> None:
        torch, case = self._torch, self._case
        if case == 1:
            for size in (0, 1, 17, 4097, 65536, 31):
                input = torch.ones((size,), dtype=torch.float32)
                self._outputs.append(input * input)
        elif case == 2:
            value = self._left
            for _ in range(128):
                value = value * self._right
            self._outputs.append(value)
        elif case == 3:
            self._outputs = [self._left * self._right for _ in range(16)]
        elif case == 4:
            output = self._left * self._left
            output.sum().backward(retain_graph=True)
            self._outputs.append(output)
        elif case in (5, 6):
            right = self._right.transpose(-2, -1)
            for epoch in range(4):
                if epoch:
                    right = torch.ones_like(self._left).transpose(-2, -1)
                    self._retained.append(right)
                for _ in range(2):
                    self._outputs = [
                        torch.matmul(self._left, right) + torch.matmul(self._left, right)
                    ]
        elif case == 7:

            def handoff() -> None:
                self.check(self._left * self._left, 1.0)

            with ThreadPoolExecutor(max_workers=1) as worker:
                worker.submit(handoff).result()
        elif case in (8, 9):

            def gradient_work() -> "torch.Tensor":
                input = self._left.detach().clone().requires_grad_(True)
                return torch.autograd.grad((input * input).sum(), input)[0]

            with ThreadPoolExecutor(max_workers=1) as worker:
                gradient = worker.submit(gradient_work).result()
            self.check(gradient, 2.0)
            if case == 8:
                self._left.grad = gradient
            self._outputs.append(self._left)
        elif case == 10:
            self._outputs = [torch.ones((65536,), dtype=torch.float32) for _ in range(48)]
        elif case == 11:
            for _ in range(16):
                input = torch.ones((17,), dtype=torch.float32)
                self.check(input * input, 1.0)
        else:
            if case == 15:
                try:
                    self._left * torch.ones((3,), dtype=torch.float32)
                except RuntimeError:
                    pass
                else:
                    raise ValueError("memory invalid shape was accepted")
            self._outputs = [(self._left * self._right) * self._right]
        self.verify()

    def trim_boundary(self, live_trim: bool) -> None:
        if live_trim and self._case == 4:
            self._left.grad = None
            self._outputs[0].sum().backward()
        self.verify()

    def observe(self, phase: int) -> list[float]:
        gradient = self._left.grad
        return [
            float(phase),
            float(len(self._outputs)),
            float(sum(output.numel() for output in self._outputs)),
            sum(output.double().sum().item() for output in self._outputs),
            float(gradient.numel()) if gradient is not None else 0.0,
            gradient.double().sum().item() if gradient is not None else 0.0,
        ]

    def check(self, value: "torch.Tensor", expected: float) -> None:
        if not bool((value == expected).all()):
            raise ValueError("memory numeric lifecycle differs from analytic oracle")

    def verify(self) -> None:
        for output in self._outputs:
            self.check(output, 130.0 if self._case in (5, 6) else 1.0)
        if self._left.grad is not None:
            self.check(self._left.grad, 2.0)
        if self._case == 9 and self._left.grad is not None:
            raise ValueError("canceled gradient work published a gradient")


def memory_lifecycle(
    words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType
) -> "torch.Tensor":
    if (
        len(words) != 7
        or words[:2] != (29, 1)
        or inputs
        or words[2] >= 16
        or words[3] > 8
        or words[4] > 1
        or words[5] > 1
        or (words[6] != 0 if words[3] == 8 else not 1 <= words[6] <= 4)
    ):
        raise ValueError("memory lifecycle revision, case, policy or phases differ")
    case, small, live_trim = words[2], bool(words[4]), bool(words[5])
    live = MemoryProbe(case, torch)
    packet = live.observe(0)
    live.run()
    packet.extend(live.observe(1))
    live.trim_boundary(live_trim)
    packet.extend(live.observe(2))
    del live
    packet.extend((3.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    count = 4 if small else 32768 if case == 10 else 1024
    for _ in range(count):
        input = torch.ones((16,), dtype=torch.float32)
        output = input * input
        if not bool((output == 1.0).all()):
            raise ValueError("small memory completion failed")
        del input, output
    packet.extend((4.0, float(count), 16.0 * count, 16.0 * count, 0.0, 0.0))
    packet.extend((5.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    regrown = MemoryProbe(case, torch)
    regrown.run()
    packet.extend(regrown.observe(6))
    del regrown
    packet.extend((7.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    return torch.tensor(packet, dtype=torch.float64)
