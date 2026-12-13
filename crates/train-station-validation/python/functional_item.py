"""Prepared functional item gradients, distinct from implicit backward slots."""

import warnings
from types import ModuleType
from typing import TYPE_CHECKING

from iteration import bitwords

if TYPE_CHECKING:
    import torch


def validate_words(words: tuple[int, ...]) -> tuple[int, int]:
    if len(words) != 4 or words[:2] != (36, 1) or words[2] > 1 or words[3] not in (1, 8, 64):
        raise ValueError("functional-item-vjp requires revision1, scalar/slab and K=1,8,64")
    return words[2], words[3]


class PreparedFunctional:
    """The parent, selected views and seeds survive every retained first-order request."""

    def __init__(
        self, words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType
    ) -> None:
        self._kind, self._count = validate_words(words)
        if len(inputs) != 1:
            raise ValueError("functional-item-vjp requires one parent")
        source = inputs[0]
        if (
            tuple(source.shape) != (512, 512)
            or source.dtype != torch.float32
            or source.device.type != "cpu"
            or not source.is_contiguous()
            or source.storage_offset() != 0
            or source.requires_grad
            or bool(torch.any(source.view(torch.int32) != 0))
        ):
            raise ValueError("functional-item-vjp requires an untracked packed F32 CPU zero parent")
        self._torch = torch
        self._parent = source.detach().requires_grad_(True)
        with torch.enable_grad():
            self._items = [
                self._parent.select(1, index * 7)
                if self._kind
                else self._parent.select(0, index * 4093 // 512).select(0, index * 4093 % 512)
                for index in range(self._count)
            ]
            self._seeds = [
                torch.full_like(item, index + 2) for index, item in enumerate(self._items)
            ]
        self._packet = None

    def reset(self) -> None:
        self._packet = None

    def invoke(self, *, capture: bool) -> None:
        gradient = self._torch.autograd.grad(
            self._items,
            (self._parent,),
            self._seeds,
            retain_graph=True,
            create_graph=False,
            allow_unused=False,
        )[0]
        if capture:
            # Reading a non-retained view's public grad warns, although absence is the proof.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                untouched = self._parent.grad is None and all(
                    item.grad is None for item in self._items
                )
            if not untouched:
                raise ValueError("functional-item-vjp changed an implicit gradient slot")
            packet = [1, self._kind, self._count, 512, 512, 0, 0]
            packet.extend(bitwords(gradient, self._torch))
            self._packet = self._torch.tensor(packet, dtype=self._torch.int64)
        # CPU autograd has completed; the result's final reference drops before returning.
        del gradient

    def observe(self) -> "torch.Tensor":
        if self._packet is None:
            raise ValueError("functional-item-vjp capture absent")
        return self._packet


def run(words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType) -> "torch.Tensor":
    owner = PreparedFunctional(words, inputs, torch)
    owner.invoke(capture=True)
    return owner.observe()
