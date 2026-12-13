"""Public Python workload ABI 15, with independent family compositions."""

from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from prepared_mlp import PreparedMlp
from workload_attention import transformer
from workload_conv import convolution, normalization
from workload_losses import class_loss, embedding, group_norm, losses
from workload_packet import Workload
from workload_recurrent import recurrent


def mlp(words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType) -> "torch.Tensor":
    prepared = PreparedMlp(words, inputs, torch)
    prepared.invoke(capture=True)
    return prepared.observe()


def workload(
    words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType
) -> "torch.Tensor":
    if words == (19, 15, 0):
        return torch.full((1,), 15.0, dtype=torch.float32)
    if len(words) >= 3 and words[2] in (1, 14):
        return mlp(words, inputs, torch)
    prepared = PreparedWorkload(words, inputs, torch)
    prepared.invoke(capture=True)
    return prepared.observe()


class PreparedWorkload:
    """Owns a family composition suspended after construction and after completion."""

    def __init__(
        self, words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType
    ) -> None:
        self._torch = torch
        self._words, self._inputs = words, inputs.copy()
        self._program = None
        self.reset()

    def reset(self) -> None:
        if self._program is not None:
            self._program.close()
        self._output = None
        self._completed = False
        self._run = Workload(self._words, self._inputs, self._torch)
        family = {
            2: class_loss,
            3: convolution,
            4: normalization,
            5: transformer,
            6: losses,
            7: losses,
            8: losses,
            9: embedding,
            10: group_norm,
            11: recurrent,
            12: recurrent,
            13: recurrent,
        }.get(self._run.kind)
        if family is None:
            raise ValueError("prepared workload requires a non-MLP family")
        self._program = family(self._run)
        self._parameters = next(self._program)

    def invoke(self, capture: bool) -> None:
        if self._completed:
            raise ValueError("prepared workload requires reset before another invocation")
        self._run.capture = capture
        with self._torch.enable_grad():
            self._output = next(self._program)
        self._completed = True

    def observe(self) -> "torch.Tensor":
        if not self._completed or self._output is None:
            raise ValueError("workload observation requires captured completion")
        return self._output

    def publications(self) -> list["torch.Tensor"]:
        return self._parameters.copy()


def two_layer(
    words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType
) -> "torch.Tensor":
    if words != (28, 1):
        raise ValueError("two-layer graph requires opcode 28 and revision 1")
    if any(
        input.dtype != torch.float32
        or input.device.type != "cpu"
        or input.ndim != (1 if index in (1, 3) else 2)
        for index, input in enumerate(inputs)
    ):
        raise ValueError("two-layer graph requires F32 CPU matrix weights/input and vector biases")
    hidden = torch.relu(torch.nn.functional.linear(inputs[4], inputs[0], inputs[1]))
    return torch.nn.functional.linear(hidden, inputs[2], inputs[3])


def deferred_chain(
    words: tuple[int, ...], inputs: list["torch.Tensor"], torch: ModuleType
) -> "torch.Tensor":
    if (
        len(words) not in (3, 4)
        or words[1] != 1
        or words[2] not in (1, 16, 64)
        or len(words) == 4
        and words[3] > 1
    ):
        raise ValueError("invalid scalar chain revision/length")
    if (
        inputs[0].dtype != torch.float32
        or inputs[0].ndim != 1
        or inputs[0].numel() not in (16, 65536)
    ):
        raise ValueError("scalar chain requires one rank-one F32 input of length 16 or 65536")
    value = inputs[0]
    for stage in range(words[2]):
        value = torch.add(value, 1 / 64) if stage % 2 == 0 else torch.mul(value, 63 / 64)
    return value
