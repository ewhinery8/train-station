"""PyTorch twin of `iteration`: loop over a batch of samples or a sequence of time steps.

You have a batch of samples or a sequence of time steps and want to loop over it in plain
Python. Iterating a Tensor yields views that copy no data and differentiate when the source is
tracked; `torch.stack` collects the results back into one Tensor. The steps and prints mirror the
Rust program.

Rust program: crates/train-station-examples/src/bin/basics/iteration.rs
Guide:        docs/tutorials/basics/iteration.md
Run:          .venv/bin/python crates/train-station-examples/pytorch/basics/iteration.py [--output DIR]

Train Station vs PyTorch, as this example shows it:
  * `Tensor::iter()` (elements) and `iter_axis(axis)` (slices along an axis) are two methods; in
    PyTorch `for x in tensor` walks axis 0, `tensor.unbind(axis)` walks any axis, and
    `tensor.flatten()` walks elements. All return views of the same storage.
  * `collect_tensor(axis)` is `torch.stack(items, dim=axis)`; PyTorch has no iterator adapter, you
    stack a list, and `rev()`/`map()` are plain Python `reversed()` and comprehensions.
  * A rank-0 Tensor: Train Station `iter()` yields itself once; PyTorch refuses `for x in scalar`
    with a TypeError (flatten it first). Errors are exceptions, not `Result` kinds.
  * Gradients behave the same: each item's gradient lands at its own position.
Values here are deterministic, so every printed number matches the Rust program.
"""

import argparse
import tempfile
from pathlib import Path

import torch


class Report:
    """Prints each line once and keeps it for `summary.txt`."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def say(self, text: str) -> None:
        print(text)
        self.lines.append(text)

    def finish(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "summary.txt").write_text("\n".join(self.lines) + "\n")


def ensure(condition: bool, message: str) -> None:
    """Raises SystemExit with `message` when a stated property does not hold."""
    if not condition:
        raise SystemExit(f"check failed: {message}")


def fixed(tensor: torch.Tensor) -> str:
    """Observation boundary: a float Tensor as six-decimal host text."""
    return "[" + ", ".join(f"{value:.6f}" for value in tensor.flatten().tolist()) + "]"


def step_1_elements(report: Report) -> None:
    report.say("step 1: iter() yields rank-0 elements")

    values = torch.tensor([3.0, 1.0, 2.0])
    total = 0.0
    for element in values.flatten():
        total += element.item()

    report.say(f"{len(list(values.flatten()))} elements, sum {total:g}")
    ensure(total == 6.0, "iteration visits every element once")


def step_2_samples(report: Report) -> torch.Tensor:
    report.say("step 2: iter_axis(0) yields one sample at a time")

    batch = torch.arange(1, 7, dtype=torch.float32).reshape(3, 2)
    for index, sample in enumerate(batch.unbind(0)):
        norm = sample.square().sum().sqrt().item()
        report.say(f"sample {index}: shape {list(sample.shape)} norm {norm:.3f}")

    return batch


def step_3_timesteps(report: Report) -> None:
    report.say("step 3: iter_axis(1) walks a sequence step by step")

    # [batch 2, time 4, features 1]: a running average per sequence.
    sequence = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4, 1)
    state = torch.zeros(2, 1)
    states = []

    for step_input in sequence.unbind(1):
        state = state * 0.5 + step_input * 0.5
        states.append(state)

    trace = torch.stack(states, dim=1)
    report.say(f"inputs {list(sequence.shape)} -> states {list(trace.shape)}")
    report.say(f"last state {fixed(state)}")


def step_4_collect(report: Report, batch: torch.Tensor) -> None:
    report.say("step 4: collect_tensor stacks items on a new axis")

    # Items may be transformed, filtered or reordered before they are stacked.
    reversed_rows = torch.stack(list(reversed(batch.unbind(0))), dim=0)
    report.say(f"reversed rows {fixed(reversed_rows)}")

    doubled = torch.stack([row * 2.0 for row in batch.unbind(0)], dim=0)
    report.say(f"doubled rows {fixed(doubled)}")


def step_5_zero_copy(report: Report, batch: torch.Tensor) -> None:
    report.say("step 5: items copy no storage")

    base = batch.data_ptr()
    for index, row in enumerate(batch.unbind(0)):
        address = row.data_ptr()
        expected = base + index * 2 * batch.element_size()
        report.say(f"row {index} starts {address - base} bytes into the batch")
        ensure(address == expected, "a row is a view into the batch storage")


def step_6_gradients(report: Report) -> None:
    report.say("step 6: tracked iteration still differentiates")

    weights = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)

    # loss = sum(index * weight^2): each item's gradient lands at its own position.
    loss = torch.tensor(0.0)
    for index, weight in enumerate(weights):
        loss = loss + weight.square() * index
    loss.backward()

    gradient = weights.grad
    ensure(gradient is not None, "gradient")
    report.say(f"d loss / d weights = 2 * index * weight -> {fixed(gradient)}")
    ensure(gradient.tolist() == [0.0, 4.0, 12.0], "the gradient of each item")


def step_7_edges(report: Report) -> None:
    report.say("step 7: empty and rank-0 Tensors")

    empty = torch.zeros(0, 3)
    scalar = torch.tensor(5.0)
    no_rows = len(empty.unbind(0))

    try:
        torch.stack([])
    except RuntimeError as error:
        no_stack = type(error).__name__
    try:
        scalar.unbind(0)
    except IndexError as error:
        no_axis = type(error).__name__
    try:
        iter(scalar)
    except TypeError as error:
        no_iter = type(error).__name__

    report.say(f"empty [0, 3]: {len(empty.flatten())} elements, {no_rows} rows")
    report.say(f"a rank-0 Tensor yields itself once: {len(scalar.flatten())}")
    report.say(f"PyTorch: iter(rank-0) -> {no_iter}; flatten() first, as above")
    report.say(f"iter_axis of a rank-0 Tensor -> {no_axis}")
    report.say(f"collect_tensor of no items -> {no_stack}")


def main() -> None:
    default_output = (
        Path(tempfile.gettempdir()) / "train-station-examples" / "iteration" / "pytorch"
    )
    parser = argparse.ArgumentParser(description="PyTorch twin of the `iteration` example")
    parser.add_argument("--output", type=Path, default=default_output)
    arguments = parser.parse_args()
    report = Report()

    step_1_elements(report)
    batch = step_2_samples(report)
    step_3_timesteps(report)
    step_4_collect(report, batch)
    step_5_zero_copy(report, batch)
    step_6_gradients(report)
    step_7_edges(report)

    report.say("artifacts: summary.txt")
    report.finish(arguments.output)


if __name__ == "__main__":
    main()
