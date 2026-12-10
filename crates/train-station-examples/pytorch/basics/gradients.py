"""PyTorch twin of `gradients`: derivatives to train, and switching them off to predict.

You need derivatives to train, and you need to switch them off to predict. This script shows both
workflows side by side. Training: leaves, `backward`, accumulation, retained history, `detach`, a
safe parameter update and higher-order gradients. Inference: `no_grad` versus `detach`, what each
records, and what recording costs. Steps and prints mirror the Rust program.

Rust program: crates/train-station-examples/src/bin/basics/gradients.rs
Guide:        docs/tutorials/basics/gradients.md
Run:          .venv/bin/python crates/train-station-examples/pytorch/basics/gradients.py [--output DIR]

Train Station vs PyTorch, as this example shows it:
  * `x.requires_grad(true)` returns a new leaf; PyTorch marks in place (`requires_grad=True` at
    creation, or `x.requires_grad_()`), and `detach().requires_grad_()` makes a new leaf.
  * `x.zero_grad()` is `x.grad = None` here (what `optimizer.zero_grad()` does by default).
  * `backward_with(retain)` is `backward(retain_graph=True)`; `Tensor::gradients(.., create_graph)`
    is `torch.autograd.grad(.., create_graph=True)`. Neither publishes to `.grad`.
  * Guards: Rust `no_grad()` is a scope guard dropped at the block end; PyTorch uses `with`.
  * Step 6 measures live pool bytes in Train Station. PyTorch's CPU allocator exposes no live-byte
    counter, so this twin counts the bytes autograd saves for backward (unique storages seen by
    `torch.autograd.graph.saved_tensors_hooks`): the same cause, a different observable.
  * Errors are exceptions (`RuntimeError`), not `Result` kinds.
All values are deterministic, so every printed number matches the Rust program except step 6's
byte counts.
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


def gradient(leaf: torch.Tensor) -> list[float] | None:
    """Observation boundary: the published gradient of a leaf, if any, as host values."""
    return None if leaf.grad is None else leaf.grad.tolist()


def refusal(action) -> str:
    """Runs `action`, which must raise a RuntimeError, and returns the exception's class name."""
    try:
        action()
    except RuntimeError as error:
        return type(error).__name__
    raise SystemExit("check failed: the call must be refused")


def step_1_backward(report: Report) -> torch.Tensor:
    report.say("step 1: leaf, backward, accumulate, clear")

    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    x.square().sum().backward()
    report.say(f"x.grad() = 2x -> {gradient(x)}")

    x.square().sum().backward()
    report.say(f"a second backward accumulates -> {gradient(x)}")

    x.grad = None
    report.say(f"after zero_grad -> {gradient(x)}")
    return x


def step_2_history(report: Report, x: torch.Tensor) -> None:
    report.say("step 2: history is consumed unless retained")

    loss = x.square().sum()
    loss.backward()
    report.say(f"second backward on one loss -> {refusal(loss.backward)} error")
    x.grad = None

    retained = x.square().sum()
    for _ in range(2):
        retained.backward(retain_graph=True)
    report.say(f"retain(true) twice -> {gradient(x)}")
    x.grad = None

    # Intermediate values keep no gradient unless asked.
    middle = x * 2.0
    middle.retain_grad()
    middle.square().sum().backward()
    report.say(f"retain_grad: middle.grad() = {middle.grad.tolist()}")
    x.grad = None


def step_3_clone_and_detach(report: Report, x: torch.Tensor) -> None:
    report.say("step 3: a clone is the same leaf, detach is a constant")

    x.clone().square().sum().backward()
    report.say(f"gradient through a clone lands on x -> {gradient(x)}")
    x.grad = None

    (x * x.detach()).sum().backward()
    report.say(f"d/dx sum(x * detach(x)) = x -> {gradient(x)}")
    x.grad = None

    copy = x.detach().requires_grad_(True)
    copy.square().sum().backward()
    report.say(f"detach().requires_grad(true) is a new leaf -> {gradient(copy)}")
    ensure(gradient(x) is None, "the original leaf received nothing")


def step_4_update(report: Report) -> None:
    report.say("step 4: update a parameter under no_grad")

    weight = torch.tensor([1.0, -2.0], requires_grad=True)
    weight.square().sum().backward()
    step = weight.grad * 0.1

    report.say(f"sub_ on a recording leaf -> {refusal(lambda: weight.sub_(step))} error")

    with torch.no_grad():
        weight.sub_(step)
    updated = ", ".join(f"{value:.6f}" for value in weight.tolist())
    report.say(f"weight after the update -> [{updated}]")


def step_5_higher_order(report: Report) -> None:
    report.say("step 5: functional higher-order gradients")

    point = torch.tensor(2.0, requires_grad=True)
    cubic = point * point * point

    (first,) = torch.autograd.grad(cubic, point, create_graph=True)
    (second,) = torch.autograd.grad(first, point, create_graph=True)

    report.say(f"y = x^3 at 2: dy/dx = {first.item():g}, d2y/dx2 = {second.item():g}")
    ensure(point.grad is None, "autograd.grad publishes no slot")


def network(weight: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Six `tanh(x W)` layers on `[128, 128]` values; each layer a recorded graph would keep."""
    hidden = inputs
    for _ in range(6):
        hidden = torch.tanh(hidden @ weight)
    return hidden


def saved_bytes(weight: torch.Tensor, inputs: torch.Tensor) -> tuple[int, bool]:
    """Runs `network` and returns the unique storage bytes autograd saved, and `requires_grad`."""
    storages: dict[int, int] = {}

    def pack(saved: torch.Tensor) -> torch.Tensor:
        storage = saved.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
        return saved

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda saved: saved):
        result = network(weight, inputs)
    return sum(storages.values()), result.requires_grad


def step_6_inference(report: Report) -> None:
    report.say("step 6: inference records nothing")

    weight = torch.full((128, 128), 0.01, requires_grad=True)
    inputs = torch.full((128, 128), 1.0)

    recorded_bytes, recorded_tracked = saved_bytes(weight, inputs)
    with torch.no_grad():
        guarded_bytes, _ = saved_bytes(weight, inputs)
    detached_bytes, detached_tracked = saved_bytes(weight.detach(), inputs)

    report.say(f"recording: {recorded_bytes} saved bytes, tracked: {recorded_tracked}")
    report.say(f"no_grad: {guarded_bytes} saved bytes")
    report.say(f"detached weight: {detached_bytes} saved bytes, tracked: {detached_tracked}")
    ensure(recorded_bytes > guarded_bytes, "recording keeps intermediate values alive")
    ensure(guarded_bytes == detached_bytes, "no recording, no saves")


def step_7_nesting(report: Report) -> None:
    report.say("step 7: no_grad and enable_grad nest")

    x = torch.tensor([1.0, 2.0], requires_grad=True)
    outer = torch.is_grad_enabled()
    with torch.no_grad():
        inside = (x * x).requires_grad
        with torch.enable_grad():
            restored = (x * x).requires_grad

    report.say(
        f"grad enabled {outer}; inside no_grad tracked {inside}; inside enable_grad {restored}"
    )
    ensure(torch.is_grad_enabled() and not inside and restored, "guards restore the mode on exit")


def main() -> None:
    default_output = (
        Path(tempfile.gettempdir()) / "train-station-examples" / "gradients" / "pytorch"
    )
    parser = argparse.ArgumentParser(description="PyTorch twin of the `gradients` example")
    parser.add_argument("--output", type=Path, default=default_output)
    arguments = parser.parse_args()
    report = Report()

    x = step_1_backward(report)
    step_2_history(report, x)
    step_3_clone_and_detach(report, x)
    step_4_update(report)
    step_5_higher_order(report)
    step_6_inference(report)
    step_7_nesting(report)

    report.say("artifacts: summary.txt")
    report.finish(arguments.output)


if __name__ == "__main__":
    main()
