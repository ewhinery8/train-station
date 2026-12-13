"""PyTorch twin of `from_pytorch`: the PyTorch side of the migration tour, step by step.

The Rust program is a tour for a PyTorch user: each step prints a PyTorch idiom, then the working
Train Station code and its result. This twin walks the same nine steps with the same prints, so the
two outputs can be read side by side. For each step it prints the PyTorch idiom (`torch:`), runs it
and prints the real PyTorch result (`ran:`), then prints the Train Station statement that replaces
it (`ours:`, text only: it is not executed here). Where PyTorch behaves differently, the `ran:`
line shows the difference and the step's `ensure` checks the PyTorch behaviour.

Rust program: crates/train-station-examples/src/bin/basics/from_pytorch.rs
Guide:        docs/getting-started.md#coming-from-pytorch
Run:          .venv/bin/python crates/train-station-examples/pytorch/basics/from_pytorch.py [--output DIR]

Train Station vs PyTorch, as this example shows it:
  * Views: `y.add_(100)` on a view changes the base in PyTorch; in Train Station it does not.
  * Random: PyTorch has a global seed (`manual_seed`); Train Station takes an explicit key.
  * Errors: PyTorch raises `RuntimeError`; Train Station methods return `Result` (operators panic).
  * Models: `nn.Module` owns its parameters; Train Station keeps them in an explicit `Parameters`.
  * Execution: PyTorch is eager (`torch.compile` fuses a chosen function); Train Station defers
    work until observed and compiles fusions explicitly.
  * Threads and files: Tensors cross Python threads freely; `torch.save` pickles, so
    `weights_only=True` is the safe load, while Train Station files hold values only.
The model in step 6 uses `torch.manual_seed(1)`; its random initial values differ from Train
Station's generator, so only the structure and the "the loss decreases" check match.
"""

import argparse
import tempfile
import threading
from pathlib import Path

import torch
import torch.nn.functional as functional
from torch import nn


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


def step_1_creation(report: Report) -> None:
    report.say("step 1: creation and dtypes")

    report.say("torch: torch.tensor([1., 2., 3.]).double()")
    x = torch.tensor([1.0, 2.0, 3.0]).double()
    report.say(f"ran:   {list(x.shape)} {str(x.dtype).removeprefix('torch.')}")
    report.say("ours:  from_slice(&[..]).cast(&F64_DTYPE)")


def step_2_views(report: Report) -> None:
    report.say("step 2: views and copy-on-write")

    report.say("torch: y = x.view(3, 2); y.add_(100)   # x changes too")
    x = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3)
    y = x.view(3, 2)
    y.add_(100)
    report.say(f"ran:   y[0] {y.flatten()[0].item():g}, x[0] {x.flatten()[0].item():g}")
    report.say("ours:  y.add_scalar_(100.0) -> y[0] 101, x[0] 1")
    ensure(x.flatten()[0].item() == 101.0, "PyTorch: a view mutation changes its base")


def step_3_random(report: Report) -> None:
    report.say("step 3: explicit random keys instead of a global seed")

    report.say("torch: torch.manual_seed(0); torch.randn(2, 3)")
    torch.manual_seed(0)
    first = torch.randn(2, 3)
    torch.manual_seed(0)
    again = torch.randn(2, 3)
    report.say(f"ran:   same seed -> same values: {torch.equal(first, again)}")
    report.say("ours:  Tensor::normal(shape, key, distribution), same key -> same values: true")
    ensure(torch.equal(first, again), "the same seed replays the same values")


def step_4_in_place(report: Report) -> None:
    report.say("step 4: foo versus foo_, and Result versus panic")

    left, right = torch.tensor([1.0, 2.0]), torch.tensor([10.0, 20.0])
    report.say("torch: c = a + b;  b.add_(a)")
    total = left + right
    right.add_(left)
    report.say(f"ran:   a + b -> {total.tolist()}; b.add_(a) -> {right.tolist()}")
    report.say("ours:  &a + &b; b.add_(&a)?")

    report.say("torch: a + torch.ones(3)  # raises RuntimeError")
    try:
        left + torch.ones(3)
    except RuntimeError as error:
        report.say(f"ran:   RuntimeError: {error}")
    else:
        raise SystemExit("check failed: shapes differ")
    report.say("ours:  a.add(&ones)? -> Err(Shape); the `+` operator panics with the same message")


def step_5_gradients(report: Report) -> None:
    report.say("step 5: GradTrack")

    report.say(
        "torch: w = torch.tensor([1., 2.], requires_grad=True); (w * w).sum().backward(); w.grad"
    )
    w = torch.tensor([1.0, 2.0], requires_grad=True)
    (w * w).sum().backward()
    report.say(f"ran:   w.grad -> {w.grad.tolist()}")
    report.say("ours:  requires_grad(true) ... backward(); w.grad() -> Some([2.0, 4.0])")

    report.say("torch: with torch.no_grad(): y = w * 2;  z = w.detach()")
    with torch.no_grad():
        inside = (w * 2).requires_grad
        detached = w.detach().requires_grad
    report.say(f"ran:   tracked {inside}; detach() tracked {detached}")
    report.say("ours:  let _guard = no_grad(); tracked false; detach() tracked false")


def step_6_models(report: Report) -> None:
    report.say("step 6: layers, losses and optimizers are application code")

    report.say(
        "torch: model = nn.Linear(2, 1); opt = torch.optim.SGD(model.parameters(), lr=0.1); "
        "F.mse_loss(model(x), y).backward(); opt.step()"
    )
    torch.manual_seed(1)
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.0, nesterov=False)

    inputs = torch.tensor([1.0, 2.0, 3.0, 1.0]).reshape(2, 2)
    targets = torch.tensor([1.0, 2.0]).reshape(2, 1)
    losses = []
    for _ in range(3):
        loss = functional.mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(round(loss.item(), 4))

    report.say(f"ran:   nn.Linear + F.mse_loss + SGD.step -> losses {losses}")
    report.say("ours:  Linear + mse_loss + Sgd::step; parameters live in an explicit Parameters")
    ensure(losses[2] < losses[0], "the loss decreases")


def step_7_deferred(report: Report) -> None:
    report.say("step 7: deferred execution and fusion")

    report.say("torch: y = (x.exp() + 1).sum()   # runs op by op, eagerly")
    x = torch.tensor([0.0, 1.0])
    y = x.exp() + 1.0
    report.say(f"ran:   eager, the values exist already -> {[round(v, 6) for v in y.tolist()]}")
    report.say(
        "ours:  x.exp()?.add_scalar(1.0)? builds a graph; eval() or item()/to_vec() realizes it"
    )

    report.say("torch: torch.compile(f)")
    try:
        fused = torch.compile(lambda a, b: a + b)
        output = fused(torch.ones(3, 2), torch.ones(3, 2))
        report.say(f"ran:   torch.compile(lambda a, b: a + b) -> {list(output.shape)}")
    except Exception as error:  # a missing C++ toolchain surfaces as many exception types
        report.say(f"skipped: torch.compile unavailable here ({type(error).__name__})")
    report.say("ours:  Fusion::builder + runtime.compile + executable.apply")


def step_8_threads_and_devices(report: Report) -> None:
    report.say("step 8: threads and devices")

    report.say("torch: tensor.share_memory_()  # tensors cross threads freely")
    received: list[torch.Tensor] = []
    worker = threading.Thread(target=lambda: received.append(torch.tensor([7.0, 8.0])))
    worker.start()
    worker.join()
    report.say(
        f"ran:   a Tensor built on a worker thread is used directly -> {received[0].tolist()}"
    )
    report.say("ours:  Tensor is !Send; tensor.transfer() -> Transfer -> receive()")

    report.say("torch: x.to('cuda')")
    if torch.cuda.is_available():
        report.say(f"ran:   x.to('cuda') -> {received[0].to('cuda').device}")
    else:
        report.say("skipped: x.to('cuda') needs a CUDA device and none is available")
    report.say(
        "ours:  x.to_device(&device); registered devices: 1 on a CPU-only build "
        f"(PyTorch here: cpu plus {torch.cuda.device_count()} cuda)"
    )
    ensure(received[0].to("cpu").device == received[0].device, "the CPU stays the CPU")


def step_9_saving(report: Report, directory: Path) -> None:
    report.say("step 9: saving and loading")
    directory.mkdir(parents=True, exist_ok=True)

    report.say("torch: torch.save(x, path); torch.load(path)")
    x = torch.tensor([7.0, 8.0])
    torch.save(x, directory / "tensor.pt")
    reloaded = torch.load(directory / "tensor.pt", weights_only=True)
    report.say(f"ran:   torch.load(path, weights_only=True) -> {reloaded.tolist()}")
    report.say("ours:  x.to_json() / Tensor::from_json(&text, &context)")
    ensure(reloaded.tolist() == [7.0, 8.0], "the reload is exact")

    report.say(
        "torch: torch.save(model.state_dict(), path); model.load_state_dict(torch.load(path))"
    )
    torch.manual_seed(1)
    trained = nn.Linear(2, 1)
    torch.manual_seed(2)
    fresh = nn.Linear(2, 1)
    path = directory / "state.pt"
    torch.save(trained.state_dict(), path)
    fresh.load_state_dict(torch.load(path, weights_only=True))
    report.say(f"ran:   save state_dict / load_state_dict -> {list(fresh.state_dict())}")
    report.say(
        "ours:  save_model(&path, &manifest, (&parameters, &[])) / load_model(..., (&mut parameters, &[]))"
    )
    ensure(torch.equal(fresh.weight, trained.weight), "the reloaded parameters are exact")


def main() -> None:
    default_output = (
        Path(tempfile.gettempdir()) / "train-station-examples" / "from_pytorch" / "pytorch"
    )
    parser = argparse.ArgumentParser(description="PyTorch twin of the `from_pytorch` example")
    parser.add_argument("--output", type=Path, default=default_output)
    arguments = parser.parse_args()
    report = Report()

    step_1_creation(report)
    step_2_views(report)
    step_3_random(report)
    step_4_in_place(report)
    step_5_gradients(report)
    step_6_models(report)
    step_7_deferred(report)
    step_8_threads_and_devices(report)
    step_9_saving(report, arguments.output)

    report.say("artifacts: summary.txt tensor.pt state.pt")
    report.finish(arguments.output)


if __name__ == "__main__":
    main()
