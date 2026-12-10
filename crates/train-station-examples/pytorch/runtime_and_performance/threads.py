"""Use Tensors from several CPU threads: a loader feeding a trainer, data-parallel gradients on
shards of a batch, and inference without gradients. No timing is measured.

PyTorch twin of `crates/train-station-examples/src/bin/runtime_and_performance/threads.rs`
(guide: `docs/tutorials/runtime_and_performance/threads.md`).

Run: `.venv/bin/python crates/train-station-examples/pytorch/runtime_and_performance/threads.py
[--output DIRECTORY]`. The default output is `<temp>/train-station-examples/threads/pytorch`.

Train Station vs PyTorch in this example:
- Train Station's `Tensor` is `!Send`; work crosses threads as `Transfer` packets. A PyTorch
  tensor is an ordinary Python object: a `queue.Queue` carries it and the payload is shared (same
  `data_ptr()`), with nothing to detach. `torch.multiprocessing` moves tensors across processes
  through shared memory; this twin stays with threads, like the Rust program.
- `GradientWork` / `GradientBatch` / `GradientMerge::backward_all` become
  `torch.autograd.grad(shard_loss, parameters)` on each worker, summed on the trainer in shard
  order and published into `.grad`. The autograd engine is thread-safe, and `autograd.grad`
  mutates no shared `.grad`; concurrent `.backward()` on shared leaves also reached the same
  result when tried, but its accumulation order is not specified, so it is avoided here.
- Grad mode is thread-local in PyTorch: `no_grad()` / `inference_mode()` entered on one thread
  does not reach a worker, and a new thread starts with gradients enabled (verified). The worker
  enters the mode itself, as the Rust worker holds its own `no_grad()` guard.
- There is no per-thread runtime: threads share one intra-op pool (`torch.get_num_threads()`),
  so four workers over small ops oversubscribe it rather than get a runtime each.
- Random streams differ (a seeded `torch.Generator` here, a counter-based stream there), so the
  values and the printed differences differ; counts, shapes and the checks are the same.
"""

import argparse
import queue
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

WORKERS = 4
ROWS = 64
FEATURES = 16
HIDDEN = 32
OUTPUTS = 4
# A split computation adds its sums in another order, so F32 results may differ in the last bits.
TOLERANCE = 1e-5


class Report:
    """Prints each line once and keeps it for `summary.txt`."""

    def __init__(self) -> None:
        self._lines: list[str] = []

    def say(self, text: str) -> None:
        print(text, flush=True)
        self._lines.append(text)

    def finish(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "summary.txt").write_text("\n".join(self._lines) + "\n")


def ensure(condition: bool, claim: str) -> None:
    """Raises when a stated claim does not hold, like the Rust `ensure`."""
    if not condition:
        raise SystemExit(f"check failed: {claim}")


def normal(generator: torch.Generator, shape: tuple[int, ...], std: float) -> torch.Tensor:
    return torch.randn(shape, generator=generator) * std


def parameter(generator: torch.Generator, shape: tuple[int, ...]) -> torch.Tensor:
    """A tracked parameter the trainer owns."""
    return normal(generator, shape, 0.3).requires_grad_()


def hand_over_batches(report: Report) -> None:
    """Case 1: the loader draws batches on its own thread and sends them; the trainer receives."""
    report.say("step 1: a loader thread prepares batches and hands them to the trainer")

    # A bounded queue keeps the loader at most one batch ahead of the trainer.
    channel: queue.Queue[tuple[torch.Tensor, int]] = queue.Queue(maxsize=1)

    def load() -> None:
        generator = torch.Generator().manual_seed(1)
        for _ in range(4):
            batch = normal(generator, (ROWS, FEATURES), 1.0)
            channel.put((batch, batch.data_ptr()))

    loader = threading.Thread(target=load)
    loader.start()

    generator = torch.Generator().manual_seed(1)
    same_address = intact = 0
    for _ in range(4):
        batch, address = channel.get()
        same_address += batch.data_ptr() == address
        intact += torch.equal(batch, normal(generator, (ROWS, FEATURES), 1.0))
    loader.join()

    report.say(
        f"4 batches: {same_address} read at the loader's address, {intact} equal to a local redraw"
    )
    ensure(
        same_address == 4 and intact == 4,
        "the handoff shares the payload and keeps its values",
    )


def data_parallel_training(report: Report) -> None:
    """Case 2: each worker takes the gradient of its shard; the trainer sums and publishes it."""
    report.say(f"step 2: data-parallel training: {WORKERS} workers, one merged gradient")

    generator = torch.Generator().manual_seed(2)
    weight = parameter(generator, (OUTPUTS, FEATURES))
    bias = parameter(generator, (OUTPUTS,))
    inputs = normal(generator, (ROWS, FEATURES), 1.0)
    targets = normal(generator, (ROWS, OUTPUTS), 1.0)

    # Each shard loss is divided by the whole batch, so the shard gradients sum to the mean.
    scale = 1.0 / (ROWS * OUTPUTS)
    rows = ROWS // WORKERS

    def shard_gradient(worker: int) -> tuple[torch.Tensor, ...]:
        shard = slice(worker * rows, (worker + 1) * rows)
        prediction = F.linear(inputs[shard], weight, bias)
        loss = (prediction - targets[shard]).square().sum() * scale
        return torch.autograd.grad(loss, (weight, bias))

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        batches = list(pool.map(shard_gradient, range(WORKERS)))
    ensure(weight.grad is None, "no gradient is published before the merge")

    # The merge: sum in shard order on the trainer and publish once.
    weight.grad, bias.grad = (sum(parts) for parts in zip(*batches, strict=True))

    # The single-thread reference: the same loss over the whole batch, on fresh leaves.
    reference_weight = weight.detach().requires_grad_()
    reference_bias = bias.detach().requires_grad_()
    prediction = F.linear(inputs, reference_weight, reference_bias)
    ((prediction - targets).square().sum() * scale).backward()

    worst = max(
        (merged.grad - single.grad).abs().max().item()
        for merged, single in ((weight, reference_weight), (bias, reference_bias))
    )
    report.say(
        f"merged against single-thread gradient: largest difference {worst:.1e} "
        f"(limit {TOLERANCE:.0e})"
    )
    ensure(worst <= TOLERANCE, "the merged gradient equals the single-thread gradient")


def forward(inputs: torch.Tensor, weights: list[torch.Tensor]) -> torch.Tensor:
    """`relu(x w1^T + b1) w2^T + b2` over parameters `[w1, b1, w2, b2]`."""
    return F.linear(F.relu(F.linear(inputs, weights[0], weights[1])), weights[2], weights[3])


def parallel_inference(report: Report) -> None:
    """Case 3: each worker answers its slice of the request without recording a graph."""
    report.say(f"step 3: inference on {WORKERS} workers, each holding the parameters once")

    generator = torch.Generator().manual_seed(3)
    parameters = [
        parameter(generator, (HIDDEN, FEATURES)),
        parameter(generator, (HIDDEN,)),
        parameter(generator, (OUTPUTS, HIDDEN)),
        parameter(generator, (OUTPUTS,)),
    ]
    request = normal(generator, (ROWS, FEATURES), 1.0)
    rows = ROWS // WORKERS

    # One read-only snapshot shared by every worker: `detach()` shares the storage, copies nothing.
    held = [tensor.detach() for tensor in parameters]

    def answer(index: int) -> tuple[torch.Tensor, bool]:
        # Grad mode is thread-local: the worker enters the mode itself.
        with torch.inference_mode():
            output = forward(request[index * rows : (index + 1) * rows], held)
        return output, output.requires_grad

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        answers = list(pool.map(answer, range(WORKERS)))  # `map` yields in request order.
    combined = torch.cat([part for part, _ in answers], dim=0)
    recorded = sum(tracked for _, tracked in answers)

    # The same forward on one thread with the tracked parameters: it does record a graph.
    single_thread = forward(request, parameters)
    difference = (combined - single_thread).abs().max().item()
    report.say(
        f"equal to the single-thread output: largest difference {difference:.1e}, "
        f"bit-identical {torch.equal(combined, single_thread)}"
    )
    report.say(
        f"outputs that recorded a graph: {recorded} of {WORKERS} on the workers; "
        f"the single-thread tracked forward: {single_thread.requires_grad}"
    )
    ensure(
        difference <= TOLERANCE and recorded == 0 and single_thread.requires_grad,
        "inference matches and records nothing",
    )


def main() -> None:
    default_output = Path(tempfile.gettempdir()) / "train-station-examples" / "threads" / "pytorch"
    parser = argparse.ArgumentParser(description="Tensors across threads, PyTorch twin.")
    parser.add_argument("--output", type=Path, default=default_output)
    arguments = parser.parse_args()

    report = Report()
    report.say("figures are addresses, counts and gradient differences; no timing is measured")

    steps: list[Callable[[Report], None]] = [
        hand_over_batches,
        data_parallel_training,
        parallel_inference,
    ]
    for step in steps:
        step(report)

    report.say("artifacts: summary.txt")
    report.finish(arguments.output)


if __name__ == "__main__":
    main()
