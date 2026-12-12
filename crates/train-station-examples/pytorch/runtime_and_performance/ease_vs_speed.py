"""Serve one step of a transformer-style block, `(x + update) * gate` after a normalization and a
feed forward, written three ways and compared on time: (a) ease, plain eager calls with the
composed normalization; (b) fast, the fused `F.layer_norm` and a `torch.compile`d tail; (c) tuned,
variant (b) with half of the default intra-op threads. Step 6 times a training step of the same
block (forward, mean squared error, backward, one AdamW update): the Rust guide runs it with and
without the pool's ready cache, and PyTorch has no CPU pool to switch off, so the twin times the
step once on the default allocator. The block is `[64, 256]` rows through a 256 -> 512 -> 256 feed
forward.

PyTorch twin of `crates/train-station-examples/src/bin/runtime_and_performance/ease_vs_speed.rs`
(guide: `docs/performance.md#ease-versus-speed`).

Run: `.venv/bin/python crates/train-station-examples/pytorch/runtime_and_performance/ease_vs_speed.py
[--output DIRECTORY]`. The default output is `<temp>/train-station-examples/ease_vs_speed/pytorch`.

What is measured: wall-clock `time.perf_counter` around one call of the step on the CPU with the
installed torch, after `WARMUP` discarded calls, over `REPETITIONS` timed calls: median, minimum
and (population) standard deviation. Unlike the Rust guide's dev-profile figures, these are real
optimized-library timings, but they depend on this machine; the program asserts nothing on them.
Time on an otherwise idle host: at a load average near 6 on 24 logical CPUs, the 24-thread default
pool measured about 12 ms per step here against about 0.1 ms for 12 threads. `torch.compile`
needs a C++ toolchain for Inductor; if compiling fails, the compiled variants print
`skipped: <reason>` and the rest still runs.
`torch.jit.script` / `torch.jit.trace` are left out: torch 2.14 warns that both are deprecated.

Train Station vs PyTorch in this example:
- Execution is deferred in Train Station (`eval()` inside the timer realizes the work); PyTorch
  eager runs each op as it is called, so the timer needs no realize step.
- `Fusion::builder` + `Runtime::compile` with `Specialization::Exact` is `torch.compile(f,
  dynamic=False)`: it compiles on the first call (here, in the warm-up), not ahead of time, and
  guards on tensor sizes and dtypes. Nothing runs at definition time.
- A guard miss is `Choice::Fallback` with the plain calls in Train Station; `torch.compile`
  normally recompiles instead. `torch.compiler.set_stance("eager_on_recompile")` gives the
  Fallback behavior and is what step 2 uses for the 5-row batch.
- Counters (kernel dispatches, plan-cache hits, pool misses and size) and the runtime builder
  (`with_max_workers`, `MemoryPolicy`) have no PyTorch equivalent. Closest: `torch.set_num_threads`
  for the worker ceiling; the CPU allocator has no ready cache to size or, in step 6, to disable.
"""

import argparse
import re
import statistics
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch._dynamo.utils import counters
from torch._inductor.utils import run_and_get_code
from torch.utils._python_dispatch import TorchDispatchMode

ROWS = 64
FEATURES = 256
HIDDEN = 512
# Calls discarded before timing, and timed calls.
WARMUP = 10
REPETITIONS = 50
# The fused and the composed normalization round in two different orders.
TOLERANCE = 1e-4
EPSILON = 1e-5
# AdamW settings of the training step, as in the Rust guide.
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01

HEADER = "name     median      min      std"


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


class DispatchCounter(TorchDispatchMode):
    """Counts the aten operator calls made inside the `with` block (eager code only)."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls += 1
        return func(*args, **(kwargs or {}))


def ensure(condition: bool, claim: str) -> None:
    """Raises when a stated claim does not hold, like the Rust `ensure`."""
    if not condition:
        raise SystemExit(f"check failed: {claim}")


def add_and_gate(activations: torch.Tensor, update: torch.Tensor, gate: torch.Tensor):
    """`(activations + update) * gate`: the tail that variants (b) and (c) compile."""
    return (activations + update) * gate


class Block:
    """The tensors of one serving step."""

    def __init__(self) -> None:
        generator = torch.Generator().manual_seed(7)

        def draw(shape: tuple[int, ...], std: float) -> torch.Tensor:
            return torch.randn(shape, generator=generator) * std

        self.input = draw((ROWS, FEATURES), 1.0)
        self.gate = draw((ROWS, FEATURES), 1.0)
        self.norm = (torch.ones(FEATURES), torch.zeros(FEATURES))
        self.first = (draw((HIDDEN, FEATURES), 0.1), draw((HIDDEN,), 0.1))
        self.second = (draw((FEATURES, HIDDEN), 0.1), draw((FEATURES,), 0.1))

    def update(self, normalized: torch.Tensor) -> torch.Tensor:
        """The feed-forward update of a normalized input: `relu(n w1^T + b1) w2^T + b2`."""
        hidden = F.relu(F.linear(normalized, *self.first))
        return F.linear(hidden, *self.second)

    def ease(self) -> torch.Tensor:
        """(a) Ease: the normalization composed from mean, var and rsqrt, plain calls after."""
        gain, shift = self.norm
        mean = self.input.mean(dim=-1, keepdim=True)
        variance = self.input.var(dim=-1, unbiased=False, keepdim=True)
        scale = (variance + EPSILON).rsqrt()
        normalized = (self.input - mean) * scale * gain + shift
        return (self.input + self.update(normalized)) * self.gate

    def fast(self, tail: Callable[..., torch.Tensor]) -> torch.Tensor:
        """(b) Fast: the fused normalization and the compiled tail."""
        normalized = F.layer_norm(self.input, (FEATURES,), *self.norm, EPSILON)
        return tail(self.input, self.update(normalized), self.gate)


class Training:
    """One training step of the block: the fused normalization and the same feed forward and tail,
    mean squared error against a fixed target, backward, then one AdamW update."""

    def __init__(self) -> None:
        block = Block()
        self._input = block.input
        self._gate = block.gate
        self._target = torch.randn(ROWS, FEATURES, generator=torch.Generator().manual_seed(9))
        # Normalization gain and shift, then the weight and bias of each linear layer.
        self._parameters = [
            tensor.clone().requires_grad_(True)
            for tensor in (*block.norm, *block.first, *block.second)
        ]
        self._optimizer = torch.optim.AdamW(
            self._parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )

    def step(self) -> torch.Tensor:
        """One step; returns the loss before the update."""
        gain, shift, first, first_bias, second, second_bias = self._parameters
        normalized = F.layer_norm(self._input, (FEATURES,), gain, shift, EPSILON)
        hidden = F.relu(F.linear(normalized, first, first_bias))
        update = F.linear(hidden, second, second_bias)
        output = (self._input + update) * self._gate
        loss = F.mse_loss(output, self._target)
        loss.backward()

        self._optimizer.step()
        self._optimizer.zero_grad()
        return loss.detach()


def compile_tail() -> Callable[..., torch.Tensor]:
    """Compiles the tail for the serving shape. Compilation happens on the first call."""
    return torch.compile(add_and_gate, dynamic=False)


def measure(name: str, run: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, str]:
    """Times `run`: `WARMUP` discarded calls, then `REPETITIONS` timed ones.

    Eager PyTorch has no deferred work, so the timer wraps the call itself; the result is
    checked finite after it stops.
    """
    for _ in range(WARMUP):
        run()
    output = run()

    times = []
    for _ in range(REPETITIONS):
        started = time.perf_counter()
        result = run()
        times.append((time.perf_counter() - started) * 1e3)
        ensure(bool(torch.isfinite(result.sum())), "every timed result is finite")

    row = (
        f"{name:<6} {statistics.median(times):>8.3f} {min(times):>8.3f} "
        f"{statistics.pstdev(times):>8.3f}"
    )
    return output, row


def check_the_fallback(report: Report, tail: Callable[..., torch.Tensor]) -> None:
    """Another batch size misses the compiled guard and runs the ordinary definition."""
    generator = torch.Generator().manual_seed(8)
    activations, update, gate = (torch.randn(5, FEATURES, generator=generator) for _ in range(3))

    graphs = counters["stats"]["unique_graphs"]
    with torch.compiler.set_stance("eager_on_recompile"):
        applied = tail(activations, update, gate)
    fallback = counters["stats"]["unique_graphs"] == graphs
    equal = torch.equal(applied, add_and_gate(activations, update, gate))

    report.say(
        f"another batch size (5 rows): {'Fallback' if fallback else 'Recompiled'}, "
        f"equals the plain calls: {equal}"
    )
    ensure(equal and fallback, "a guard miss falls back to the plain result")


def largest_difference(left: torch.Tensor, right: torch.Tensor) -> float:
    """Largest `|a - b| / (1 + |b|)`."""
    return ((left - right).abs() / (1.0 + right.abs())).max().item()


def main() -> None:
    default_output = (
        Path(tempfile.gettempdir()) / "train-station-examples" / "ease_vs_speed" / "pytorch"
    )
    parser = argparse.ArgumentParser(description="Ease versus speed, PyTorch twin.")
    parser.add_argument("--output", type=Path, default=default_output)
    arguments = parser.parse_args()

    report = Report()
    report.say(
        f"host: torch {torch.__version__}, device cpu, {torch.get_num_threads()} intra-op "
        "threads; timings depend on this machine"
    )

    report.say("step 1: (a) ease, the readable composition, default threads")
    block = Block()
    with DispatchCounter() as counter:
        block.ease()
    report.say(f"one run makes {counter.calls} aten calls (PyTorch: no plan or pool counters)")
    ease_output, ease_row = measure("ease", block.ease)

    report.say("step 2: (b) fast, fused normalization and a compiled tail")
    rows = [ease_row]
    outputs = {"ease": ease_output}
    skipped = None
    tail = compile_tail()
    try:
        started = time.perf_counter()
        block.fast(tail)
        report.say(f"host: first call compiled in {time.perf_counter() - started:.1f} s")
        _, source = run_and_get_code(tail, block.input, block.input, block.gate)
        kernels = {name for code in source for name in re.findall(r"cpp_fused\w+", code)}
        report.say(f"the compiled tail: {len(kernels)} generated kernel for the 2 calls add, mul")
        check_the_fallback(report, tail)
        outputs["fast"], row = measure("fast", lambda: block.fast(tail))
        rows.append(row)
    except Exception as error:  # Inductor needs a C++ toolchain; report any compile failure.
        skipped = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
        report.say(f"skipped: torch.compile failed: {skipped}")

    # Give a request thread half of the default threads. An example, not a recommendation.
    default_threads = torch.get_num_threads()
    workers = max(default_threads // 2, 1)
    report.say(f"step 3: (c) tuned, (b) with {workers} threads per call; PyTorch: no ready cache")
    if skipped is None:
        torch.set_num_threads(workers)
        tuned_block = Block()
        tuned_tail = compile_tail()
        outputs["tuned"], row = measure("tuned", lambda: tuned_block.fast(tuned_tail))
        rows.append(row)
        torch.set_num_threads(default_threads)
    else:
        report.say(f"skipped: {skipped}")

    report.say("step 4: the variants compute the same block")
    if skipped is None:
        first = largest_difference(outputs["ease"], outputs["fast"])
        second = largest_difference(outputs["fast"], outputs["tuned"])
        report.say(
            f"largest relative difference: ease against fast {first:.1e}, "
            f"fast against tuned {second:.1e} (limit {TOLERANCE:.0e})"
        )
        ensure(first <= TOLERANCE and second <= TOLERANCE, "all variants agree")
    else:
        report.say("skipped: nothing compiled to compare with")

    report.say(f"step 5: {WARMUP} warm-up runs discarded, {REPETITIONS} timed (ms)")
    report.say(f"host: {HEADER}")
    for row in rows:
        report.say(f"host: {row}")

    report.say(
        "step 6: a training step (forward, loss, backward, AdamW); PyTorch: no CPU pool to "
        "switch off, one run on the default allocator"
    )
    training = Training()
    _, row = measure("train", training.step)
    report.say(f"host: {HEADER}")
    report.say(f"host: {row}")

    report.say("artifacts: summary.txt")
    report.finish(arguments.output)


if __name__ == "__main__":
    main()
