"""PyTorch twin of `runtime_configuration`: the closest honest PyTorch equivalents.

You train and serve with the library and want to know what, if anything, you must configure. The
answer is nothing: the defaults work. The Rust program starts there, then shows THREADING and
MEMORY POOLING and a short look at forward deferral. PyTorch has only partial counterparts, so each
step runs the closest equivalent and marks what has none ("PyTorch: no equivalent, closest is X").
Every figure printed is a limit, a count or an allocator figure; none is a time and none is RSS.

Rust program: crates/train-station-examples/src/bin/basics/runtime_configuration.rs
Guide:        docs/tutorials/basics/runtime_configuration.md
Run:          .venv/bin/python crates/train-station-examples/pytorch/basics/runtime_configuration.py [--output DIR]

Train Station vs PyTorch, as this example shows it:
  * Threading: Train Station has an explicit `CpuExecutor` shared by `Runtime` clients, each
    narrowing a budget (`CallerOnly`, `max_workers`, live `reconfigure_cpu_execution`). PyTorch has
    one process-wide pool: `torch.set_num_threads(n)` (1 means the caller alone) and
    `torch.get_num_threads()`. There are no per-client budgets and no started-worker counter.
  * Memory: the CPU allocator is the system allocator, with no pool, cap or trim to configure. The
    CUDA caching allocator is the real counterpart: `memory_allocated` / `memory_reserved`,
    `empty_cache()` (trim), `set_per_process_memory_fraction` (hard cap) and the
    `PYTORCH_CUDA_ALLOC_CONF` environment variable (read once, before the first CUDA call). Steps
    3 and 4 run on CUDA when it is available and print "skipped" otherwise.
  * Deferral: PyTorch executes eagerly, so there is no `DeferralPolicy`; the CUDA launch queue is
    asynchronous and `torch.cuda.synchronize()` is its observation boundary. `torch.compile` is
    the explicit graph-capture path.
  * Build-time choices (Cargo features) have no Python counterpart: see `cargo_features.py`.
Pool figures differ from Train Station's pool charges (the CUDA allocator rounds blocks into
2 MiB segments), so the checks assert relationships, not the Rust numbers.
"""

import argparse
import os
import tempfile
from pathlib import Path

import torch

MIB = 1 << 20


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


def product_is_exact(edge: int) -> bool:
    """`ones[n, n] @ twos[n, n]`: every element is exactly `2n`."""
    ones, twos = torch.full((edge, edge), 1.0), torch.full((edge, edge), 2.0)
    return bool((ones @ twos == 2 * edge).all().item())


def burst(count: int) -> list[torch.Tensor]:
    """`count` one-mebibyte CUDA tensors, all live until the list drops."""
    return [torch.ones(MIB // 4, device="cuda") for _ in range(count)]


def add_chain(steps: int, device: str) -> list[float]:
    """Adds one to a vector of ones `steps` times and observes the result once."""
    value = torch.full((1024,), 1.0, device=device)
    for _ in range(steps):
        value = value + 1.0
    return value.cpu().tolist()


def no_configuration(report: Report) -> None:
    report.say("step 1: no configuration, training and inference")

    inputs = torch.tensor([1.0, 2.0, 3.0])
    weights = torch.tensor([0.5, -1.0, 2.0], requires_grad=True)

    loss = (weights * inputs).sum()
    loss.backward()
    report.say(
        f"training: loss {[loss.item()]}, gradient {weights.grad.tolist()} (equals the inputs)"
    )

    inference = (weights.detach() * inputs).sum().item()
    report.say(f"inference on the same weights: {[inference]}")

    # PyTorch: no memory policy or deferral policy object; these are the readable defaults.
    report.say(
        f"defaults: dtype {torch.get_default_dtype()}, intra-op threads {torch.get_num_threads()}, "
        f"inter-op threads {torch.get_num_interop_threads()}, grad enabled {torch.is_grad_enabled()}"
    )
    ensure(
        loss.item() == 4.5 and inference == 4.5 and weights.grad.tolist() == [1.0, 2.0, 3.0],
        "default training and inference agree with the closed form",
    )


def cpu_budget(report: Report) -> None:
    report.say("step 2: threading, one bounded CPU budget and two clients")

    # PyTorch: no equivalent of clients narrowing a shared executor; closest is the one
    # process-wide pool size. `set_num_threads(1)` is the caller alone ("caller-only").
    original = torch.get_num_threads()
    torch.set_num_threads(2)
    training = torch.get_num_threads()
    torch.set_num_threads(1)
    caller_only = torch.get_num_threads()
    report.say(
        f"default pool {original}; after set_num_threads(2): {training}, "
        f"set_num_threads(1) (caller-only): {caller_only}"
    )
    ensure(training == 2 and caller_only == 1, "set_num_threads narrows or widens the pool")
    ensure(product_is_exact(192), "caller-only work is exact")

    # Live narrowing: the next call runs under the new setting; no rebuild.
    torch.set_num_threads(2)
    ensure(product_is_exact(192), "a two-thread product is exact too")
    torch.set_num_threads(1)
    report.say(f"after set_num_threads(max 1): pool {torch.get_num_threads()}")
    ensure(torch.get_num_threads() == 1, "live narrowing applies to the next call")
    torch.set_num_threads(original)


def default_memory(report: Report) -> None:
    report.say("step 3: memory pooling, the shared pool, ready cache and idle trim")

    if not torch.cuda.is_available():
        report.say(
            "PyTorch: no equivalent on CPU (system allocator); closest is the CUDA allocator"
        )
        report.say("skipped: the caching allocator needs a CUDA device and none is available")
        return

    torch.cuda.empty_cache()
    allocated, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    live = burst(8)
    loaded = torch.cuda.memory_allocated() - allocated
    grown = torch.cuda.memory_reserved() - reserved
    del live
    cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    report.say(
        f"8 MiB live: allocated {loaded // MIB} MiB, reserved grew {grown // MIB} MiB; "
        f"after release: cached {cached // MIB} MiB"
    )

    # Trim is the application's call at an idle boundary, never inside a training loop.
    before = torch.cuda.memory_reserved()
    torch.cuda.empty_cache()
    retired = before - torch.cuda.memory_reserved()
    report.say(f"empty_cache retired {retired // MIB} MiB")
    ensure(
        loaded == 8 * MIB and cached >= 8 * MIB and retired >= 8 * MIB,
        "released blocks stay ready for reuse and empty_cache retires them",
    )


def memory_recipes(report: Report) -> None:
    report.say("step 4: memory pooling, a hard cap and a throughput budget")

    if not torch.cuda.is_available():
        report.say("PyTorch: no equivalent on CPU; closest is set_per_process_memory_fraction")
        report.say("skipped: the CUDA allocator needs a CUDA device and none is available")
        return

    # Minimum footprint: one MiB over the cap is refused (fraction of total device memory).
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved()
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction((reserved + 4 * MIB) / total)
    try:
        live = burst(4)
        refused = False
        try:
            burst(1)
        except torch.OutOfMemoryError:
            refused = True
        at_cap = torch.cuda.memory_reserved() - reserved
        report.say(
            f"hard 4 MiB cap: reserved {at_cap // MIB} MiB, a fifth MiB refused with "
            f"OutOfMemoryError: {refused}"
        )
        ensure(at_cap == 4 * MIB and refused, "the cap is hard")
        del live
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    torch.cuda.empty_cache()

    # Throughput: later bursts reuse cached blocks without new reserved memory. PyTorch has no
    # in-process ready-cache bound; closest is PYTORCH_CUDA_ALLOC_CONF (read at the first CUDA call).
    drop = burst(6)
    del drop
    cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    before = torch.cuda.memory_reserved()
    warm = burst(2)
    grown = torch.cuda.memory_reserved() - before
    del warm
    setting = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "unset")
    report.say(
        f"after a 6 MiB burst cached {cached // MIB} MiB; two warm MiB reuse it, reserved grew "
        f"{grown // MIB} MiB (PYTORCH_CUDA_ALLOC_CONF: {setting})"
    )
    ensure(grown == 0, "reuse needs no new reserved memory")


def forward_deferral(report: Report) -> None:
    report.say("step 5: forward deferral, a short look at when pending work is realized")

    # PyTorch: no equivalent of DeferralPolicy. CPU work is eager (always "immediate"); CUDA
    # work is queued asynchronously and `torch.cuda.synchronize()` is the observation boundary.
    expected = [101.0] * 1024
    eager = add_chain(100, "cpu")
    report.say("100 adds: PyTorch CPU is eager, no pending history; every call completes")
    ensure(eager == expected, "a policy never changes a value")
    if torch.cuda.is_available():
        queued = add_chain(100, "cuda")
        torch.cuda.synchronize()
        report.say("100 adds on cuda: launches queue asynchronously; synchronize() completes them")
        ensure(queued == expected, "the launch queue never changes a value")
    else:
        report.say("skipped: the asynchronous launch queue needs a CUDA device")


def main() -> None:
    default_output = (
        Path(tempfile.gettempdir()) / "train-station-examples" / "runtime_configuration" / "pytorch"
    )
    parser = argparse.ArgumentParser(description="PyTorch twin of `runtime_configuration`")
    parser.add_argument("--output", type=Path, default=default_output)
    arguments = parser.parse_args()
    report = Report()
    report.say("figures are limits, counts and pool charges (not RSS); no timing is measured")

    no_configuration(report)
    cpu_budget(report)
    default_memory(report)
    memory_recipes(report)
    forward_deferral(report)

    report.say("artifacts: summary.txt")
    report.finish(arguments.output)


if __name__ == "__main__":
    main()
