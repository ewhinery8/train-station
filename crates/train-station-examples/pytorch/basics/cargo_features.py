"""PyTorch twin of `cargo_features`: what a PyTorch build contains and what runs at run time.

The Rust program is for someone adding the library to a `Cargo.toml`: it reports the Cargo
features the binary was compiled with and shows each one at work (`parallel`, `io`, `cuda`), that
a feature never changes a result, and the split between the build baseline and the CPU features
detected at run time. Python has no compile-time features: a PyTorch wheel is built elsewhere and
you can only read what it contains. This twin shows the closest honest equivalents and marks the
steps with none ("PyTorch: no equivalent, closest is X").

Rust program: crates/train-station-examples/src/bin/basics/cargo_features.rs
Guide:        docs/tutorials/basics/cargo_features.md
Run:          .venv/bin/python crates/train-station-examples/pytorch/basics/cargo_features.py [--output DIR]

Train Station vs PyTorch, as this example shows it:
  * Features: Train Station chooses `parallel`, `io` and `cuda` in your own build; PyTorch chooses
    them when the wheel is built. You read them with `torch.__config__.show()`,
    `torch.backends.openmp.is_available()`, `torch.backends.cuda.is_built()` and `torch.version.cuda`.
  * Results: in Train Station a feature (helper threads) never changes the bits. In PyTorch the
    thread count can: step 3 measures this host and prints whether the checksums match.
  * Persistence: always present as `torch.save` / `torch.load` (no feature), with no JSON form.
  * Instruction sets: PyTorch ships kernels for several CPU capabilities in one wheel and picks at
    run time (`torch.backends.cpu.get_cpu_capability()`, overridable with `ATEN_CPU_CAPABILITY`);
    it exposes no per-flag detection, so step 6 reads `/proc/cpuinfo` on Linux.
"""

import argparse
import io
import json
import sys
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


def checksum(tensor: torch.Tensor) -> int:
    """Folds every F32 bit pattern into one 64-bit number."""
    total = 0
    for word in tensor.contiguous().view(torch.int32).flatten().tolist():
        total = (total * 1_000_003 + (word & 0xFFFFFFFF)) % (1 << 64)
    return total


def on_off(on: bool) -> str:
    return "on" if on else "off"


def features_in_this_build(report: Report) -> None:
    report.say("step 1: features compiled into this binary")

    # PyTorch: no Cargo features; the wheel's build options are read, not chosen.
    report.say(
        f"parallel {on_off(torch.backends.openmp.is_available()):<4} "
        "OpenMP intra-op threads (closest to the library helper threads)"
    )
    report.say(f"io       {on_off(True):<4} torch.save / torch.load (always built in, no feature)")
    report.say(
        f"cuda     {on_off(torch.backends.cuda.is_built()):<4} "
        f"CUDA build (torch.version.cuda = {torch.version.cuda})"
    )
    report.say(f"torch {torch.__version__}; torch.__config__.show() lists every build option")


def parallel_threads(report: Report) -> None:
    report.say("step 2: parallel, library helper threads")

    # PyTorch: no per-client budgets; the process-wide pool size is the closest limit.
    original = torch.get_num_threads()
    torch.set_num_threads(2)
    helpers_allowed = torch.get_num_threads()
    torch.set_num_threads(1)
    caller_only = torch.get_num_threads()
    report.say(
        f"set_num_threads capacity 2; helpers-allowed limit {helpers_allowed}, "
        f"caller-only limit {caller_only}"
    )
    expected = 2 if torch.backends.openmp.is_available() else 1
    ensure(
        helpers_allowed == expected and caller_only == 1,
        "without OpenMP every pool is the caller alone; one thread is the caller alone with it too",
    )

    torch.set_num_threads(original)
    report.say(f"default on this machine: pool {torch.get_num_threads()} threads")


def results_do_not_change(report: Report) -> None:
    report.say("step 3: a feature never changes a result")

    original = torch.get_num_threads()
    torch.manual_seed(7)
    left, right = torch.randn(256, 256), torch.randn(256, 256)

    allowed = checksum(left @ right)
    again = checksum(left @ right)
    torch.set_num_threads(1)
    alone = checksum(left @ right)
    torch.set_num_threads(original)

    report.say(f"256 x 256 seeded matmul, bit checksum {allowed:016x}")
    report.say(f"same product, one thread, checksum {alone:016x}")
    # Measured difference: PyTorch does not promise equal bits across thread counts. On the
    # 24-thread dev host the two checksums differ; the same configuration always repeats.
    report.say(f"PyTorch: bits match across thread counts on this host: {allowed == alone}")
    ensure(allowed == again, "the same thread count repeats the same bits")


def persistence(report: Report) -> None:
    report.say("step 4: io, a tensor round trip")

    tensor = torch.tensor([0.5, -1.25, 3.0])

    # PyTorch: no built-in JSON tensor format; json.dumps of tolist() keeps values, not the dtype.
    text = json.dumps(tensor.tolist())
    from_json = torch.tensor(json.loads(text))
    buffer = io.BytesIO()
    torch.save(tensor, buffer)
    archive = buffer.getvalue()
    from_binary = torch.load(io.BytesIO(archive), weights_only=True)
    report.say(f"JSON document: {text}")
    report.say(f"binary archive: {len(archive)} bytes")

    exact = torch.equal(from_json.view(torch.int32), tensor.view(torch.int32))
    ensure(
        exact and torch.equal(from_binary.view(torch.int32), tensor.view(torch.int32)),
        "both formats reload the exact bits",
    )


def gpu_path(report: Report) -> None:
    if not torch.backends.cuda.is_built():
        report.say("step 5: cuda, not compiled in")
        report.say("this wheel is a CPU build: torch.cuda cannot open a device")
        return

    report.say("step 5: cuda, open device 0")
    # The driver loads here, at run time, so `import torch` works on any machine.
    if torch.cuda.is_available():
        report.say(f"CUDA device 0 opened: {torch.cuda.get_device_name(0)}")
    else:
        report.say("no CUDA device: torch.cuda.is_available() is False")


def cpu_flags() -> dict[str, bool] | None:
    """Flags of the first CPU in /proc/cpuinfo, or None where that file does not exist."""
    names = ("sse2", "avx2", "fma", "avx512f")
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return None
    line = next((row for row in text.splitlines() if row.startswith("flags")), "")
    present = line.split(":", 1)[-1].split()
    return {name: name in present for name in names}


def cpu_instruction_sets(report: Report) -> None:
    report.say("step 6: build baseline versus run-time detection")

    # PyTorch: no build baseline to print; one wheel carries DEFAULT, AVX2 and AVX512 kernels.
    capability = torch.backends.cpu.get_cpu_capability()
    report.say(
        f"build baseline: one wheel with several kernel sets ({sys.platform}, generic x86-64)"
    )

    flags = cpu_flags()
    if flags is None:
        report.say("skipped: /proc/cpuinfo is not available, PyTorch has no per-flag query")
    else:
        shown = ", ".join(f"{name} {str(on).lower()}" for name, on in flags.items())
        report.say(f"detected on this CPU (from /proc/cpuinfo): {shown}")
    report.say(f"selected by PyTorch at run time: {capability}")
    if flags is not None:
        needed = {"AVX2": "avx2", "AVX512": "avx512f"}.get(capability)
        ensure(
            needed is None or flags[needed],
            "the runtime never selects an instruction set the CPU lacks",
        )


def main() -> None:
    default_output = (
        Path(tempfile.gettempdir()) / "train-station-examples" / "cargo_features" / "pytorch"
    )
    parser = argparse.ArgumentParser(description="PyTorch twin of the `cargo_features` example")
    parser.add_argument("--output", type=Path, default=default_output)
    arguments = parser.parse_args()
    report = Report()

    features_in_this_build(report)
    parallel_threads(report)
    results_do_not_change(report)
    persistence(report)
    gpu_path(report)
    cpu_instruction_sets(report)

    report.say("artifacts: summary.txt")
    report.finish(arguments.output)


if __name__ == "__main__":
    main()
