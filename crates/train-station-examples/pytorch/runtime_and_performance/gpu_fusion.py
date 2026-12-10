"""Run `(activations + residual) * gate` on the GPU without writing the sum to device memory and
reading it back: one fused kernel computes the whole chain. For deployment, build the generated
code ahead of time so the serving process never emits any. Without a CUDA device the program says
so and succeeds.

PyTorch twin of `crates/train-station-examples/src/bin/runtime_and_performance/gpu_fusion.rs`
(guide: `docs/tutorials/runtime_and_performance/gpu_fusion.md`).

Run: `.venv/bin/python crates/train-station-examples/pytorch/runtime_and_performance/gpu_fusion.py
[--output DIRECTORY]`. The default output is `<temp>/train-station-examples/gpu_fusion/pytorch`.

Train Station vs PyTorch in this example:
- `CudaFusedProvider::compile` for one published chain is `torch.compile` on CUDA tensors: Inductor
  fuses the pointwise chain into one generated Triton kernel (`triton_poi_fused_add_mul_0`) and
  compiles it on the first call. Train Station's provider fuses only the chains it publishes;
  Inductor fuses any pointwise graph. Both emit at run time unless given an artifact.
- `FusedProbe` (`emitted`, `artifact_modules`, `launches`) has no counterpart. The closest here:
  `emitted` is Inductor's `fxgraph_cache_miss` counter (a graph compiled from scratch),
  `artifact_modules` is `fxgraph_cache_hit` (a graph taken from a cache), `launches` is the number
  of CUDA kernel events `torch.profiler` records for one call. The counters are internal to
  `torch._dynamo.utils`, not a stable API.
- `Artifact::build` (PTX built without a device, `parse` re-checking each module) is
  `torch.compiler.save_cache_artifacts()` / `load_cache_artifacts()`: a portable blob of
  Inductor graphs and Triton binaries. It needs a device to build, and loading does not
  re-verify the code. AOTInductor (`aoti_compile_and_package`) is the stricter ahead-of-time path
  but needs the CUDA toolkit (`CUDA_HOME`), which is not installed here.
- `FusedOptions::with_runtime_emission(false)` has no switch; the deployment step points both
  caches at an empty directory, loads the artifact, and checks that nothing was compiled from
  scratch. A real server would do this in a fresh process.
- Needs a CUDA build of torch and a device; neither a Cargo feature nor a toolkit is required.
"""

import argparse
import os
import statistics
import tempfile
import time
from pathlib import Path

import torch
from torch._dynamo.utils import counters
from torch.profiler import ProfilerActivity, profile

BATCH = 64
FEATURES = 1024
WARMUP = 10
REPETITIONS = 50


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


def chain(activations: torch.Tensor, residual: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """`(input0 + input1) * input2`, the chain that is compiled and the ordinary calls alike."""
    return (activations + residual) * gate


def open_device(report: Report) -> torch.device | None:
    """Step 1. The CUDA runtime is probed here, at run time, so the same script starts on a
    machine without CUDA and reports why."""
    report.say("step 1: open CUDA device 0")

    if not torch.cuda.is_available():
        reason = (
            "this torch build has no CUDA" if torch.version.cuda is None else "no usable device"
        )
        report.say(f"no CUDA device: {reason}")
        return None

    return torch.device("cuda", 0)


def start_clean_caches(directory: Path) -> None:
    """Points Inductor and Triton at empty caches, so a graph is compiled only if it is emitted."""
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(directory / "inductor")
    os.environ["TRITON_CACHE_DIR"] = str(directory / "triton")
    torch._dynamo.reset()
    counters.clear()


def median_milliseconds(function, arguments) -> float:
    """Median wall time of `function(*arguments)` with a device synchronize around each call."""
    for _ in range(WARMUP):
        function(*arguments)
    torch.cuda.synchronize()

    times = []
    for _ in range(REPETITIONS):
        started = time.perf_counter()
        function(*arguments)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - started) * 1e3)

    return statistics.median(times)


def fuse_and_apply(report: Report, device: torch.device, deployment: bool) -> None:
    """Steps 2 and 4: compile the chain, apply it to fresh device tensors and check it."""
    generator = torch.Generator().manual_seed(31)
    activations, residual, gate = (
        torch.randn(BATCH, FEATURES, generator=generator).to(device) for _ in range(3)
    )

    compiled = torch.compile(chain, dynamic=False)
    fused = compiled(activations, residual, gate)
    ordinary = chain(activations, residual, gate)

    # The chain has no fused multiply-add, so the generated kernel rounds like the eager ones.
    equals = torch.equal(fused, ordinary)
    emitted = counters["inductor"]["fxgraph_cache_miss"]
    artifact_modules = counters["inductor"]["fxgraph_cache_hit"]
    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        compiled(activations, residual, gate)
        torch.cuda.synchronize()
    launches = sum(event.device_type == torch.autograd.DeviceType.CUDA for event in trace.events())

    report.say(
        f"emitted {emitted} artifact modules {artifact_modules} generated launches {launches} "
        f"equals the ordinary calls: {equals}"
    )
    ensure(equals, "the fused chain equals the ordinary device calls")
    ensure(launches > 0, "the generated kernel launched")
    ensure(
        not deployment or (emitted == 0 and artifact_modules > 0),
        "the deployment loads the artifact and emits nothing",
    )

    if not deployment:
        arguments = (activations, residual, gate)
        report.say(
            f"host: median per call with synchronize, not asserted: eager "
            f"{median_milliseconds(chain, arguments):.3f} ms, compiled "
            f"{median_milliseconds(compiled, arguments):.3f} ms"
        )


def ship_artifact(report: Report, directory: Path) -> bytes:
    """Step 3. A build step would write these files; the serving process reads them."""
    report.say(
        "step 3: build the code ahead of time, write it to the output directory and read it back"
    )

    # Needs the compile of step 2 in this process: Inductor and Triton must have produced it.
    blob, info = torch.compiler.save_cache_artifacts()
    directory.mkdir(parents=True, exist_ok=True)
    manifest = "".join(f"{kind} {key}\n" for kind, keys in info.artifacts.items() for key in keys)
    (directory / "fused.manifest").write_text(manifest)
    (directory / "fused.artifacts").write_bytes(blob)

    restored = (directory / "fused.artifacts").read_bytes()
    report.say(f"the artifact holds {len(info.artifacts['inductor'])} modules")

    return restored


def main() -> None:
    default_output = (
        Path(tempfile.gettempdir()) / "train-station-examples" / "gpu_fusion" / "pytorch"
    )
    parser = argparse.ArgumentParser(description="GPU fusion, PyTorch twin.")
    parser.add_argument("--output", type=Path, default=default_output)
    arguments = parser.parse_args()

    report = Report()
    device = open_device(report)

    if device is not None:
        report.say("step 2: compile and apply the fused chain; the code is emitted at run time")
        start_clean_caches(arguments.output / "caches" / "emit")
        fuse_and_apply(report, device, deployment=False)

        artifact = ship_artifact(report, arguments.output)

        report.say("step 4: deploy from the artifact with an empty cache and nothing to emit")
        start_clean_caches(arguments.output / "caches" / "deploy")
        torch.compiler.load_cache_artifacts(artifact)
        fuse_and_apply(report, device, deployment=True)

        report.say("artifacts: summary.txt, fused.manifest, fused.artifacts")

    report.finish(arguments.output)


if __name__ == "__main__":
    main()
