# GPU fusion

## Purpose

You run a bias, residual and gate on the GPU as `(activations + residual) * gate`. Written as
ordinary calls, the add writes its result to device memory and the multiply reads it back. A fused
kernel computes the whole chain in one pass and never materializes the sum. This guide runs that
kernel, then shows how to ship its generated PTX (the GPU's assembly text) ahead of time, so a
serving process loads finished code and never emits any.

PyTorch version: [`pytorch/runtime_and_performance/gpu_fusion.py`](../../../crates/train-station-examples/pytorch/runtime_and_performance/gpu_fusion.py)

## Prerequisites

[Ease versus speed](ease_vs_speed.md), which compiles the same residual-add-and-gate chain for the CPU. A CUDA
device and driver are needed to see the kernel run. Without one the program prints
`no CUDA device: <reason>` and exits successfully; building needs no CUDA toolkit, because the
driver and the NVRTC runtime compiler are loaded at run time.

## Tensor shapes

| Name | Shape | dtype | Placement |
|---|---|---|---|
| `activations`, `residual`, `gate` | `[64, 1024]` | F32 | CUDA device 0 |
| result | `[64, 1024]` | F32 | CUDA device 0; compared on the host |

The fused kernel serves outputs of at least 1024 elements; smaller ones run the ordinary kernels.

## Steps

1. **Open the device.** `CudaProvider::try_new(0, "gpu-fusion")` loads the driver and creates a
   context. A machine without CUDA returns an error here, and the program reports it and stops.
2. **Compile and apply the fused chain.** Install the `CudaFusedProvider` made from that context,
   call `compile` for rank-2 tensors, then `apply` it to device tensors. A `FusedProbe` counts what
   the provider did: `emitted` is how many PTX modules it generated at run time, `artifact_modules`
   how many it took from an artifact, `launches` how many fused kernels ran. The result is moved to
   the host and compared bit for bit with `activations.add(&residual)?.mul(&gate)?` on the device.
   Here PTX is emitted at run time, so `emitted` is positive.
3. **Build the artifact ahead of time.** `Artifact::build` produces the same PTX without a device.
   The program writes `fused.manifest` (what the PTX serves) and `fused.ptx` to the output
   directory, as your build step would, then reads them back with `Artifact::parse`, which
   re-checks every module against the approved emission and refuses a damaged file.
4. **Deploy from the artifact.** `with_artifact` installs it and
   `FusedOptions::with_runtime_emission(false)` forbids emitting, so the PTX can only come from the
   files. The program applies the chain again and checks the counters.

## Run

```sh
cargo run --release -p train-station-examples --features cuda --bin gpu_fusion
```

On WSL2 the driver library is in `/usr/lib/wsl/lib`; if it is not found, set
`CUDA_DRIVER_LIB_DIR=/usr/lib/wsl/lib`. NVRTC 13.x (`libnvrtc.so.13` with its
`libnvrtc-builtins`) must be on `CUDA_NVRTC_LIB_DIR` or the library path when it is not installed
system-wide. The program accepts only `--output DIRECTORY`. Default
builds of the package leave out this program and need no CUDA setup.

## Expected output and artifacts

```text
step 1: open CUDA device 0
step 2: compile and apply the fused chain; the PTX is emitted at run time
emitted 3 artifact modules 0 generated launches 1 equals the ordinary calls: true
step 3: build the PTX ahead of time, write it to the output directory and read it back
the artifact holds 3 modules
step 4: deploy from the artifact with runtime emission forbidden
emitted 0 artifact modules 3 generated launches 1 equals the ordinary calls: true
artifacts: summary.txt, fused.manifest, fused.ptx
```

Step 2 emits its three modules (one per schedule block size) at run time; step 4 loads the same
three from the artifact and emits none. Without a CUDA device the output is:

```text
step 1: open CUDA device 0
no CUDA device: <the driver or NVRTC error>
```

Artifacts: `summary.txt`, `fused.manifest` and `fused.ptx` in the output directory; without a
device only `summary.txt`.

Exit status alone does not show success, because the no-device path also exits with status 0.
On a CUDA host judge the run by the step 4 line: `emitted 0`, a positive `artifact modules` count, a
positive `generated launches` count and `equals the ordinary calls: true`. The program also checks
these itself and fails with a non-zero status when a check does not hold. No timing is measured.

## Reload or evaluate

The artifact files are the reloadable output: step 3 reads them back with `Artifact::parse`. A
deployment would ship the two files next to the binary and call `parse` at startup.

## Next

The [tutorial index](../README.md). The core provider, generator and artifact contracts are described
in `crates/train-station/src/cuda/README.md`.
