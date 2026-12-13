# <img src="assets/icons/kernels.png" height="44" align="absmiddle" alt=""> CUDA

The optional `cuda` feature adds `train_station::cuda`: a CUDA device provider for F32 Add, Mul
and Matmul with their gradients, a generated-kernel fusion provider, and build-time PTX artifacts.
This page covers requirements, setup, what runs on the device and the limits. API details are in
the `train_station::cuda` rustdoc.

## At a glance

| | |
|---|---|
| Enable | `train-station = { version = "0.4", features = ["cuda"] }` |
| Native platform | x86-64 Linux GNU (`x86_64-unknown-linux-gnu`), including WSL2 |
| Build needs | Nothing CUDA-specific: no toolkit, headers, libraries or GPU |
| Run needs | A CUDA 13 driver (`libcuda.so.1`) and a complete NVRTC 13.x (`libnvrtc.so.13` plus its matching builtins), loaded on first use |
| Runs on the device | F32 equal-shape contiguous Add and Mul, rank-2 Matmul, their VJPs, F32 fills |
| Unsupported work | Returns `ErrorKind::Device`; never falls back to the CPU |
| Try it | `cargo run --release -p train-station-examples --features cuda --bin gpu_fusion` |
| Tested on | One RTX 5080 Laptop GPU (`sm_120`), WSL2, driver 592.01, NVRTC 13.0.88 |

## Quick start

```rust
use train_station::{BuiltinCpuProvider, Runtime, Tensor};
use train_station::cuda::CudaProvider;

let mut builder = Runtime::builder().install(BuiltinCpuProvider)?;
let provider = CudaProvider::try_new(0, "training")?;
let device = provider.install_device(&mut builder)?;
let runtime = builder.default_device(device).build()?;
runtime.enter(|| -> Result<(), train_station::TensorError> {
    let output = Tensor::ones(&[32, 64])?.matmul(&Tensor::full(&[64, 32], 0.25)?)?;
    let host = output.to_device(runtime.cpu_device().unwrap())?;
    assert_eq!(host.to_vec::<f32>()?[0], 16.0);
    Ok(())
})?;
```

- Install the CPU provider first: it supplies the shared dtypes, operation definitions and
  differentiation rules. CUDA kernels come only from the CUDA provider.
- `install_device` returns the device to pass to `default_device`; plain `builder.install(provider)`
  also works. Constructors then place tensors on the GPU unless `TensorOptions` names a device.
- Each `CudaProvider` owns one driver context and a label (`label()`). Equal labels never make two
  independently created contexts the same device. Clones share the context; installing one
  context twice fails.
- Results stay on the device until you call `to_device(cpu)`.

For a worked fusion example and its timings, see [GPU fusion](performance.md#gpu-fusion).

## Requirements

| Phase | Needs | On failure |
|---|---|---|
| Build, link and start a binary with `cuda` | The platform Rust toolchain only. Neither CUDA library is an ELF dependency | n/a |
| Feature off | Nothing; `train_station::cuda` does not exist | n/a |
| Other targets with `cuda` | Nothing; the same API compiles and links no native CUDA code | Construction returns `ErrorKind::Device` ("CUDA companion supports Linux 64-bit only") |
| First `CudaProvider` construction | Both libraries and every required symbol | `ErrorKind::Device` naming the library or symbol, the loader message and what to install |
| Context construction | `cuInit`, driver version at least 13000, NVRTC major version 13, a valid device ordinal, NVRTC compiling the built-in kernels, the driver loading their PTX | `ErrorKind::Device` |
| Generated or artifact fusion | A driver that accepts PTX ISA 8.0 for `sm_75` | Generation fails; the ordinary device path runs |

- NVRTC compiles the built-in kernels for `compute_75` with `--fmad=false --ftz=false
  --std=c++17`, so every deployment needs NVRTC, including one that ships PTX artifacts.
  `nvcc` is not needed.
- The GPU must support the PTX target. Passing the driver version check does not prove the
  driver accepts the PTX; module loading can still fail.
- Cargo features are additive: `default-features = false` does not remove `cuda` enabled by
  another dependency.

Interfaces used: the [CUDA 13.2 driver API](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-driver-api/index.html)
and the [NVRTC 13.0 API](https://docs.nvidia.com/cuda/archive/13.0.0/nvrtc/index.html).

## Finding the libraries at run time

The first provider construction loads `libcuda.so.1` and `libnvrtc.so.13`:

1. Each soname is opened through the [system loader search](https://man7.org/linux/man-pages/man3/dlopen.3.html)
   (`LD_LIBRARY_PATH`, the loader cache, system directories).
2. If that fails, each colon-separated directory in an environment variable is tried:

| Variable | Library |
|---|---|
| `CUDA_DRIVER_LIB_DIR` | `libcuda.so.1` (on WSL2, typically `/usr/lib/wsl/lib`) |
| `CUDA_NVRTC_LIB_DIR` | `libnvrtc.so.13` |

- The variables are read once, at the first construction; set them before it. They set no rpath
  and do not affect how the loader finds the libraries' own dependencies.
- The result, success or failure, is cached for the process lifetime. Restart after fixing a
  failed setup.
- Every symbol is validated before any context is created; a partial load closes its handles.
- NVRTC needs its exactly matching `libnvrtc-builtins` library discoverable when it compiles
  ([NVRTC builtins](https://docs.nvidia.com/cuda/archive/13.2.0/nvrtc/index.html#nvrtc-builtins-library)).
  An NVRTC without it cannot compile the built-in kernels. The check below puts the NVRTC
  directory on `LD_LIBRARY_PATH` for this reason.

## What runs on the device

| Capability | Supported domain |
|---|---|
| Add, Mul | F32, equal shapes, contiguous inputs; scalars, empty tensors, offsets and tails. Scalar and 16-byte-aligned `float4` kernels |
| Matmul | F32 rank-2, any positive or negative strides including transposes, empty M/N/K. Nonempty outputs need M ≤ 2,097,120 and ceil(N/32) ≤ 2,147,483,647 |
| Gradients | Add, Mul and Matmul VJPs, both inputs, repeated accumulation of contiguous F32 contributions |
| Constructors | `zeros`, `ones`, `full`, `empty` and their `*_with`/`*_like` forms: dense F32 only, filled on the device |
| Host data | `scalar`, `from_slice`, `from_iter`, `TensorBuilder`: packed on the CPU, then uploaded explicitly through pinned staging (any installed dtype) |
| Peer copy | Native when CUDA reports peer access, otherwise through pinned staging |
| Memory | Device, pinned host and managed allocations |

Anything else returns an error naming the operation, device and reason (for example
`no eligible kernel`). Unsupported work never runs on the CPU or triggers a hidden transfer.

- **Not on the device:** broadcast Add/Mul, batched or vector Matmul, other operations, non-F32
  fills, strided Add/Mul. Backward through slice, index, unfold or broadcast views is rejected.
- **Gradient seeds:** Mul needs contiguous output-shaped seeds; Matmul also accepts strided
  rank-2 seeds. Accumulating a noncontiguous contribution into a gradient fails and leaves earlier
  gradients unchanged.
- **Matmul grid limits** apply separately to each requested VJP (`gy @ right.T`, `left.T @ gy`).
  Empty outputs launch nothing and are exempt.
- **Numerics.** Mul uses `__fmul_rn`. Matmul keeps the strict ascending-K F32 FMA chain. No
  tensor cores, TF32, BF16 MMA or approximate arithmetic. For a product with one output column
  the CPU sums on a tree instead, so CPU and CUDA bits can differ there; see
  [numerics](numerics.md).
- `ErrorKind::Catalog` marks registry or dispatch-configuration faults, such as a forced kernel
  that is not registered.

## Fusion, graphs and artifacts (optional)

| Option | What it does | Default |
|---|---|---|
| `CudaFusedProvider::try_new(&provider)` | At `Runtime::compile`, turns a linear chain of 1–8 F32 `add`/`mul` nodes over at most four equal-shape contiguous operands into one generated kernel, bit-identical to the ordinary kernels | Not installed |
| `FusedOptions::with_graphs(true)` | Launches generated kernels through pooled CUDA graph instances (four per context) | Off |
| `FusedOptions::with_candidates(false)` | Loads only the default schedule; no tuning family | Candidates on |
| `with_artifact(Artifact::parse(manifest, ptx)?)` | Loads PTX produced at build time by `Artifact::build`, skipping runtime emission | None |
| `FusedOptions::with_runtime_emission(false)` | Forbids runtime PTX emission; a request the artifact does not match runs unfused | On |

- Install the fused provider after the CUDA provider it was created from.
- Any other region, dtype, layout or numerics declines, and the ordinary device kernels run.
- `Artifact::parse` checks an FNV-1a checksum (corruption, not authentication) and compares every
  byte of each module with what the current emitter produces; any difference is refused before
  loading. Only PTX is carried, so the driver still JIT-compiles it and NVRTC is still needed.
- Measured on the test GPU: graph launches were never slower than ordinary launches, and about
  5–7% faster only at 65,537 and 1,048,579 elements. Tuning (`Runtime::prepare`) costs 5.5 ms to
  1.3 s and the default schedule won 746 of 754 times, so the default is the recommendation.

The `gpu_fusion` example builds an artifact, parses it back and runs the chain with runtime
emission forbidden: [source](../crates/train-station-examples/src/bin/runtime_and_performance/gpu_fusion.rs).

## Policies and limits

**Completion.** Each context has one nonblocking stream; work is serialized, with no multi-stream
overlap. A failed launch drains the stream before returning. If the provider cannot prove the
device has finished with memory it may free (a failed context pop, event wait plus stream drain,
or flight teardown), the process aborts rather than risk freeing memory in use.

**Threads.** Both providers run on the calling thread (`requires_library_helpers() == false`), so
they work under `runtime::CpuThreading::CallerOnly`. Driver and NVRTC service threads are outside
that setting.

**Memory accounting.** The runtime `memory::MemoryPolicy` backing limit covers device, managed and
pinned allocations, charged until the last owner frees them. It does not cover Rust heap, driver
or compiler memory, contexts or the driver JIT cache, and does not bound total VRAM.

| Resource | Bound |
|---|---|
| Outstanding submissions | 64 per runtime owner |
| Generated variants | `plan::CompileLimits` bounds attempts and retained count and bytes |
| Loaded generated modules | At most 8 schedules per entry; charged PTX length plus a 4 KiB estimate per module |
| Graph instances | 4 per context, charged a 16 KiB estimate each (256 KiB budget) |

**Failed frees.** A free that cannot be confirmed stays charged, is never retried, and keeps its
context alive until exit. Inspect them with `CudaProvider::release_failures()` (first eight),
`unconfirmed_release_count()` and `unconfirmed_release_bytes()`.

## Verify an installation

```bash
env -u CUDA_DRIVER_LIB_DIR -u CUDA_NVRTC_LIB_DIR -u LD_LIBRARY_PATH \
  cargo build -p train-station-examples --features cuda --bin gpu_fusion
readelf -d ./target/debug/gpu_fusion          # must list neither libcuda nor libnvrtc
CUDA_DRIVER_LIB_DIR=/usr/lib/wsl/lib \
CUDA_NVRTC_LIB_DIR=/path/to/nvrtc/lib LD_LIBRARY_PATH=/path/to/nvrtc/lib \
  ./target/debug/gpu_fusion
```

The example exits successfully even without a device (it prints `no CUDA device: ...`), so check
its output: a real run prints `emitted 0`, positive `artifact modules` and `generated launches`,
and `equals the ordinary calls: true`.

To count native work in your own program, pass a `CudaProbe` to
`CudaProvider::try_new_with_probe`: `launches()` counts kernel launches and `host_waits()` counts
host waits. `FusedProbe` does the same for the fusion provider. Counters measure work, not speed.

From a checkout with a GPU, the device tests run serially (two-GPU cases return early on one GPU):

```bash
cargo test --profile examples -p train-station --features cuda \
  --test device --test mul --test fused --test fused_graph --test fused_tails \
  --test fused_training --test aot --test peer -- --test-threads=1
```

The [support ledger](support-ledger/README.md) lists the CUDA cells. Other GPUs, drivers, native
Windows and physical peer links are unverified.
