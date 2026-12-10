# Cargo features

## Purpose

The Tensor library has three features you can choose in your own `Cargo.toml`, and one build setting
that is not a feature. This guide runs one program under several Cargo invocations so you see what
each choice changes and what it never changes. Reading time: about 10 minutes.

PyTorch version: [`pytorch/basics/cargo_features.py`](../../../crates/train-station-examples/pytorch/basics/cargo_features.py)

| Feature | Default | Turns on |
|---|---|---|
| `parallel` | yes | library-owned CPU helper threads (`CpuThreading::CallerOnly` still forbids them per client) |
| `io` | no | persistence codecs and archives in `train_station::io` |
| `cuda` | no | providers, loader and PTX emitter in `train_station::cuda` |

A fourth feature, `validation`, is an internal harness switch outside the semver contract. Never
enable it. Features are additive and never change a result. The `io` and `cuda` modules do not exist
when their feature is off. `cuda` builds without a toolkit; the driver and NVRTC load at run time.

## Prerequisites

[Tensors](tensors.md). [Runtime configuration](runtime_configuration.md) explains the worker limits
that step 2 prints.

## Steps

1. **Features in this binary.** `cfg!(feature = "parallel")` and `cfg!(feature = "cuda")` are fixed
   when the program is compiled; `io` is always on in this package. Cargo unifies features: if any
   crate in your build enables `parallel`, it is on for all of them.
2. **`parallel`.** A two-worker executor serves two runtimes. With the feature the helpers-allowed
   client has limit 2 (the caller plus one helper); without it no helper is compiled and the limit is
   1. The `CallerOnly` client is 1 either way. The default runtime's executor capacity depends on your
   machine (24 here); its client limit is the capacity with `parallel` and 1 without.
3. **A feature never changes a result.** One seeded `[256, 256]` matmul runs on a helpers-allowed and
   a caller-only runtime; the program folds every output bit into one checksum. The checksum is the
   same for both runtimes and, as the runs below show, for every feature set.
4. **`io`.** `to_json`, `from_json`, `to_binary` and `from_binary` round-trip a `[3]` tensor and
   reload the exact bits. Without `io`, `train_station::io` does not exist, so your `Cargo.toml` line
   must enable it (the table at the end).
5. **`cuda`.** With the feature the program tries `CudaProvider::try_new(0, ...)` and prints
   `no CUDA device: ...` and continues when the driver or NVRTC is missing; it never fails. Without the
   feature it prints that the module is absent. Compiled in `#[cfg(feature = "cuda")]` form, one
   program builds both ways.
6. **Build baseline versus run-time detection.** `cfg!(target_feature = ...)` reports the
   instruction sets the compiler may use anywhere in the binary (set by `RUSTFLAGS`).
   `CpuFeatures::detect()` reports what this CPU has at run time, and
   `default_runtime()?.cpu_features()` the set the runtime selects from the detected ones. The
   default runtime does not select AVX-512 (opt-in with `RuntimeBuilder::cpu_features`).

## Run it four ways

The program accepts only `--output DIRECTORY`. Recorded output (`--release`, this host, 24 logical
CPUs, no CUDA driver). Every run printed the checksum `ed4dfef94d5eba26` twice, once per runtime.

```sh
cargo run --release -p train-station-examples --bin cargo_features
```

```text
step 1: features compiled into this binary
parallel on   library helper threads split one large kernel across cores
io       on   train_station::io: JSON and binary persistence (this crate always enables it)
cuda     off  train_station::cuda: GPU providers, loader, PTX emitter
step 2: parallel, library helper threads
executor capacity 2; helpers-allowed limit 2, caller-only limit 1
default runtime on this machine: executor capacity 24, its client limit 24
step 3: a feature never changes a result
256 x 256 seeded matmul, bit checksum ed4dfef94d5eba26
same product, caller-only runtime, checksum ed4dfef94d5eba26
step 4: io, a tensor round trip
JSON document: {"format":"train-station.tensor","version":1,"dtype":"f32","shape":[3],"encoding":"values","data":[0.5,-1.25,3.0]}
binary archive: 188 bytes
step 5: cuda, not compiled in
the cuda feature is off: train_station::cuda does not exist in this build
step 6: build baseline versus run-time detection
build baseline (RUSTFLAGS): sse2 true, avx2 false, fma false, avx512f false
detected on this CPU: sse2 true, avx2 true, fma true, avx512f false
selected by the default runtime: sse2 true, avx2 true, fma true, avx512f false
artifacts: summary.txt
```

**Without `parallel`.** Only the lines that change are shown; step 3 prints the same checksum.

```sh
cargo run --release -p train-station-examples --no-default-features --bin cargo_features
```

```text
parallel off  library helper threads split one large kernel across cores
executor capacity 2; helpers-allowed limit 1, caller-only limit 1
default runtime on this machine: executor capacity 24, its client limit 1
256 x 256 seeded matmul, bit checksum ed4dfef94d5eba26
```

**With `cuda`.** This host has no CUDA 13 runtime, so step 5 reports it and the program succeeds.
Other lines are as in the default run. On a machine with a device step 5 prints
`CUDA device 0 opened`.

```sh
cargo run --release -p train-station-examples --features cuda --bin cargo_features
```

```text
cuda     on   train_station::cuda: GPU providers, loader, PTX emitter
step 5: cuda, open device 0
no CUDA device: CUDA runtime load failed: libnvrtc.so.13: libnvrtc.so.13: cannot open shared object file: No such file or directory; install a CUDA 13-capable NVIDIA driver (libcuda.so.1) and NVRTC 13.x (libnvrtc.so.13 with matching builtins); set CUDA_DRIVER_LIB_DIR and CUDA_NVRTC_LIB_DIR for extra runtime search directories
```

**Native CPU baseline.** A stock build keeps the compiler's deployment baseline: the core carries its
scalar, SSE2, AVX2 and AVX-512 bodies and selects among them at run time. `-C target-cpu=native`
raises the minimum CPU for the whole binary, including fallback code, while the core keeps its
dispatch and its result bits. A run-time feature mask cannot restore portability to weaker CPUs, so
use it only for a known deployment CPU. It changes `RUSTFLAGS`, so Cargo rebuilds the core and the
examples.

```sh
RUSTFLAGS="-C target-cpu=native" cargo run --release -p train-station-examples --bin cargo_features
```

Only the lines that change are shown. A changed `RUSTFLAGS` or feature set rebuilds the core in release,
which takes many minutes.

```text
256 x 256 seeded matmul, bit checksum ed4dfef94d5eba26
build baseline (RUSTFLAGS): sse2 true, avx2 true, fma true, avx512f false
detected on this CPU: sse2 true, avx2 true, fma true, avx512f false
```

The baseline now lists AVX2 and FMA, and the checksum is unchanged. Deploy such a binary only on CPUs
that have what it lists.

## Choose your dependency line

The package is `train-station` on crates.io; the library name is `train_station`.

| You want | Dependency line |
|---|---|
| CPU training or inference | `train-station = "0.4"` |
| plus checkpoints (`io`) | `train-station = { version = "0.4", features = ["io"] }` |
| serial, no library helper threads | `train-station = { version = "0.4", default-features = false }` |
| plus the optional GPU path | `train-station = { version = "0.4", features = ["io", "cuda"] }` |

`io` and `cuda` do not imply each other. For a release build also copy the profile lines in the core README ("Build, hardware and numerics").

## Next

[Threads](../runtime_and_performance/threads.md) for your own threads,
[Ease versus speed](../runtime_and_performance/ease_vs_speed.md) for compiled functions, or the
[tutorial index](../README.md).
