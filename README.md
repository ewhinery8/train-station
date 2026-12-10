# Train Station

[![CI](https://github.com/ewhinery8/train-station/actions/workflows/ci.yml/badge.svg)](https://github.com/ewhinery8/train-station/actions/workflows/ci.yml)
[![Linux](https://github.com/ewhinery8/train-station/actions/workflows/ci-linux.yml/badge.svg)](https://github.com/ewhinery8/train-station/actions/workflows/ci-linux.yml)
[![Windows](https://github.com/ewhinery8/train-station/actions/workflows/ci-windows.yml/badge.svg)](https://github.com/ewhinery8/train-station/actions/workflows/ci-windows.yml)
[![macOS](https://github.com/ewhinery8/train-station/actions/workflows/ci-macos.yml/badge.svg)](https://github.com/ewhinery8/train-station/actions/workflows/ci-macos.yml)
[![Cross-Compile](https://github.com/ewhinery8/train-station/actions/workflows/cross-compile.yml/badge.svg)](https://github.com/ewhinery8/train-station/actions/workflows/cross-compile.yml)
[![Release](https://github.com/ewhinery8/train-station/actions/workflows/release.yml/badge.svg)](https://github.com/ewhinery8/train-station/actions/workflows/release.yml)
[![Crates.io](https://img.shields.io/crates/v/train-station.svg)](https://crates.io/crates/train-station)
[![Documentation](https://docs.rs/train-station/badge.svg)](https://docs.rs/train-station)
[![License](https://img.shields.io/crates/l/train-station.svg)](https://github.com/ewhinery8/train-station#license)
[![Rust Version](https://img.shields.io/badge/rustc-1.98.1+-blue.svg)](https://github.com/ewhinery8/train-station/blob/master/rust-toolchain.toml)

A high-performance, PyTorch-inspired, zero-dependency Rust machine learning library for research:
low-level control and simple composable primitives so people can build novel layers, architectures,
training procedures and systems.

> Pre-1.0 notice: the public API is still evolving. Until 1.0, breaking changes may occur in minor
> releases (0.x to 0.(x+1)). Pin versions if you need stability.

Version 0.4 is a ground-up rewrite. No code or API is carried over from 0.3; applications must port
to the new Tensor API. See the [changelog](CHANGELOG.md) for release and migration notes.

## Install

```toml
[dependencies]
train-station = "0.4"
```

The library is imported as `train_station`. Features are additive:

| Feature | Default | Effect |
|---|---|---|
| `parallel` | On | Library-owned CPU helper threads. `CpuThreading::CallerOnly` still forbids helpers for a client. |
| `io` | Off | Persistence through `train_station::io`: typed JSON documents and indexed binary archives. |
| `cuda` | Off | Optional CUDA providers and PTX generation through `train_station::cuda`. Builds without a toolkit; the driver and NVRTC load at run time. |

See the package's [feature guide](crates/train-station/README.md#features) for dependency lines and
the [build contract](crates/train-station/README.md#build-hardware-and-numerics) for the recommended
release profile.

## Quick start

Start with the package's [quick start](crates/train-station/README.md#quick-start): construct a
parameter, run forward and backward, update under `no_grad`, and read the loss with `item`. It uses
the default CPU runtime without setup and runs as a doctest.

The [configuration section](crates/train-station/README.md#configure) shows live worker, memory and
deferral controls, a dedicated runtime with `enter`, and runtime diagnostics.

## What is included

- **Tensors.** Views, broadcasting, in-place `foo_` operations and 17 built-in dtypes (`F32`, `F64`,
  `F16`, `BF16`, `Bool`, `I8` to `I128`, `U8` to `U128`, `C64`, `C128`). The generated
  [support ledger](docs/support-ledger/README.md#counts) records the registered operations, kernels
  and supported cells per dtype.
- **GradTrack.** Reverse-mode automatic differentiation through `backward()` and `grad()`.
- **Runtime.** A CPU runtime with a provider catalog, SIMD kernels selected at run time, deferred
  execution, bounded memory pools and compiled functions.
- **Persistence** (`io`). See the [persistence guide](crates/train-station/README.md#persistence-io-feature)
  and the [JSON](crates/train-station/docs/json-v1.md) and [binary](crates/train-station/docs/binary-v1.md)
  format specifications.
- **CUDA** (`cuda`). See the [CUDA guide](crates/train-station/README.md#cuda-cuda-feature).

The package README describes the [distinctive ideas](crates/train-station/README.md#distinctive-ideas):
iterator-first tensors, copy-on-write views, capacity-aware views, owner-local GradTrack and
SIMD-first allocation. Tensor and Runtime are `!Send + !Sync`; transfers carry values between
thread owners.

## Tutorials and examples

The [tutorial index](docs/tutorials/README.md) lists 19 guided programs in four tracks: basics,
models and training, reinforcement learning, and runtime and performance. Each has a PyTorch twin
for side-by-side comparison and a [timing comparison](docs/tutorials/timing_comparison.md) against
it. Programs run in release mode:

```sh
cargo run --release -p train-station-examples --bin tensors
```

## Platform support

The package's [verified target scope](crates/train-station/README.md#verified-target-scope) separates
native execution from cross-compilation. CPU and `io` execute on x86-64 Linux; Windows MSVC and
ARM64 Linux and macOS are cross-checked; other targets are deployment candidates. Native CUDA
execution supports x86-64 Linux GNU only.

## Dependencies

Every workspace crate, published or unpublished, has zero third-party crates. Normal, dev, build and
target-specific dependencies may only use paths to workspace members; the Rust standard library is
allowed. `Cargo.lock` contains only workspace packages.

System and driver libraries accessed through FFI, and separate reference-oracle processes (the
LibTorch C++ shim and the Python `safetensors` check), are outside this rule.

## Repository layout

The root is a virtual Cargo workspace. Bare root Cargo commands select only the core package; run
development commands from the repository root.

| Path | Package | Published |
|---|---|---|
| [`crates/train-station/`](crates/train-station/) | `train-station`, the library (`train_station`) | Yes |
| [`crates/train-station-examples/`](crates/train-station-examples/) | Tutorial programs, building blocks and their PyTorch twins | No |
| [`crates/train-station-validation/`](crates/train-station-validation/README.md) | Correctness validation and benchmarks against LibTorch and PyTorch | No |
| [`docs/`](docs/) | Tutorials, the support ledger and numerics notes | |

The toolchain is pinned in `rust-toolchain.toml` (Rust 1.98.1, edition 2024). Formatting is
`rustfmt.toml`; lints are `clippy.toml` and `[workspace.lints]` in `Cargo.toml`. The package
README lists the [test commands](crates/train-station/README.md#tests), and
[CONTRIBUTING.md](CONTRIBUTING.md) covers the workflow and the checks CI runs.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT)
at your option.

Some numerical routines in `train-station` adapt permissively licensed upstream code (fdlibm,
FreeBSD msun, musl, PyTorch c10/ATen and LLVM compiler-rt). Their notices ship with the crate in
[THIRD-PARTY-NOTICES.md](crates/train-station/THIRD-PARTY-NOTICES.md).

The unpublished `train-station-validation` and `train-station-examples` crates compare against
LibTorch and PyTorch, which developers download and install themselves (see the
[validation README](crates/train-station-validation/README.md#reference-setup)). This repository does
not include or redistribute either; they remain under their own licences (BSD-3 for PyTorch and
LibTorch, plus the NVIDIA terms of the CUDA libraries bundled in their CUDA builds).

PyTorch is a trademark of The Linux Foundation. Train Station is an independent project, not
affiliated with or endorsed by the PyTorch project, Meta or The Linux Foundation.
