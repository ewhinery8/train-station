<!-- This file is also the crates.io page, where relative links do not resolve: keep links and images absolute. -->
<p align="center">
  <img src="https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/banner.jpg" alt="Train Station: the fundamental ML toolkit. Ultimate performance, zero dependencies, maximum control." width="100%">
</p>

<p align="center">
  <a href="https://github.com/ewhinery8/train-station/actions/workflows/ci.yml"><img src="https://github.com/ewhinery8/train-station/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://crates.io/crates/train-station"><img src="https://img.shields.io/crates/v/train-station.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/train-station"><img src="https://docs.rs/train-station/badge.svg" alt="Documentation"></a>
  <a href="#license"><img src="https://img.shields.io/crates/l/train-station.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/dependencies-0-brightgreen.svg" alt="Zero dependencies">
</p>

**Train Station is the fundamental machine learning toolkit for Rust**: PyTorch-style tensors,
automatic differentiation and a fast CPU runtime in pure Rust, with zero dependencies. It gives
researchers and engineers small, verified primitives to build new layers, architectures and
training methods on, then ships them as one self-contained binary.

## Performance

<p align="center">
  <img src="https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/charts/headline.png" width="820" alt="Speedup over PyTorch on the same 4 CPU cores, log scale. Forward and backward: causal attention (GPT-2 style) 2.0 times, attention (BERT-base) 1.6 times, softmax 1.3 times, ResNet 3 by 3 convolution 1.2 times, BERT-base linear projection 1.2 times, SAC and TD3 linear layer 1.2 times, cross-entropy over 1000 classes 1.1 times. MLP training step 1.9 times. Full reinforcement-learning runs at default settings: TD3 2.5 times, DQN 1.3 times, SAC 1.3 times.">
</p>

**Core for core, as fast as PyTorch on average, and faster on 10 of 15 typical workloads.** Across
BERT-base, GPT-2, ResNet, ImageNet and SAC/TD3 shapes on the same 4 cores, Train Station averages
**1.1×** PyTorch's speed (geometric mean), from 0.4× (layer norm) to **2.0×** (causal attention).
With every core of a 24-core machine at each library's defaults it averages 0.8×, from 0.13× to
1.9×: faster on attention and small-model training, slower today on large matrix multiplies,
convolutions, GELU and layer norm.

- **Fast to iterate.** An MLP training step runs 1.7–1.9× faster than PyTorch's at default
  settings, and full TD3, DQN and SAC runs finish 1.3–2.5× sooner.
- **Starts instantly.** A Train Station program is running in under a millisecond; `import torch`
  alone takes 0.85 s.
- **Memory that stays put.** The pool serves 99.9% of a training step's buffers from reuse: 9 new
  system allocations in 50 steps instead of 7,000, and a 1.1–1.3× faster step.

**Only getting faster.** Every release targets the slowest operations first and keeps refining the
kernels, so these numbers improve from release to release. Found a slow operation or shape?
[Report it](https://github.com/ewhinery8/train-station/issues/new?template=feature_request.yml)
through the feature request form (kind: Performance) and include the shape, dtype and your timing.

Setup, method and the operations still slower than PyTorch:
[Performance](https://github.com/ewhinery8/train-station/blob/master/docs/performance.md#results).

## Secure by construction

Every dependency is code you ship without reading. A typical ML framework brings a Python
interpreter, C++ libraries and dozens of packages with it; Train Station brings none.

- **No dependencies to attack.** Nothing but the Rust standard library, so every attack vector a
  dependency would add is gone: no transitive crates to audit, pin or patch. `cargo tree` prints
  one line.
- **Nothing to load at run time.** No Python interpreter and no shared libraries; with musl, one
  fully static binary. The optional CUDA driver loads only when you ask for a GPU.

Report vulnerabilities privately: [SECURITY.md](https://github.com/ewhinery8/train-station/blob/master/SECURITY.md).

## Train Station and PyTorch

| | Train Station | PyTorch |
|---|:---:|:---:|
| **Familiar from day one** | | |
| PyTorch-style API: `Tensor`, `a + b`, `backward()`, `no_grad()`, `requires_grad` | ✅ | ✅ |
| 17 dtypes: `f16`, `bf16`, `f32`, `f64`, complex, signed and unsigned integers, `bool` | ✅ | ✅ |
| Linear, convolution, attention, layer and RMS norm, softmax, cross-entropy | ✅ | ✅ |
| Save and load, `requires_grad` included, safetensors-compatible | ✅ | ✅ |
| **Built for research** | | |
| Bit-identical CPU results on every SIMD level and at every thread count | ✅ | |
| Every operation and gradient verified against LibTorch on every dtype | ✅ | |
| Automatic fusion with no compile step; switch to immediate execution to debug | ✅ | |
| Thread control per runtime: worker ceilings, core pinning, allowed CPUs, caller-only mode | ✅ | one global thread count |
| Memory control: hard CPU budgets, cache size and retention, `trim_memory()`, pools shared across runtimes | ✅ | |
| Extend in plain Rust: your own operations, kernels, dtypes and devices | ✅ | C++ extensions |
| **Built for deployment** | | |
| Zero dependencies: pure Rust, no Python, no C++ runtime, no build scripts | ✅ | |
| One static binary that starts in under a millisecond (`import torch`: 0.85 s) | ✅ | |
| Compile-time thread safety, with zero-copy transfers between threads | ✅ | |

Switching from PyTorch? [Coming from PyTorch](https://github.com/ewhinery8/train-station/blob/master/docs/getting-started.md#coming-from-pytorch) maps each
habit to its Train Station form, and every example program has a PyTorch twin.

## Quick start

```toml
[dependencies]
train-station = "0.4"
```

Fit `y = 2x` by gradient descent. No setup is needed on the CPU:

```rust
use train_station::{Tensor, TensorError, no_grad};

fn main() -> Result<(), TensorError> {
    let x = Tensor::from_slice(&[1.0_f32, 2.0, 3.0])?;
    let y = Tensor::from_slice(&[2.0_f32, 4.0, 6.0])?;
    let mut w = Tensor::scalar(0.5_f32)?.requires_grad(true)?;

    for _ in 0..50 {
        let loss = (&x * &w - &y).square()?.mean()?;
        loss.backward()?;
        let _guard = no_grad();
        let step = w.grad().expect("backward sets the gradient") * 0.1;
        w -= step;
        w.zero_grad()?;
    }
    println!("w = {:.4}", w.item::<f32>()?); // w = 2.0000
    Ok(())
}
```

### Operators or methods: your choice

Every operator calls the method of the same name, so both forms run the same kernels and both are
deferred and fused by the planner.

| Operator | Method | On error |
|---|---|---|
| `&a + &b`, `&a * 0.5`, `-&a` | `a.add(&b)?`, `a.mul_scalar(0.5)?`, `a.neg()?` | the operator panics with the error; the method returns it |
| `a += &b`, `a *= 0.5` | `a.add_(&b)?`, `a.mul_scalar_(0.5)?` | the same |

Use operators for readable math, and methods where you want to handle errors with `?` or need an
operation that has no operator, such as `matmul`, `square` or `sum`.

## Under the hood

What makes it fast, and what it lets you control. Methods, hardware and every result are in
[Performance](https://github.com/ewhinery8/train-station/blob/master/docs/performance.md).

| | |
|---|---|
| **Fused by default** | Operations are queued and planned in batches, so elementwise chains run as one kernel with no setup. Compile a `Fusion` to reuse a plan on a hot path. |
| **Pooled memory** | Tensors come from a size-class pool with an adaptive ready cache: a training step reuses 99.9% of its buffers instead of asking the system allocator. `MemoryPolicy` sets hard budgets. |
| **One CPU budget** | Every runtime in the process shares one worker pool, so training, inference and data threads never oversubscribe the cores. A kernel's team grows with its work and leaves a quarter of the cores free, so small calls stay cheap and large ones scale. |
| **Copy-on-write views** | Slices, transposes and reshapes are zero-copy and differentiable; data is copied only when written. |
| **Iterator-first** | `for step in x.iter_axis(1)?` walks samples or time steps as zero-copy views that still differentiate; `collect_tensor(axis)` stacks results back into a Tensor. |
| **Same bits everywhere** | CPU results depend only on the inputs, never on the SIMD level or thread count. |
| **Zero-copy threads** | `Transfer` moves tensors and gradients between your own threads without serializing. |

## Documentation

| | Guide | Read it to |
|---|---|---|
| <img src="https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/icons/pipeline.png" width="48" alt=""> | [Examples and learning path](https://github.com/ewhinery8/train-station/blob/master/docs/examples.md) | run the 20 example programs, in a recommended order for learning the library |
| <img src="https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/icons/tensor.png" width="48" alt=""> | [Getting started](https://github.com/ewhinery8/train-station/blob/master/docs/getting-started.md) | install, pick features, use tensors and gradients, map PyTorch code |
| <img src="https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/icons/model.png" width="48" alt=""> | [Training](https://github.com/ewhinery8/train-station/blob/master/docs/training.md) | build models, losses, optimizers and training loops; save and load |
| <img src="https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/icons/yard.png" width="48" alt=""> | [Reinforcement learning](https://github.com/ewhinery8/train-station/blob/master/docs/reinforcement-learning.md) | run and adapt the DQN, PPO, SAC and TD3 programs |
| <img src="https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/icons/benchmark.png" width="48" alt=""> | [Performance](https://github.com/ewhinery8/train-station/blob/master/docs/performance.md) | measured speed against PyTorch, threads, runtime tuning and fused hot steps |
| <img src="https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/icons/op.png" width="48" alt=""> | [Numerics](https://github.com/ewhinery8/train-station/blob/master/docs/numerics.md) | understand NaN, precision, masks and mixed precision |
| <img src="https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/icons/kernels.png" width="48" alt=""> | [CUDA](https://github.com/ewhinery8/train-station/blob/master/docs/cuda.md) | set up the optional GPU provider |
| <img src="https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/icons/memory.png" width="48" alt=""> | [File formats](https://github.com/ewhinery8/train-station/blob/master/docs/file-formats.md) | read or write the JSON and binary formats |
| <img src="https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/icons/scheduler.png" width="48" alt=""> | [Validation](https://github.com/ewhinery8/train-station/blob/master/docs/validation.md) | check correctness and speed against LibTorch and PyTorch |

The [API reference](https://docs.rs/train-station) covers every type and function. New to the
library? Start with [Examples and learning path](https://github.com/ewhinery8/train-station/blob/master/docs/examples.md): 20 runnable programs, each with
a PyTorch twin, in the order to learn them.

## Features and platforms

| Cargo feature | Default | Adds |
|---|---|---|
| `parallel` | yes | library-owned CPU helper threads |
| `io` | yes | save and load: tensor JSON and the safetensors-compatible binary format |
| `cuda` | no | GPU providers; the driver loads at run time, so no CUDA toolkit is needed to build |

The defaults cover CPU training and inference with save and load. Add the GPU, or pick features one
by one ([Cargo features](https://github.com/ewhinery8/train-station/blob/master/docs/getting-started.md#cargo-features) has more combinations):

```toml
train-station = { version = "0.4", features = ["cuda"] }  # the defaults plus the GPU
train-station = { version = "0.4", default-features = false, features = ["io"] }  # serial CPU, save and load
```

Features never change a result. Tested natively in CI on Linux x86-64 and ARM64, macOS ARM64 and
Windows x86-64; compiled for macOS x86-64. With no C dependencies, the Linux musl targets
(`--target x86_64-unknown-linux-musl`) build a fully static executable that needs no shared
libraries, not even glibc: copy it to any Linux machine or an empty container and run it.

## Project

**Roadmap.** Train Station is pre-1.0 and growing: upcoming releases add operations and dtype
coverage, new and faster CPU and GPU kernels, and broader functionality. The API may change between
minor releases; the [changelog](https://github.com/ewhinery8/train-station/blob/master/CHANGELOG.md) covers each migration.

**Issues and requests.** Found a bug, a missing operation or a slow path?
[Open an issue](https://github.com/ewhinery8/train-station/issues/new/choose) with the bug report
or feature request form. Report security issues privately ([SECURITY.md](https://github.com/ewhinery8/train-station/blob/master/SECURITY.md)).
Contributions are welcome: see [CONTRIBUTING.md](https://github.com/ewhinery8/train-station/blob/master/CONTRIBUTING.md).

## License

Dual-licensed under [Apache 2.0](https://github.com/ewhinery8/train-station/blob/master/LICENSE-APACHE)
or [MIT](https://github.com/ewhinery8/train-station/blob/master/LICENSE-MIT), at your option.

- Some math routines are Rust ports of permissively licensed C/C++ code (fdlibm, FreeBSD msun,
  musl, PyTorch, LLVM compiler-rt). No third-party code is linked; the notices ship in
  [THIRD-PARTY-NOTICES.md](https://github.com/ewhinery8/train-station/blob/master/crates/train-station/THIRD-PARTY-NOTICES.md).
- The unpublished validation and example crates compare against LibTorch and PyTorch, which each
  developer downloads under their own licenses. This repository does not redistribute them.
- PyTorch is a trademark of The Linux Foundation. Train Station is an independent project, not
  affiliated with or endorsed by the PyTorch project, Meta or The Linux Foundation.

---

<p align="center">
  <img src="https://raw.githubusercontent.com/ewhinery8/train-station/master/docs/assets/logo.png" width="40" alt=""><br>
  <sub>All downhill from here. Ideally.</sub>
</p>
