# <img src="assets/icons/tensor.png" height="44" align="absmiddle" alt=""> Getting started

Add the library, pick its Cargo features, then learn Tensors, iteration, gradients and runtime
configuration. The last section maps PyTorch habits to Train Station code.

**At a glance**

| Topic | Key idea | Example program |
|---|---|---|
| [Install](#install) | `train-station = "0.4"`, import `train_station` | n/a |
| [Cargo features](#cargo-features) | `parallel` and `io` (default), `cuda`; none changes a result | `cargo_features` |
| [Tensors](#tensors) | Immutable values, zero-copy views, explicit casts, devices and random keys | `tensors` |
| [Iteration](#iteration) | `iter`, `iter_axis`, `collect_tensor`: zero-copy and differentiable | `iteration` |
| [Gradients](#gradients) | Leaves, `backward`, update under `no_grad`, higher order | `gradients` |
| [Runtime configuration](#runtime-configuration) | Nothing is required; threads and memory pool are opt-in limits | `runtime_configuration` |
| [Coming from PyTorch](#coming-from-pytorch) | API mapping table and the behaviours that differ | `from_pytorch` |

Every example runs with `cargo run --release -p train-station-examples --bin <name>`, takes
`--output DIRECTORY`, writes `summary.txt` and exits non-zero if any stated property fails. Each
has a PyTorch twin under `crates/train-station-examples/pytorch/` with the same steps and prints.

## Install

```toml
[dependencies]
train-station = "0.4"
```

The defaults cover CPU training and inference with save and load. Change features only to add the
GPU or to leave something out:

| You want | Dependency line |
|---|---|
| CPU training and inference, save and load (the defaults) | `train-station = "0.4"` |
| plus the GPU path | `train-station = { version = "0.4", features = ["cuda"] }` |
| no persistence code | `train-station = { version = "0.4", default-features = false, features = ["parallel"] }` |
| serial (no library helper threads), keep save and load | `train-station = { version = "0.4", default-features = false, features = ["io"] }` |
| the smallest build: serial, no persistence | `train-station = { version = "0.4", default-features = false }` |

Numeric kernels are slow unoptimized, so optimize the library even in debug builds. In your
workspace `Cargo.toml`:

```toml
[profile.release]
lto = "thin"

[profile.dev.package.train-station]
opt-level = 3
```

`RUSTFLAGS="-C target-cpu=native"` raises the minimum CPU of the whole binary; use it only for a
known deployment CPU. It never changes result bits.

**Imports.** Everyday names come from the crate root: `Tensor`, the dtypes, `TensorError`,
`Runtime`, `no_grad` and the option types that `Tensor` methods take. Everything else is in its
domain module: `runtime` (threads, deferral, tuning, devices), `memory`, `plan` (`Fusion`,
`Executable`), `gradtrack`, `ops`, `operation` and `kernel` (custom operations and kernels),
`dtype`, `tensor`, `io` and `cuda`.

```rust
use train_station::{Tensor, TensorError, no_grad};
use train_station::runtime::CpuExecutionOptions;
use train_station::plan::Fusion;
```

## Cargo features

| Feature | Default | Turns on |
|---|---|---|
| `parallel` | yes | Library-owned CPU helper threads (`runtime::CpuThreading::CallerOnly` still forbids them per client) |
| `io` | yes | Save and load in `train_station::io`: tensor JSON and the safetensors-compatible binary format |
| `cuda` | no | Providers, loader and PTX emitter in `train_station::cuda` ([CUDA](cuda.md)) |

To pick features one by one, turn the defaults off and list what you want:

```toml
[dependencies]
train-station = { version = "0.4", default-features = false, features = [
    "parallel", # library-owned CPU helper threads
    "io",       # save and load
    "cuda",     # GPU providers; the CUDA driver loads at run time
] }
```

A library that builds on Train Station can pass the choice on to its own users, so the GPU path
compiles only for those who ask for it:

```toml
[dependencies]
train-station = { version = "0.4", default-features = false, features = ["io"] }

[features]
default = ["parallel"]
parallel = ["train-station/parallel"]
gpu = ["train-station/cuda"]
```

```rust,ignore
use train_station::{BuiltinCpuProvider, Runtime, TensorError};

/// GPU 0 when this crate is built with `gpu`; the CPU otherwise.
fn runtime() -> Result<Runtime, TensorError> {
    let mut builder = Runtime::builder().install(BuiltinCpuProvider)?;
    #[cfg(feature = "gpu")]
    {
        // `train_station::cuda` exists only in builds with the `cuda` feature.
        let provider = train_station::cuda::CudaProvider::try_new(0, "training")?;
        let device = provider.install_device(&mut builder)?;
        builder = builder.default_device(device);
    }
    builder.build()
}
```

A feature decides what is compiled. To limit threads for one runtime without rebuilding, use
`runtime::CpuExecutionOptions` instead ([Runtime configuration](#runtime-configuration)).

- Features are additive and **never change a result**: one seeded `[256, 256]` matmul gives the
  same bit checksum (`ed4dfef94d5eba26`) with and without `parallel`, with `cuda`, and under
  `-C target-cpu=native`.
- `io` and `cuda` do not imply each other; their modules do not exist when the feature is off.
- `cuda` builds without a toolkit; the driver and NVRTC load at run time, and a missing driver is
  an error, not a crash.
- Cargo unifies features: if any crate in the build enables `parallel`, it is on for all.
- `validation` is an internal harness switch outside the semver contract. Do not enable it.
- `RUSTFLAGS="-C target-cpu=native"` raises the minimum CPU for the whole binary. Use it only for a
  known deployment CPU; the result bits do not change.

**Example:** `cargo_features` reports compiled features, helper limits, the invariant checksum,
an `io` round trip, a CUDA probe and build-time versus detected CPU features. Run:
`cargo run --release -p train-station-examples --bin cargo_features` (add
`--no-default-features` or `--features cuda` to compare) ·
[Rust](../crates/train-station-examples/src/bin/basics/cargo_features.rs) ·
[PyTorch](../crates/train-station-examples/pytorch/basics/cargo_features.py)

## Tensors

- **Create:** `Tensor::scalar`, `from_slice`, `from_iter(values, &shape)`, `arange`, `linspace`,
  `zeros`, `ones`, `full`. `zeros`, `ones`, `full` and `linspace` give F32; the others take
  the element type of their values. An unsuffixed float literal is `f64` in Rust, so
  `from_slice(&[1.0, 2.0])` and `scalar(2.0)` are F64: write `1.0f32` for F32. An integer slice
  gives an integer dtype. `shape()`, `rank()`, `numel()` and `dtype()` are free.
- **Views share data; updates do not write through.** `transpose`, `select`, `narrow`, `reshape`
  read the same storage. An in-place method such as `view.add_scalar_(100.0)` rebinds only that
  handle, so the base is unchanged. A Tensor value is an immutable snapshot.
- **Broadcasting** aligns from the last axis and stretches size-1 axes. A mismatch (`[2,3] + [2]`)
  is an `Err` of kind `Shape` naming both shapes.
- **Reductions:** `sum()`, `sum_dims(&ReduceOptions::new(axes, keepdim))`, `mean_dims`.
  `logsumexp_dim` stays finite where `log(sum(exp))` overflows.
- **Indexing:** `index` (`IndexSpec`), `index_select`, `gather`, comparisons such as `gt` give a
  Bool mask, `masked_select`, `argmax` (returns I64).
- **Casts are explicit.** `cast(&F64_DTYPE)` stays differentiable. F32 to I64 is exact by default:
  `2.9` is refused; `cast_with` picks another `CastMode` such as `Truncate`.
- **Devices are explicit.** `to_device(&device)`; nothing moves implicitly.
- **Random values take a key.** The same key gives the same bits. `GeneratorState::take(&shape)`
  returns the key for one draw and moves past it, so the next draw gets fresh values.
- **Deferred execution.** Work may run later than the call. `to_vec`, `item` and `eval` realize it;
  content errors (such as an inexact cast) appear there, while shape, dtype and device errors
  appear at the call.

```rust
let mut generator = GeneratorState::new(42);
let weight = Tensor::normal(&[2, 3], generator.take(&[2, 3])?, Distribution::normal(0.0, 0.1))?;
let noise = Tensor::uniform(&[2, 3], generator.take(&[2, 3])?, Distribution::uniform(0.0, 1.0))?;
```

**Example:** `tensors` covers creation, views, broadcasting, reductions, indexing, casts, devices,
random keys and the errors a mistake produces. Run:
`cargo run --release -p train-station-examples --bin tensors` ·
[Rust](../crates/train-station-examples/src/bin/basics/tensors.rs) ·
[PyTorch](../crates/train-station-examples/pytorch/basics/tensors.py)

## Iteration

- `iter()` yields rank-0 views in row-major order (`ExactSizeIterator`, `DoubleEndedIterator`).
- `iter_axis(axis)` yields one lower-rank view per position: samples on axis 0, time steps on
  axis 1. Negative axes wrap.
- `collect_tensor(axis)` (trait `TensorIteratorExt`) stacks items on a new axis, like
  `Tensor::stack`; the first `Err` item ends it.
- Items copy no storage and never force evaluation. With a tracked source they still
  differentiate, at `O(N + M)` cost for `N` items over `M` elements.
- An empty Tensor yields nothing; a rank-0 Tensor yields itself once; `iter_axis` on rank 0 is an
  `Index` error; collecting no items is a `Shape` error.

```rust
let mut state = Tensor::zeros(&[2, 1])?;
let mut states = Vec::new();
for input in sequence.iter_axis(1)? {   // sequence: [batch 2, time 4, features 1]
    state = state.mul_scalar(0.5f32)?.add(&input.mul_scalar(0.5f32)?)?;
    states.push(state.clone());
}
let trace = states.into_iter().collect_tensor(1)?;  // [2, 4, 1]
```

**Example:** `iteration` shows per-sample and per-timestep loops, zero-copy addresses, a tracked
loop's gradient and the edge rules. Run:
`cargo run --release -p train-station-examples --bin iteration` ·
[Rust](../crates/train-station-examples/src/bin/basics/iteration.rs) ·
[PyTorch](../crates/train-station-examples/pytorch/basics/iteration.py)

## Gradients

| Need | Use |
|---|---|
| A trainable leaf | `x.requires_grad(true)?` |
| Gradients | `loss.backward()?`, then `x.grad()`; a second backward adds, `zero_grad()` clears to `None` |
| Differentiate one loss twice | `backward_with(BackwardOptions::new().with_retain(true))`; otherwise history is consumed |
| Keep an intermediate's gradient | `retain_grad()` |
| A constant from a tracked value | `x.detach()`; `x.detach().requires_grad(true)` is a new leaf |
| Update a parameter | Inside `let _guard = no_grad();` (updating a recording leaf is an error) |
| Higher order | `Tensor::gradients(&[&y], &[&x], GradientOptions::new().with_create_graph(true))` |
| Inference | `no_grad()` records nothing; `enable_grad()` nests inside it |

- `x.clone()` is another handle on the same leaf: its gradient lands on `x`.
- `no_grad` is not an eval mode. It changes what is recorded, never what an operation computes;
  layers that differ at inference take an explicit `Mode` ([Models](training.md#models)).
- Recording costs memory: six `[128, 128]` tanh layers keep 786432 live bytes with recording on and
  65536 under `no_grad`.

```rust
let mut weight = Tensor::from_slice(&[1.0f32, -2.0])?.requires_grad(true)?;
weight.square()?.sum()?.backward()?;
let step = weight.grad().expect("published").mul_scalar(0.1f32)?;
{
    let _guard = no_grad();
    weight.sub_(&step)?;   // [0.8, -1.6]; the handle stays a leaf
}
weight.zero_grad()?;
```

**Example:** `gradients` runs training (accumulate, consume, detach, update, second derivative)
and inference (`no_grad` versus `detach`, recorded bytes, nesting) side by side. Run:
`cargo run --release -p train-station-examples --bin gradients` ·
[Rust](../crates/train-station-examples/src/bin/basics/gradients.rs) ·
[PyTorch](../crates/train-station-examples/pytorch/basics/gradients.py)

## Runtime configuration

Nothing is required: constructors use the calling thread's default runtime. Defaults: unbounded
memory with a 64 MiB ready cache and adaptive retention, helper threads allowed, forward deferral
of 64 calls or 16 MiB. Configuration is ordinary builder and option types; the library reads no
environment variable (only the `cuda` loader reads its search paths, see [CUDA](cuda.md)).

| PyTorch habit | Train Station |
|---|---|
| `torch.set_num_threads(n)` | `runtime::CpuExecutionOptions::new().with_max_workers(n)`; the count includes the calling thread |
| Run on the calling thread only | `with_threading(runtime::CpuThreading::CallerOnly)` |
| Narrow threads while running | `runtime.reconfigure_cpu_execution(&options)` (narrows, never widens) |
| Caching allocator limits | `memory::MemoryPolicy::bounded(backing_bytes, ready_bytes)`; the cap is hard (`ErrorKind::Allocation`) |
| `torch.cuda.empty_cache()` | `runtime.trim_memory()`, at an idle boundary, never inside a training loop |
| `memory_allocated()` | `runtime.memory_stats()` (`backing_charge`, `cached_charge`); pool accounting, not RSS |
| No equivalent | `runtime::DeferralPolicy` (`bounded`, `immediate`, `unbounded`): when work runs, never its value |

- An executor's *capacity* is what it can start; a client's *limit* is what that client may use.
  Several runtimes can share one `runtime::CpuExecutor` as one CPU budget.
- Size a bounded memory policy for forward saves, gradients and scratch, not only parameters.
- Every default is documented on `Runtime` and `RuntimeBuilder` in the
  [API reference](https://docs.rs/train-station); CPU threading is in
  [Performance](performance.md#cpu-threading), with threads of your own and compiled functions.

**Example:** `runtime_configuration` trains with no configuration, then shares a two-worker
budget, trims and caps the memory pool, and counts deferred realizations. Run:
`cargo run --release -p train-station-examples --bin runtime_configuration` ·
[Rust](../crates/train-station-examples/src/bin/basics/runtime_configuration.rs) ·
[PyTorch](../crates/train-station-examples/pytorch/basics/runtime_configuration.py)

## Coming from PyTorch

| PyTorch | Train Station |
|---|---|
| `torch.tensor([1., 2.])` | `Tensor::from_slice(&[1.0f32, 2.0])?` |
| `torch.zeros(2, 3)` / `ones` / `full` | `Tensor::zeros(&[2, 3])?` / `ones` / `Tensor::full(&shape, v)?` |
| `torch.arange(0, 5)` / `linspace(0, 1, 5)` | `Tensor::arange(0i64, 5, 1)?` / `Tensor::linspace(0.0, 1.0, 5)?` |
| `torch.manual_seed(0)`; `randn(2, 3)` | No global seed: `let mut generator = GeneratorState::new(0);` then `Tensor::normal(&[2, 3], generator.take(&[2, 3])?, Distribution::normal(0.0, 1.0))?` |
| `rand` / `randint` / `randperm` | `Tensor::uniform(.., Distribution::uniform(0.0, 1.0))` / `Tensor::randint` / `Tensor::randperm(n, key)` |
| `x.reshape` / `permute` / `transpose` | `x.reshape(&[..])?` / `x.permute(&[..])?` / `x.transpose(0, 1)?` |
| `x.unsqueeze(1)` / `x.flatten(1)` | `x.unsqueeze(1)?` / `x.flatten(1, -1)?` |
| `x[1]` / `narrow` / `index_select` | `x.select(0, 1)?` / `x.narrow(1, 1, 2)?` / `x.index_select(0, &idx)?` |
| `torch.gather` / `torch.where(m, a, b)` | `x.gather(1, &idx)?` / `a.where_cond(&m, &b)?` |
| `torch.cat` / `torch.stack` | `Tensor::concatenate(&[&a, &b], 0)?` / `Tensor::stack(&[&a, &b], 0)?` |
| `x.sum(dim, keepdim)` / `x.argmax(1)` | `x.sum_dim(dim, keepdim)?` / `x.argmax(Some(1), false)?` |
| `x @ y` / `F.linear(x, w, b)` | `x.matmul(&y)?` / `x.linear(&w, Some(&b))?` |
| `F.softmax(x, 1)` / `F.cross_entropy(logits, y)` | `x.softmax(1)?` / `logits.cross_entropy(&y)?` |
| `x.double()` / `x.long()` | `x.cast(&F64_DTYPE)?` / `x.cast_with(&I64_DTYPE, options)?` (exact by default) |
| `x.item()` / `x.tolist()` | `x.item::<f32>()?` / `x.to_vec::<f32>()?` |
| `x.requires_grad_()` / `x.grad` | `x = x.requires_grad(true)?` / `x.grad()` |
| `with torch.no_grad():` | `let _guard = no_grad();` |
| `torch.autograd.grad` | `Tensor::gradients(&[&y], &[&x], options)?` |
| `y.add_(x)` / `y + x` | `y.add_(&x)?` / `y.add(&x)?` (`&y + &x` panics on error) |
| `x.to("cuda")` | `x.to_device(&device)?` |
| `torch.compile(fn)` | `plan::Fusion::builder` plus `runtime.compile` ([Performance](performance.md)) |
| `nn.Linear`, `F.mse_loss`, `optim.SGD`, ... | Same names in `train_station_examples` ([Training](training.md)) |
| `torch.save` / `torch.load`, `state_dict` | `x.save(p)` / `Tensor::load(p)`, `io::save_named` / `io::load_named`, `save_model` / `load_model` ([Saving and loading](training.md#saving-and-loading)) |

Behaviours that differ:

- An in-place update on a view never writes through to the base.
- Methods return `Result`; operators (`+`, `+=`) panic with the same message. Prefer methods
  where input can be bad.
- `backward` consumes the graph by default, and a clone is the same leaf.
- A float-to-integer cast refuses an inexact value unless you choose a `CastMode`.
- `Tensor` is `!Send`: a thread owns its Tensors. `tensor.transfer()` makes a `Transfer` that
  crosses threads; `receive()` turns it back into a Tensor.
- The core has no `nn.Module`, optimizer or DataLoader. Models, losses and optimizers are
  application code; the example package provides them with PyTorch names.
- Files hold values only, never Python objects or code.

**Example:** `from_pytorch` prints each PyTorch idiom next to the working Train Station code and its
result, from creation to `state_dict`. Run:
`cargo run --release -p train-station-examples --bin from_pytorch` ·
[Rust](../crates/train-station-examples/src/bin/basics/from_pytorch.rs) ·
[PyTorch](../crates/train-station-examples/pytorch/basics/from_pytorch.py)
