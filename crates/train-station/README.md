# Train Station

A high-performance Rust machine learning library for research: low-level control and simple composable primitives so people can build novel layers, architectures, training procedures, and systems.

Version 0.4 is a ground-up rewrite with no code or API carried over from 0.3; see the
[changelog](../../CHANGELOG.md) for migration notes.

## Quick start

```toml
[dependencies]
train-station = "0.4"
```

The import is `train_station`. See [features](#features) for the optional `io`
and `cuda` functionality.

No runtime setup is needed for CPU training. This example takes one gradient step
on a scalar weight; models and optimizer state remain application-owned.

```rust
use train_station::{Tensor, no_grad};

let inputs = Tensor::from_slice(&[1.0_f32, 2.0, 3.0])?;
let mut weight = Tensor::scalar(0.5_f32)?.requires_grad(true)?;
let prediction = inputs.mul(&weight)?;
let loss = prediction.add_scalar(-1.0_f32)?.square()?.mean()?;
loss.backward()?;
{
    let _guard = no_grad();
    let gradient = weight.grad().expect("backward published the weight gradient");
    weight.sub_(&gradient.mul_scalar(0.1_f32)?)?;
}
weight.zero_grad()?;
println!("loss before the update: {}", loss.item::<f32>()?);
# assert!((loss.item::<f32>()? - 1.0 / 6.0).abs() < 1e-6);
# assert!((weight.item::<f32>()? - 13.0 / 30.0).abs() < 1e-6);
# assert!(weight.grad().is_none());
# Ok::<(), train_station::TensorError>(())
```

Five rules govern this loop:

- Rust operators panic on errors; named operation methods return `Result`.
- Results may be deferred until observed, with automatic realization at the
  configured bounds. `backward`, `eval` and `item` observe pending work; see
  [the deferral contract](#scope).
- A leaf accumulates and keeps its gradient, including across an update, until
  `zero_grad` clears it. A consumed loss needs a new forward pass before another
  backward unless its history was explicitly retained.
- `Tensor` is `!Send + !Sync`. Use `Tensor::transfer` and `Transfer::receive` to
  cross threads; the [threads guide](../../docs/tutorials/runtime_and_performance/threads.md)
  shows loaders, `GradientWork` for worker-computed gradients and parallel inference.
- A tensor keeps the runtime that created it, including when it leaves an
  entered runtime scope.

## Configure

Constructors use the calling thread's default runtime, created on first use.
`default_runtime()` returns a handle to that owner (or the currently entered
owner). Configure it through live setters; library configuration uses no
environment variables. These limits are examples, not performance recommendations:

```rust
use train_station::{CpuExecutionOptions, DeferralPolicy, MemoryPolicy, default_runtime};

let runtime = default_runtime()?;
runtime.reconfigure_cpu_execution(&CpuExecutionOptions::new().with_max_workers(2))?;
let excess = runtime.set_memory_policy(MemoryPolicy::bounded(512 << 20, 64 << 20)?);
println!("bytes still above the backing limit: {excess}");
runtime.set_deferral_policy(DeferralPolicy::bounded(32, 8 << 20));

println!("memory policy: {:?}", runtime.memory_policy());
println!("pool charge: {:?}", runtime.memory_stats());
println!("deferral: {:?}", runtime.deferral_diagnostics());
println!("executor capacity: {}", runtime.cpu_executor().worker_capacity());
# Ok::<(), train_station::TensorError>(())
```

The worker ceiling includes the caller and can only narrow executor, process and
build limits; executor capacity is distinct from that client's ceiling. Memory
limits apply to the shared pool's backing charge, not process RSS. Lowering a
limit preserves live tensors; `set_memory_policy` returns the bytes still charged
above the new limit. The default has unbounded backing, a 64 MiB ready cache and
forward deferral bounds of 64 invocations or 16 MiB. Forks share live CPU, memory
and deferral policy changes.

Use a builder for a dedicated owner. `Runtime::enter` selects it for constructors
on the current thread until the closure returns or unwinds, restoring the prior
owner. Nested scopes restore in the same way. Existing tensors keep their owners;
mixing owners in an operation is an error. A tensor created inside the closure
remains usable outside it, and its operations still use its original runtime:

```rust
use train_station::{BuiltinCpuProvider, CpuExecutionOptions, Runtime, Tensor};

let runtime = Runtime::builder()
    .cpu_execution(CpuExecutionOptions::new().with_max_workers(2))
    .install(BuiltinCpuProvider)?
    .build()?;
let output = runtime.enter(|| Tensor::from_slice(&[1.0_f32, 2.0])?.mul_scalar(2.0))?;
assert_eq!(output.sum()?.item::<f32>()?, 6.0);
# Ok::<(), train_station::TensorError>(())
```

Dispatch tracing is off by default. Observe work inside a bounded trace to inspect
the kernel paths that actually ran:

```rust
use train_station::{Tensor, default_runtime};

let runtime = default_runtime()?;
runtime.clear_selected_paths();
runtime.with_dispatch_trace(8, || -> Result<(), train_station::TensorError> {
    let output = Tensor::scalar(2.0_f32)?.square()?;
    output.eval()?;
    Ok(())
})?;
assert!(!runtime.selected_paths().is_empty());
println!("selected paths: {:?}", runtime.selected_paths());
# Ok::<(), train_station::TensorError>(())
```

For an explicitly compiled `Executable`, `executable.explain(&[&input])?`
reports what `apply` would choose without executing tensor kernels. See
[ease versus speed](../../docs/tutorials/runtime_and_performance/ease_vs_speed.md)
and the [runtime configuration guide](../../docs/tutorials/basics/runtime_configuration.md)
for the controls. The [features table](#features) covers optional `io` and
`cuda` support.

## Package contents

Repository paths and development commands below are relative to the workspace
root. This package includes the core source, public tests, format specifications,
license texts and the [third-party notices](THIRD-PARTY-NOTICES.md) of the numerical
code it adapts.

## Scope

This package is a Tensor library: a zero-dependency core (`train_station`) with views, broadcasting, in-place `foo_` operations, GradTrack reverse-mode differentiation, and a CPU runtime with a provider catalog. It exports 17 built-in dtypes (`F32`, `F64`, `F16`, `BF16`, `Bool`, `I8` to `I128`, `U8` to `U128`, `C64`, `C128`). A shipped op is usable when one correct CPU fallback exists.

A result may be computed later than the call that created it, and no later than
its first observation. Errors depending on shapes, dtypes and devices are
returned by the call. Errors depending on tensor contents may be returned by a
later call that observes the value. By default, pending forward history is
realized above 64 invocations or 16 MiB; automatic realization retains content
failures for observation. `DeferralPolicy::bounded(invocations, bytes)` changes
those bounds. `immediate()` completes pure calls and reports content errors at
the call, giving up deferred fusion capture without changing values. `unbounded()`
retains history until observation, which can increase memory use and observation
latency. Raising the bound above 64 does not widen automatic fusion (at most 64
nodes); no speed benefit is claimed.
Backward keeps its internal 64-invocation/16 MiB cut under every forward policy.
In-place `foo_` methods follow the same timing contract and complete at the call
under `immediate()`. They may write their own storage when uniquely owned; the
underscore does not promise zero allocation.

Set the policy with `RuntimeBuilder::deferral_policy` or the live
`Runtime::set_deferral_policy`, including on `default_runtime()?`. Forks share
live changes. `Runtime::deferral_scope(policy)` overrides that runtime family on
the current thread until its guard drops; the newest live guard wins, even after
out-of-order drops. `Runtime::deferral_diagnostics()` reports forced realizations
and pending-history high waters. See the
[runtime configuration guide](../../docs/tutorials/basics/runtime_configuration.md#steps)
for presets and scope.

Named operation methods return `Result`. Rust operators panic at the caller with the `ErrorKind` and message. With unwinding enabled, CPU worker panics are rethrown on the calling thread. A downstream `panic = "abort"` profile aborts the process at a panic, including a worker panic.

## Features

| Feature | Default | Adds |
|---|---|---|
| `parallel` | Yes | Library-owned CPU helper threads; runtime `CpuThreading::CallerOnly` still forbids them for that client. |
| `io` | No | Persistence codecs and archive formats in `train_station::io`. |
| `cuda` | No | Providers, the runtime loader, PTX emitter and build-time `Artifact` in `train_station::cuda`. |
| `validation` | No | Unstable harness controls, outside the semver contract. |

Features are additive and never change a result. Cargo unifies enabled features
across dependencies; `io` and `cuda` do not imply each other. Disabling defaults
omits library helper startup and submission. The `io` and `cuda` modules are absent
when their features are off. Every feature keeps the crate free of third-party
crate dependencies. `cuda` builds without a toolkit and loads the driver and
NVRTC at run time when a native provider is constructed.

Choose one of these dependency lines:

```toml
train-station = "0.4"                                              # CPU training or inference
train-station = { version = "0.4", features = ["io"] }             # plus checkpoints
train-station = { version = "0.4", default-features = false }      # serial, no library helper threads
train-station = { version = "0.4", features = ["io", "cuda"] }     # plus the optional GPU path
```

Only this core package is published, including its optional io and CUDA
functionality. The examples, benchmark and validation harness (including
the native shim) stay unpublished. Their workspace dependencies use the core's
features as needed.

## Persistence (`io` feature)

Enable `io` on `train-station` to use
`train_station::io::{Archive, TensorIo, save_archive}`. The feature is off by default
and adds no crate dependencies. It supplies bounded typed JSON documents, indexed
binary archives, transactional loading, atomic file publication, an owned JSON
model and streaming SHA-256. Persistence restores data, never graphs or executables.
The wire formats are specified in [JSON v1](docs/json-v1.md) and
[binary v1](docs/binary-v1.md), both included in the package.

```toml
train-station = { version = "0.4", features = ["io"] }
```

## CUDA (`cuda` feature)

Enable `cuda` on `train-station` to use
`train_station::cuda::{CudaProvider, CudaFusedProvider, FusedOptions, Artifact}`
and the `fused_ptx` emitter. The feature is off by default; with it off, the module
is absent. It adds no crate dependencies and needs no driver, NVRTC or toolkit to
build, link or start, including when used by a build script for PTX artifacts.

Native execution supports x86-64 Linux GNU only (`x86_64-unknown-linux-gnu`,
including WSL2). Other core-supported targets compile the enabled API but return
`ErrorKind::Device` from provider construction. Native construction loads a CUDA
13-capable driver and a complete NVRTC 13.x runtime, including matching builtins,
at run time. Missing libraries or symbols return `ErrorKind::Device` with installation
guidance. Install the CPU provider first for shared operations and dtypes.

```toml
train-station = { version = "0.4", features = ["cuda"] }
```

```rust,no_run
# #[cfg(feature = "cuda")]
# {
use train_station::{BuiltinCpuProvider, Runtime, Tensor};
use train_station::cuda::CudaProvider;

let mut builder = Runtime::builder().install(BuiltinCpuProvider)?;
let provider = CudaProvider::try_new(0, "training")?;
let device = provider.install_device(&mut builder)?;
let runtime = builder.default_device(device).build()?;
runtime.enter(|| -> Result<(), train_station::TensorError> {
    let left = Tensor::ones(&[32, 64])?;
    let right = Tensor::full(&[64, 32], 0.25)?;
    let output = left.matmul(&right)?;
    output.eval()?;
    let host = output.to_device(runtime.cpu_device().unwrap())?;
    assert_eq!(host.to_vec::<f32>()?[0], 16.0);
    Ok(())
})?;
# }
# Ok::<(), train_station::TensorError>(())
```


The supported domain is F32 equal-shape contiguous Add/Mul and rank-2 strided
Matmul, with their documented VJPs; unsupported work never silently moves to CPU.
See the [CUDA guide](src/cuda/README.md) for domain limits, runtime library search,
completion and failure policy, artifact verification, startup policies and tested hardware.

## Dependencies

Every workspace crate, published or unpublished, has zero third-party crates. Normal, dev, build and target-specific dependencies may only use paths to workspace members; the Rust standard library is allowed. `Cargo.lock` contains only workspace packages and no registry or git sources.

System and driver libraries accessed through FFI, and the separate reference-oracle processes some tests start (the LibTorch C++ shim and the Python `safetensors` check), are outside this rule. The library starts no subprocesses; work such as SHA-256 is portable Rust.

## Distinctive ideas

Compared with typical libraries (PyTorch, JAX, and similar), Train Station is unusual in:

- **Iterator-first tensors.** Standard Rust iterators over tensors that yield zero-copy views (elements, dims, chunks, windows), stay on the GradTrack graph, and collect back into a tensor.
- **Copy-on-write views.** Transforms share storage; mutating a tensor that still has views clones the allocation instead of silently aliasing (the usual PyTorch / NumPy footgun).
- **Capacity-aware views.** View bounds are checked against the real allocation, including alignment or kernel padding, not only the logical shape.
- **Owner-local GradTrack.** Tensor and Runtime stay `!Send + !Sync`; explicit transfers carry values between thread owners.
- **SIMD-first allocation.** Buffers are sized and aligned for vector kernels from the start, with an explicit escape when an allocation must leave its creating thread.

Ordinary ops, broadcasting, optimizers, devices, and serialization are expected ML-library fare, not novel.

## Toolchain

The toolchain is pinned in `rust-toolchain.toml` at the workspace root; edition and MSRV are in the manifests. Formatting is `rustfmt.toml` (2024 style edition); lints are `clippy.toml` and `[workspace.lints]` in the root `Cargo.toml`.

## Build, hardware and numerics

### Verified target scope

Verification differs by target. A successful cross-target `cargo check` establishes
compilation, without native linking or execution.
The following limits apply to both the default `parallel` feature and
`--no-default-features`; `io` and `cuda` remain optional.

| Target triple / ABI | Verified scope for 0.4 |
|---|---|
| `x86_64-unknown-linux-gnu` / LP64 | CPU and `io` tests run on a WSL2 host. Scalar, SSE2 and AVX2 bodies run in the tests; AVX-512 bodies are opt-in and have not run on AVX-512 hardware. |
| `x86_64-pc-windows-msvc` / MSVC | Cross-compilation, including optional features. Native execution is unvalidated. |
| `aarch64-unknown-linux-gnu`, `aarch64-apple-darwin` / LP64 | Library/example cross-checks only. Native linking and execution are unvalidated; CPU bodies are scalar. |
| `x86_64-apple-darwin`, `x86_64-unknown-linux-musl`, `aarch64-unknown-linux-musl` | Native CPU/I/O execution is unvalidated. These are deployment candidates, not verified native targets. |
| CUDA on `x86_64-unknown-linux-gnu` | F32 Add/Mul/Matmul and resident-chain checks execute on one RTX 5080 Laptop (`sm_120`), driver 592.01, NVRTC 13.0.88. Other GPUs/drivers and physical peer links remain unvalidated. |

Same-process `Transfer` and `GradientWork` handoffs are implemented. Distributed
collectives and multi-rank training are outside 0.4. Neither the support ledger's
declarations nor these target checks certify benchmark performance.

Repository-relative links outside this package (tutorials, workspace profiles)
require the source checkout. The published package includes this quick start, the
API documentation in source, the CUDA guide and both format specifications;
the tutorial programs belong to the unpublished examples package.

**Build.** A stock `cargo build --release`, without CPU-targeting overrides,
keeps the compiler's deployment baseline. On x86-64 the core compiles its scalar,
SSE2, AVX2 and AVX-512 bodies and selects eligible bodies at run time; AVX-512
selection requires the opt-in below. These are architecture-gated bodies with
function-level `#[target_feature]`, not `cfg(target_feature)` alternatives that
remove weaker tiers in a native build. See the [ISA declarations and detection](src/ops/shared/simd.rs)
and [matrix-product bodies](src/ops/matmul/mod.rs). Inclusion does not promise
that the linker retains every unused body.

`RUSTFLAGS='-C target-cpu=native' cargo build --release` raises the minimum CPU
for the whole binary, including fallback code. It keeps the core's dispatch and
canonical result bits; a runtime feature mask cannot restore portability to
weaker CPUs. Use it only for a known deployment CPU. See Rust's
[`target-cpu` option](https://doc.rust-lang.org/rustc/codegen-options/index.html#target-cpu)
and [target-feature contract](https://doc.rust-lang.org/reference/attributes/codegen.html#the-target_feature-attribute).

Consumer applications own their Cargo profiles; dependency profiles are ignored.
For a release build, use the [workspace release settings](../../Cargo.toml):

```toml
[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 16

[profile.dev.package.train-station]
opt-level = 3
```

Put these in the application's workspace-root `Cargo.toml`.
Unoptimized numeric kernels can be far slower; this override optimizes the
library while leaving application code in the dev profile. The workspace bench
profile inherits the release profile. These are build recommendations,
not measured speedup claims; see [Cargo profiles](https://doc.rust-lang.org/cargo/reference/profiles.html).

**Hardware.** The performance baseline is x86-64 with AVX2 and FMA; FMA is
checked independently of AVX2. Weaker x86 CPUs use eligible SSE2/scalar paths.
AVX-512 is opt-in for 0.4 through `RuntimeBuilder::cpu_features`, for example
with `CpuFeatures::all()`; requests are intersected with detected hardware.
The default excludes AVX-512 because its bodies have not run on AVX-512 hardware.
See [`RuntimeBuilder::cpu_features` and catalog freezing](src/runtime/builder.rs).
AArch64 uses scalar bodies, with no NEON kernels, and is not an advertised
native execution target for 0.4. Cross-compilation checks do not establish native
link/run coverage; see [non-x86 feature detection](src/ops/shared/simd.rs).

**Numerics.** The built-in CPU policy is canonical `Numerics::STRICT`:
basic elementwise arithmetic rounds once per defined IEEE operation; separate
operations keep their intermediate roundings. Sums use one fixed blocked tree
in logical order (F32: 64 lanes, 1024-element blocks; F64: 32 lanes,
512-element blocks). Reassociation and cross-operation FMA are forbidden;
FMA occurs only inside declared numerical bodies, including contractions.
For the same input bits, shapes and attributes, canonical CPU results are
bitwise identical across ISA paths, team sizes and equivalent layouts,
including strided/offset views. This is configuration invariance, not a promise
of matching another library's reduction order or a device provider's numerics.
See the [canonical policy](src/operation/numerics.rs) and
[shared sum tree](src/ops/shared/canonical/mod.rs).

Each F32/F64 matrix-product output with more than one output column follows
one ascending-K FMA chain, starting at `+0.0`, without split-K. A product with
one output column (a dot product, a matrix-vector product) is instead the
shared sum tree over its K fused products: it runs on independent accumulators,
and its bits still depend on K alone. A lone product that underflows to `-0.0`
is therefore published as `+0.0` there. Empty contractions yield `+0.0`; padded
K terms are skipped. See the [policy](src/operation/numerics.rs), the
[matrix-product microkernels](src/ops/matmul/kernels/microkernel/mod.rs) and the
[one-column kernels](src/ops/matmul/column/mod.rs).
`Numerics::allow_contraction` and `allow_reassociation`, set through
`RuntimeBuilder::numerics`, are extension permissions; no relaxed built-in
kernel ships in 0.4. They do not enable approximate reciprocals or flush-to-zero.
See the [permission definitions](src/operation/numerics.rs) and
[builder seam](src/kernel/catalog/mod.rs).

**Floating-point environment.** The library never enables flush-to-zero (FTZ)
or denormals-are-zero (DAZ). Bit invariance assumes the default floating-point
control register on every participating thread, including application callers
and helpers; the library does not normalize a caller's changed environment.
See the [numerical permissions](src/operation/numerics.rs) and
[worker startup](src/runtime/executor/lifecycle.rs).
Subnormal-heavy inputs can be much slower than normal inputs on x86 hardware;
the library keeps FTZ and DAZ off so subnormal results follow IEEE 754.

**Threads.** With the default `parallel` feature, runtime capacity defaults to
the detected physical-core count (logical count when unknown), capped by the
process CPU quota or portable availability estimate, with at least one worker.
Team counts include the caller; helpers start lazily. Workers are unpinned by
default, have explicit 8 MiB stacks, and allow explicit affinity through
`CpuExecutionOptions`. See [default options and preferred worker count](src/runtime/hardware/profile.rs),
[executor capacity](src/runtime/executor/mod.rs) and
[worker startup](src/runtime/executor/lifecycle.rs).

Capacity is distinct from a kernel's team ceiling: analytical elementwise and
matrix-product seed schedules stop at four workers; packed matrix-product
tuning proposals stop at eight. Elementwise proposals may use larger admitted
worker classes. Work size, detected cores, client limits and admission can
reduce a team further. See [schedule ceilings](src/kernel/configuration/mod.rs),
[seed caps](src/kernel/configuration/access.rs) and
[matrix-product proposals](src/kernel/configuration/proposals_matmul.rs).
These limits are not measured optimal team sizes. For caller-only execution and serial builds, see [CPU threading](#cpu-threading).

Fork before first library use. A child forked after helpers start inherits
executor state without those helper threads; submitting a team can wait
forever. Use `CpuThreading::CallerOnly` in that child, as specified by the
[`CpuExecutor` fork contract](src/runtime/executor/mod.rs).

## CPU threading

`CpuThreading` on `CpuExecutionOptions` chooses whether one CPU client may use library helpers. `with_threading(CpuThreading::HelpersAllowed)` is the default and only grants permission. `with_threading(CpuThreading::CallerOnly)` runs that client's numeric work and preparation on the calling thread: it registers for admission and starts or submits no library helper, even when `max_workers` is greater than one (the effective team is one) and even when another dependency enables helpers. A required CPU placement the caller cannot satisfy is rejected. It is not applied by repinning the caller or by handing the work to a worker.

`CpuPreparation` on `CpuExecutionOptions` is a separate, narrow-only permission for prepared operand representations (the padded or packed copy a fused region shares between consumers). `with_preparation(CpuPreparation::Disabled)` makes fused-region compilation decline those representations, so every consumer reads its operands directly; the default `Allowed` changes nothing. It never grants helpers or a larger team: `CpuThreading::CallerOnly`, `max_workers` and capacity bound preparation exactly as they bound compute. Panel packing inside a matmul kernel is compute and follows the compute policy. The setting is set when the client registers and can be changed live (below).

`TuningPolicy::with_trial_workers(Some(n))` is an optional, narrow-only ceiling on the team of a tuning trial; `None` (the default) inherits the client's limit. The client limit, `CpuThreading::CallerOnly` and capacity still bound it, and zero clamps to one worker like `with_max_workers(0)`. Schedules above it are not candidates; when the analytical schedule itself is above it no trial can time the baseline, so the call stays analytical and the decline is counted as `NoCandidates`. It is set at `RuntimeBuilder::tuning` and can be changed live (below).

A registered client changes live with `CpuExecutor::reconfigure_client(client, &options)` and a runtime's own with `Runtime::reconfigure_cpu_execution(&options)`; `Runtime::set_trial_workers(ceiling)` does the same for the trial ceiling (and drops that owner's tuning records, since a key declined under the old ceiling must be reconsidered; a fork copies the ceiling and then keeps its own). They apply `max_workers`, `threading` and `preparation` with registration's validation; `affinity` and `allowed_cpus` must equal the registered ones, the home client follows the executor's options, and a catalog whose provider needs library helpers refuses `CallerOnly`. They return a catalog error inside an execution scope, like `set_capacity`, and change nothing on any error. Grants already issued keep their teams; the next admission and plan use the new settings. Cached plans compiled under another worker limit or preparation permission are not reused (the plan cache retires them on the client's preparation epoch); a held `Executable` keeps its artifact.

The default Cargo feature `parallel` compiles library helper startup and submission. `--no-default-features`, or a dependency that sets `default-features = false` and does not enable `parallel`, omits that machinery and runs serially. Cargo unifies enabled features, so another crate can turn `parallel` back on; `CallerOnly` still forbids helpers for that client. This is not `no_std`. `Tensor` stays `!Send`. Pool accounting and admission stay safe for threads the application creates itself. Threads owned by an external driver are a separate deployment constraint.

A provider that cannot run without library helpers implements `Provider::requires_library_helpers` and is rejected at `RuntimeBuilder::install` when the client is caller-only or the build has no helpers. The built-in CPU provider does not require helpers.

Cross builds use the deployment target. This crate does not force native flags
on consumers; see [build, hardware and numerics](#build-hardware-and-numerics).

## Stateless training operations

F32 CPU tensors provide `layer_norm` / `layer_norm_eps`, `rms_norm` /
`rms_norm_eps`, `cross_entropy` / `cross_entropy_with`, and
`scaled_dot_product_attention` / `scaled_dot_product_attention_with`, alongside
`softmax` and `log_softmax`. Optional affine tensors remain user-owned; explicit
options are `CrossEntropyOptions`, `LossReduction` and `AttentionOptions`.
Attention supports Boolean/additive masks and differentiable float masks,
causal attention or an explicit mask, and bounded tile recomputation without
materializing a score matrix. These are Tensor operations with seeded VJPs;
models, parameters and training state remain application-owned.

`MultiHeadAttention` composes those operations over user-owned weights: packed
(`InProjection::Packed`, one `[3E, E]` weight) or separate projections, an
output `Projection`, an attention mask, a Boolean key mask whose true elements
mark real keys (the reverse of `torch.nn.MultiheadAttention`), the causal flag
and a key/value head count for grouped-query and multi-query attention.
`self_attention`, `cross_attention` and `forward` take batch-first `[B, L, E]`
or unbatched `[L, E]` operands. For inference, `KeyValueCache` holds the keys
and values of the decoded positions in preallocated buffers: `decode_step`
projects only the new tokens and appends in place, and `memory_cache` with
`cross_step` projects a cross-attention memory once.

## Source organization

The root is a virtual Cargo workspace. The zero-dependency core package is this directory, with package name
`train-station` and library name `train_station`. Cargo commands run at the root without `-p`
select only this core member. Shared profiles, lints, lockfile and toolchain live at the root.
Run development commands from the repository root.

Each core subsystem has a module under `src/`, and each named operation has a module under
`src/ops/` holding its CPU kernels and VJP. Small cohesive modules are single files.

## Tests

Integration tests are separate Cargo targets under `tests/`; each target is a file `tests/<name>.rs` or a directory `tests/<name>/main.rs` and keeps its name. Run commands from the workspace root and select the package, the target kind and the target:

```text
cargo test --profile examples-test -p train-station --lib -- <module::path> --test-threads=1
cargo test --profile examples-test -p train-station --test <target> -- --test-threads=1
cargo test --profile examples-test -p train-station --test <target> -- --exact <test_name>
cargo test --profile examples-test -p train-station --test <target> -- --list
```

`examples-test` (root `Cargo.toml`) is release optimization without the per-executable LTO link;
plain `cargo test` runs the same tests unoptimized. Run whole suites with `--test-threads=1`: tests
that force a helper-team size need the process-wide worker budget to themselves.

Library unit tests live beside their module in a sibling `*_tests` or `tests` module and are selected by path (`--lib -- ops::sum::`). Test ids in the directory targets carry the child module as a prefix (`half_dtypes` reports `equality::...`, `division::...`). A filter that matches nothing runs zero tests and passes, so read the `--list` count before trusting a result.

| Area | `--test` targets |
|---|---|
| Construction and random sources | `construction`, `construction_ranges`, `ready_constructors`, `arange`, `linspace`, `randint`, `randperm`, `uniform`, `normal` |
| Views, observation and indexing | `views`, `view_guards`, `observation`, `indexing`, `joins`, `masking`, `masked_fill`, `where_cond`, `scan_extreme_mask` |
| Lifecycle, mutation and ownership | `mutation_lifecycle`, `underscore_lifecycle`, `snapshot_update`, `gradient_lifecycle`, `ownership_admission`, `operator_forms` |
| Gradients | `requested_differentiation`, `acceptance_seed`, `cast_gradient`, `f64_empty_gradient`, `inplace_fmod_gradient` |
| Dtype registration | `promotion_registration`, `integer_dtypes`, `content_total_declarations`, `extension_ladder` |
| Half dtypes | `half_dtypes`, `half_execution`, `half_integer_promotion`, `half_add_sub_mul`, `half_div`, `half_div_floor`, `half_div_floor_extents`, `half_div_trunc`, `half_fmod`, `half_remainder`, `half_remainder_extents`, `cast_f16_source`, `cast_bf16_source` |
| Complex dtypes | `complex_add_sub_mul`, `complex_add_sub_mul_vjp`, `cast_c64_source`, `cast_c128_source`, `unary_complex`, `unary_complex_inverse_hyper`, `unary_complex_root_trig`, `unary_complex_sigmoid_silu` |
| Integer arithmetic | `integer_arithmetic`, `integer_division_bitwise`, `integer_div_floor`, `integer_fmod`, `integer_remainder_destination`, `integer_div_destination`, `integer_div_trunc_destination`, `integer_fmod_destination`, `integer_inplace_destination`, `integer_reductions`, `bitwise_shift` |
| Float quotients and in-place | `float_quotient`, `float_div_floor`, `float_div_trunc`, `float_fmod`, `float_remainder`, `float_pair_ops`, `float_pow`, `inplace_float_destination`, `inplace_div_destination`, `inplace_div_floor_destination`, `inplace_div_trunc_destination`, `inplace_fmod_destination`, `inplace_remainder_destination` |
| Comparison and logical | `compare_ops`, `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `logical_class`, `all_bool`, `any_bool`, `maximum`, `minimum`, `extrema_overloads` |
| Unary math | `abs_neg_sign_wide`, `exp_family_wide`, `log_family_wide`, `unary_sign_exp_log`, `unary_root_trig`, `unary_root_trig_wide`, `unary_inverse_hyper`, `unary_inverse_hyper_wide`, `unary_erf_sigmoid_relu`, `unary_erf_sigmoid_relu_wide`, `unary_gelu_leaky_clamp`, `unary_gelu_leaky_clamp_wide`, `unary_int_wide`, `unary_cross_family`, `clamp`, `unary_clamp_exact_scalar`, `unary_clamp_integer`, `unary_clamp_one_sided`, `unary_clamp_wide`, `unary_clamp_wide_bound` |
| Reductions, linear algebra and training ops | `sum_product`, `mean`, `var`, `std_dev`, `matmul_demand`, `matmul_nan`, `bmm`, `linear`, `conv1d`, `conv2d`, `norm_softmax_family`, `layer_norm`, `rms_norm`, `cross_entropy`, `scaled_dot_product_attention` |
| Runtime, planning and providers | `deferral_policy`, `device_submission`, `operation_kernel`, `kernel_partition`, `compile_bounds`, `compile_declines`, `provider_configuration`, `memory_recipes` |
| Native code emission | `native_emitter`, `native_fallback`, `native_layouts`, `native_lifetime`, `native_numerics` (shared helpers in `tests/native_support/`) |
| Feature boundaries | `io_feature`, `cuda_feature`, `layering` |
| Persistence (`--features io`) | `json`, `json_codec`, `json_io`, `json_metadata`, `json_schema`, `binary_format`, `binary_grammar`, `binary_profile`, `binary_io`, `binary_io_faults`, `binary_io_files`, `binary_io_limits`, `binary_oracle`, `bridge`, `adversarial`, `accounting`, `accounting_binary`, `sha256` |
| CUDA device (`--features cuda`) | `device`, `mul`, `fused`, `fused_graph`, `fused_tails`, `fused_training`, `aot`, `peer` |

Persistence and CUDA targets compile to empty targets unless their feature is enabled. The CUDA
targets need a CUDA device and runtime libraries; see the [CUDA guide](src/cuda/README.md).
`binary_oracle` also runs the upstream Python `safetensors` check described in
[binary v1](docs/binary-v1.md). Doctests run with `--doc`.

Targets whose cases depend on the `parallel` feature: `construction`, `joins`, `masking`,
`scan_extreme_mask`, the random sources `randint`, `randperm`, `uniform` and `normal`, the
integer and float quotient targets `integer_division_bitwise`, `integer_div_floor`,
`integer_fmod`, `integer_fmod_destination`, `float_fmod` and `inplace_fmod_gradient`, the
complex targets `complex_add_sub_mul` and `complex_add_sub_mul_vjp`, `unary_inverse_hyper_wide`,
`matmul_nan`, `linear`, `conv1d`, `conv2d`, `memory_recipes`, `compile_declines` and
`provider_configuration`. With the default feature they also cover helper teams; without it the
team cases are skipped, and `compile_declines` adds a serial-only case. Run them with
`--no-default-features` too, for example:

```text
cargo test --profile examples-test -p train-station --no-default-features --test provider_configuration -- --test-threads=1
```

The LibTorch oracle comparisons live in the companion package `train-station-validation`, not in these targets.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT)
at your option. Some numerical routines adapt permissively licensed upstream code (fdlibm, FreeBSD
msun, musl, PyTorch c10/ATen and LLVM compiler-rt); their notices are retained in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
