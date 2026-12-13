# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- 

### Changed
- 

### Fixed
- 

### Performance
- 

### Breaking changes
- 

### Documentation
- 

### Maintenance
- 

### Security
- 

## [0.4.0] - 2026-12-13

A ground-up rewrite. No 0.3 code or API carries over: applications port to the new Tensor API.

### Highlights

- **Zero dependencies.** Every workspace crate uses only the standard library and workspace paths.
- **PyTorch-style API.** Tensors, broadcasting, views, in-place `foo_` methods and reverse-mode
  autodiff (`backward`, `grad`, `no_grad`).
- **17 dtypes.** `F32`, `F64`, `F16`, `BF16`, `Bool`, `I8`–`I128`, `U8`–`U128`, `C64`, `C128`.
- **Core for core with PyTorch.** On the same 4 cores, 1.1× PyTorch's speed on average over 15
  typical workloads (BERT-base, GPT-2, ResNet, ImageNet, SAC/TD3 shapes), up to 2.0×; kernel
  teams grow with the work. `speed_comparison` reproduces it
  ([Performance](docs/performance.md#results)).
- **Fast, reproducible CPU runtime.** SIMD kernels selected at run time, deferred execution with
  fusion, memory pools and compiled functions; math kernels return the same bits on every SIMD
  level.
- **Validated against LibTorch 2.14.** The [support ledger](docs/support-ledger/README.md) records
  every supported operation and dtype; [Validation](docs/validation.md) shows how to run the
  comparison yourself.
- **Cargo features.** `parallel` and `io` (save and load) are on by default; `cuda` (GPU providers;
  the driver loads at run time, so no CUDA toolkit is needed to build) is opt-in.
- **Persistence keeps `requires_grad`**, as `torch.save`/`torch.load` do: saved parameters load as
  fresh trainable leaves; `LoadContext::with_restore_requires_grad(false)` loads plain data.
- **One-call persistence.** `tensor.save(path)` / `Tensor::load(path)`, `save_json` / `load_json`
  and `io::save_named` / `io::load_named` (a model's parameters by name; loading returns a
  `BTreeMap`) use the defaults and the calling thread's runtime; the `_with` forms take options.
  `LoadContext` is the one place for read limits (`Archive::open_file(path)` /
  `open_file_with(path, &context)`).
- **Operators or methods.** `&a + &b`, `&x * 0.5`, `0.5 * &x` and `a += &b` call the method of
  the same name, so both forms are deferred and fused; operators panic with the error at the caller.
- **Readable output.** Tensors print as `tensor([[1.0, 2.0], [3.0, 4.0]], dtype=f32)`, and errors
  as `shape error: ...`, naming devices and dtypes briefly.
- **Explicit random keys.** No global seed: `GeneratorState::take(&shape)` hands each draw its own
  key, with `Distribution::uniform(low, high)` and `Distribution::normal(mean, std)`.
- **20 example programs**, each with a PyTorch twin, from tensor basics to PPO, SAC and TD3.

### Breaking changes

- 0.4 replaces the 0.3 crate; no 0.3 API is carried forward.
- The crate no longer has the `optimizers` and `serialization` modules: models, losses and
  optimizers are application code, which the example package provides with PyTorch names
  ([Training](docs/training.md)); persistence is `train_station::io`.
- The crate root re-exports the everyday types (`Tensor`, dtypes, errors, `Runtime`, gradient
  mode, `Tensor` method options); everything else is at its domain module path (`runtime`, `plan`,
  `ops`, `kernel`, `gradtrack`, `memory`, `dtype`, `tensor`, `operation`), such as
  `train_station::plan::Fusion`.
- Minimum supported Rust version 1.98.1 (edition 2024).

### Behaviour to know when porting

| Area | 0.4 behaviour |
|---|---|
| Remainder | `%` and `remainder` use the floor quotient (divisor's sign); `fmod` truncates. For -5 and 3, `%` gives `1` and `fmod` gives `-2`. |
| Leaf gradients | Gradients accumulate across updates until `zero_grad()` or `set_grad(None)`. |
| Half reductions | F16/BF16 `sum`, `mean`, `product` accumulate in F32 and return the input dtype; request F32 with `ReduceOptions::all().with_dtype(&F32_DTYPE)`. |
| Integer reductions | Bool and integer sums and products up to 64 bits return I64; I128 and U128 keep their dtype. |
| Floating edges | Domain edges and division by zero give IEEE NaN or infinity, also for `/` on integers, which returns F32; integer `div_trunc`, `div_floor`, `remainder` and `fmod` by zero are errors. |
| Errors | Named methods return `Result`; Rust operators (`+`, `*`, …) panic with the error. |
| Reductions | `op()` all elements, `op_dim(dim, keepdim)` one axis, `op_dims(&options)` several. `var`/`std` use correction 1. |
| Views | `narrow(dim, start, length)` takes a length; `flatten(start, end)` is inclusive. |
| Constructors | Validating constructors are usually named `try_new`; a few, such as `Conv::new` and `KeyValueCache::new`, also validate and return `Result`. |
| Ranges | `Tensor::arange(start, end, step)`; the dtype follows the arguments, so write `0i64` or `0.0f32` (Rust's unsuffixed literals are `i32` and `f64`). |
| Scalars | Scalar methods take `f32`, `f64`, `i32`, `i64`, `bool`, `C64` or `C128` (`add_scalar(C64::new(..))` promotes to complex); operators take `f64`, `i64` or `bool`. |
| Runtime | `Runtime::builder()` starts empty; `build()` refuses a runtime with nothing installed. |
| Threads | `Tensor` and `Runtime` are `!Send + !Sync`; use `Tensor::transfer` to move values between threads. |

### Defaults

| Setting | Default | Change with |
|---|---|---|
| CPU helper threads | On (`parallel` feature), unpinned | `CpuThreading`, `RuntimeBuilder` |
| AVX-512 kernels | Disabled in this release; no setting enables them | — |
| Deferred execution | Realizes after 64 pending calls or 16 MiB | `DeferralPolicy::bounded`, `immediate`, `unbounded` |
| Memory | Unbounded, 64 MiB ready cache | `MemoryPolicy` |
| Persistence formats | JSON v1 and binary v1, frozen | — |
| Cargo features | `parallel` and `io` (save and load) are on by default; `cuda` stays opt-in | `default-features = false, features = [...]` |
| Persistence limits | Header structures bounded (rank 64, 65,536 entries, 16 MiB metadata) for writes and reads alike; any payload the file holds is admitted | `LoadContext::with_limits`, `WriteOptions` |

Unstable surfaces outside the 0.x semver contract: `train_station::kernels`, the `validation`
feature, and the preview planning types in `train_station::plan` (`Plan`, `Region`, `Lowering`,
`Generator`, `Explanation`).

See the [documentation](docs/README.md) for guides and
[Features and platforms](README.md#features-and-platforms) for the tested platforms.

## [0.3.0] - 2025-09-29

### Added
- No new features

### Fixed
- No bug fixes

### Performance
- improved Tensor Iterator system semantics and collection performance
    - removed iter_values() in favor of tensor.data().iter()
    - updated semantics for iterators to better reflect std Rust
    - updated code docs to better reflect functionality
    - added training examples and basic network examples
    - BREAKING CHANGE: Iterator signatures changed; see examples and docs

### Breaking Changes
- Iterator signatures changed; see examples and docs

### Documentation
- No documentation changes

### Maintenance
- No maintenance changes

### Other Changes
- No other changes

## [0.2.0] - 2025-09-21

### Added
- add view system, memory pool, thread-safe autograd, and broadcasting
    - Zero-copy views (reshape, transpose, slice, as_strided)
    - SIMD-aligned TensorMemoryPool with thread-local optimization
    - Thread-safe GradTrack with local/shared computation graphs
    - NumPy-compatible broadcasting for element-wise and batched ops
    - Enhanced matmul/add with SIMD acceleration
    - Add retain_grad for non-leaf tensor gradients
    - Improve function signatures for better Rust idioms
    - Enhanced Iterator system with idiomatic Rust patterns
    - Add iter_values for efficient element iteration
    - Add collect_shape for seamless tensor reconstruction from iterators
    - Add TensorCollectExt trait for iterator-based tensor construction

### Fixed
- No bug fixes

### Performance
- No performance improvements

### Documentation
- No documentation changes

### Maintenance
- No maintenance changes

### Other Changes
- No other changes

## [0.1.6] - 2025-09-01

### Added
- No new features

### Fixed
- No bug fixes

### Performance
- No performance improvements

### Documentation
- No documentation changes

### Maintenance
- add track_caller to all public API fns for improved debugging

### Other Changes
- No other changes

## [0.1.5] - 2025-08-30

### Added
- No new features

### Fixed
- No bug fixes

### Performance
- No performance improvements

### Documentation
- No documentation changes

### Maintenance
- No maintenance changes

### Other Changes
- refactor: removing build process from release workflow

## [0.1.4] - 2025-08-30

### Added
- enhance cross-platform build system with comprehensive CI/CD pipeline
  feat: enhance cross-platform build system with comprehensive CI/CD pipeline
    - Add sophisticated build scripts with static linking for train-station CUDA stubs
    - Support Windows (MSVC/MinGW), macOS (Clang/GCC), Linux (GCC/Clang) toolchains
    - Add graceful degradation for missing compilers and archiver tools
    - Fix cross-compilation support using TARGET environment variable
    - Resolve all clippy warnings
    - Update CI workflows
    - Establish target matching convention (runtime target = compilation target)
    - Implement zero runtime dependencies through static linking strategy

### Fixed
- No bug fixes

### Performance
- No performance improvements

### Documentation
- No documentation changes

### Maintenance
- No maintenance changes

### Other Changes
- No other changes

## [0.1.3] - 2025-08-28

### Fixed
- skipping build.rs for docs.rs env

## [0.1.2] - 2025-08-28

### Maintenance
- adding publishing metadata to toml

## [0.1.1] - 2025-08-28

### Documentation
- updated png hosting in README to github

## [0.1.0] - 2025-08-28

### Added
- initial commit and release v0.1.0 - ship it!
