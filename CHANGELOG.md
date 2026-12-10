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

### Breaking Changes
- 

### Documentation
- 

### Maintenance
- 

### Security
- 

## [0.4.0] - 2026-12-10

0.4 is a rewrite from scratch. No code or API is carried over from 0.3; applications must port to
the new Tensor API. These notes describe the 0.4 package, its behavior and its defaults.

### Breaking Changes
- 0.4 replaces the 0.3 crate; no 0.3 API is carried forward.

### Package and toolchain

- The package is `train-station` and the library is `train_station`. It is the only published
  package. See the [package manifest](crates/train-station/Cargo.toml).
- The MSRV and pinned toolchain are Rust 1.98.1, with edition 2024. See the
  [toolchain file](rust-toolchain.toml).
- Every workspace crate has zero third-party crate dependencies, including normal, dev, build and
  target-specific dependencies. Only workspace path dependencies and the standard library are
  allowed. System and driver FFI and separate reference-oracle processes are outside this rule.
  See the [dependency policy](README.md#dependencies).
- The repository is a Cargo workspace of three crates: the library, the unpublished
  `train-station-examples` tutorials and the unpublished `train-station-validation` harness, which
  checks correctness and runs benchmarks against LibTorch and PyTorch. The harness replaces
  `libtorch-validation`.
- The examples are 19 tutorial programs in four tracks (`basics`, `models_and_training`,
  `reinforcement_learning` and `runtime_and_performance`), each with a guide under
  [`docs/tutorials`](docs/tutorials/README.md) and a PyTorch twin under
  `crates/train-station-examples/pytorch/`. Programs run with `--release`; `gpu_fusion` needs the
  `cuda` feature.

| Feature | Default | Effect |
|---|---|---|
| `parallel` | On | Library-owned CPU helpers; `CpuThreading::CallerOnly` still forbids helpers for that client. Disabling defaults omits helper startup and submission. |
| `io` | Off | Persistence through `train_station::io`. |
| `cuda` | Off | Optional providers and generation through `train_station::cuda`. |
| `validation` | Off | Hidden, unstable harness controls outside the semver contract. |

Features are additive; `io` and `cuda` do not enable each other. The modules are absent when their
features are off. See the [feature declarations](crates/train-station/Cargo.toml) and
[public exports](crates/train-station/src/lib.rs).

### Numerics and gradients

- **Remainder.** Tensor `%`, `%=` and `remainder` use the floor quotient, with the divisor's sign.
  Use `fmod` for a truncating quotient and the dividend's sign. For example, `-5 remainder 3` is
  `1`, while `fmod(-5, 3)` is `-2`. See the [operator mapping](crates/train-station/src/ops/remainder/mod.rs)
  and [fmod contract](crates/train-station/src/ops/fmod/mod.rs).
- **Leaf gradients.** A leaf keeps its gradient across a legal update under `no_grad`; later
  backward passes accumulate into it. Call `zero_grad()` or `set_grad(None)` to start a new
  accumulation window. Leaf clones taken before an update become stale. See
  [mutation ownership](crates/train-station/src/gradtrack/mutation.rs) and
  [gradient-state controls](crates/train-station/tests/gradient_lifecycle/state.rs).
- **Half results.** F16/BF16 `sum`, `mean` and `product` accumulate in F32 and return the input
  half dtype. Use the `_dims` form with `ReduceOptions::all().with_dtype(&F32_DTYPE)` for an F32
  result. Combining an integer or Bool tensor with a half tensor keeps the half dtype. See
  [sum](crates/train-station/src/ops/sum/mod.rs), [mean](crates/train-station/src/ops/mean/mod.rs),
  [product](crates/train-station/src/ops/product/mod.rs) and the
  [half promotion cases](crates/train-station/tests/half_integer_promotion/promotion.rs).
- **IEEE edges.** Floating domain edges, such as `log` of a negative value, produce IEEE
  NaN/infinity rather than errors. True division by zero, including integer true division after
  conversion to F32, returns IEEE results. Complex zero divisors produce component IEEE results.
  Integer floor/truncating division and integer remainder/fmod by zero fail. Shape, dtype, device
  and allocation errors are always reported. See [log](crates/train-station/src/ops/log/mod.rs),
  [true division](crates/train-station/src/ops/div/mod.rs) and the
  [remainder contracts](crates/train-station/src/ops/remainder/mod.rs).
- **Bool and integer reductions.** Bool and integer sums and products through 64 bits return I64,
  including U64; I128 and U128 keep their own dtype. Out-of-range shift counts follow PyTorch's
  results instead of being rejected, and mixed integer shifts use the promoted dtype. See the
  [reduction cases](crates/train-station/tests/integer_reductions.rs) and
  [shift cases](crates/train-station/tests/bitwise_shift/main.rs).
- **Integer scalar operands.** Named scalar methods and assignment operators accept integer and
  Bool operands without converting them to a floating scalar. An integer or Bool scalar keeps an
  integer tensor's dtype; an integer scalar on Bool yields I64, while a Bool scalar keeps Bool. See
  [ScalarRhs](crates/train-station/src/tensor/scalar_rhs.rs).
- **Gradient control.** Use `tracks_grad`, `is_leaf`, `set_grad`, `grad`, `zero_grad`,
  `retain_grad` and `detach` for explicit gradient state; `is_grad_enabled`, `set_grad_enabled`,
  `no_grad` and `enable_grad` control recording. See the
  [Tensor methods](crates/train-station/src/gradtrack/tensor_api/mod.rs) and
  [public exports](crates/train-station/src/lib.rs).
- **F32 sigmoid and SiLU gradients.** The backward pass computes the slope from the saved input
  with F64 lane exponentials; the gradient is within two ULP of that slope.

### API conventions

- **Fallible constructors.** Constructors that validate their input are named `try_new`, for
  example on `CpuExecutor`, `Dtype`, `TensorBuilder`, `NativeAddMulProvider`, I/O `Limits`,
  `CudaProvider` and `CudaFusedProvider`. See [I/O limits](crates/train-station/src/io/limits.rs).
- **Reductions.** `op()` reduces all elements, `op_dim(dim, keepdim)` one axis and
  `op_dims(&options)` an axis list. `logsumexp` has only the `_dim` and `_dims` forms. `all` and
  `any` take no arguments. `argmin` and `argmax` take an `Option<isize>`. Bare and one-axis
  `var`/`std` use correction 1, and `norm` uses Euclidean order 2. `min_dim` and `max_dim` return
  values and indices; their `_dims` forms return values. Empty mask axis lists preserve shape. See
  the [sum API](crates/train-station/src/ops/sum/mod.rs) and
  [exported option types](crates/train-station/src/lib.rs).
- **Views.** `narrow(dim, start, length)` takes a length. `flatten(start_dim, end_dim)` flattens
  an inclusive axis range; use `flatten(0, -1)` for the whole tensor. See the
  [view methods](crates/train-station/src/tensor/views/mod.rs).
- **Samplers.** `Distribution::new(loc, scale)` takes F64 parameters for `uniform` and `normal`.
  `linspace_with` takes F64 endpoints and explicit output options; `linspace` uses F32 endpoints
  and output. See [Distribution](crates/train-station/src/ops/shared/random/mod.rs) and
  [linspace](crates/train-station/src/ops/linspace/mod.rs).
- **Formatting and scalar reads.** Tensor implements `Debug` and `Display` without forcing pending
  work. `item::<T>()` realizes and reads exactly one logical element with matching dtype; the
  tensor need not be rank zero. See [formatting](crates/train-station/src/tensor/format.rs) and
  [observation](crates/train-station/src/tensor/observe/mod.rs).
- **Errors.** Named methods return `Result`; Rust operators panic at the caller with the error
  kind and message. With unwinding enabled, worker panics are rethrown on the calling thread.
  Common errors name the operation and relevant values. See the
  [public error policy](crates/train-station/README.md#scope).
- **Extensible options.** Public enums that may grow are non-exhaustive, so downstream matches
  need a wildcard arm; closed choices such as `CpuThreading` are exhaustive. `BackwardOptions`,
  `GradientOptions`, `ConvOptions`, `TensorOptions`, `AllocationRequest`, `DeviceIdentity`,
  sampler and range descriptors have private fields; use their constructors, `with_*` builders and
  getters.
- **Kernel and preview paths.** Concrete kernel types live in `train_station::kernels` and are
  outside the 0.x semver contract; kernel authorship contracts such as `Kernel` are at the crate
  root. `Plan`, `Region`, `Lowering`, `Generator` and the details exposed by `Explanation` are
  preview APIs. `Fusion`, `FusionBuilder` and `Executable::explain` are supported. See the
  [kernel module](crates/train-station/src/kernels.rs) and
  [crate contract](crates/train-station/src/lib.rs).

### Runtime defaults and persistence

- **Memory.** Default backing is unbounded, with a 64 MiB ready cache and adaptive retention. Set
  explicit `MemoryPolicy` limits for bounded applications; pending-work limits are a separate
  control. See [configuration](crates/train-station/README.md#configure).
- **CPU workers.** Default helpers are unpinned and use 8 MiB stacks. Set affinity explicitly when
  required. See the [thread contract](crates/train-station/README.md#build-hardware-and-numerics).
- **AVX-512.** Compiled AVX-512 bodies are not selected by default. Opt in with
  `RuntimeBuilder::cpu_features`; requests are intersected with detected hardware. See the
  [hardware contract](crates/train-station/README.md#build-hardware-and-numerics).
- **Deferral.** Forward work is realized when pending history exceeds 64 invocations or 16 MiB by
  default. Shape, dtype and device errors are returned at the call; content errors may surface at
  observation, and automatic realization retains those failures. `DeferralPolicy::bounded`,
  `immediate` and `unbounded` configure this through the runtime builder, the live setter or a
  scoped override. Immediate mode reports content errors at the call and gives up deferred fusion
  capture. Backward keeps its internal default bound under every forward policy. These are
  pending-history estimates, not process-memory limits. See the
  [deferral contract](crates/train-station/README.md#scope) and
  [policy](crates/train-station/src/runtime/deferral/policy.rs).
- **CUDA loader.** Enabling `cuda` needs no build-time toolkit or link-time CUDA libraries. Native
  provider construction loads the driver and NVRTC at run time and returns a device error if they
  are missing. The CUDA backend covers F32 add, mul and rank-2 matmul; it is not a general GPU
  training backend. See the [CUDA guide](crates/train-station/README.md#cuda-cuda-feature).
- **Persistence formats.** The [JSON v1](crates/train-station/docs/json-v1.md) and
  [binary v1](crates/train-station/docs/binary-v1.md) formats are frozen; later versions keep
  reading v1. Persistence restores tensor data, not graphs or device placement. JSON documents use
  the owned `train_station::io::JsonValue`, `JsonNumber` and `JsonObject` types. Number equality
  preserves the exact lexeme, so `1`, `1.0` and `1e0` are distinct. See the
  [JSON value model](crates/train-station/src/io/json/value.rs).

### Platform support

The package's [verified target scope](crates/train-station/README.md#verified-target-scope) lists
the targets that run natively and those that are only cross-checked.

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
