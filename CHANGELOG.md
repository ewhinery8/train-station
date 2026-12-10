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

0.4 is a rewrite from scratch. No API is carried forward from 0.3; applications
must port to the new Tensor API. The migration notes below also cover changes
made during development of the rewrite.

### Package and toolchain

- The package remains `train-station` and the Rust library name remains
  `train_station`. See the [package manifest](crates/train-station/Cargo.toml).
- The MSRV and pinned toolchain are **Rust 1.98.1**, with edition 2024. See the
  [manifest](crates/train-station/Cargo.toml) and [toolchain](rust-toolchain.toml).
- Only the core package is published. The former
  `train-station-io` and `train-station-cuda` packages are folded into the
  optional `io` and `cuda` features (Y1, `80ff0abd`; Y3, `5ffa163a`). Replace
  `train_station_io` and `train_station_cuda` imports with `train_station::io`
  and `train_station::cuda`, and enable the corresponding core feature.
  The examples and validation harness remain unpublished. The former
  `train-station-shape-specialization` and `train-station-gpu-fusion` example
  packages are removed; the `ease_vs_speed` (compiled `Fusion`) and `gpu_fusion` bins of
  `train-station-examples` replace them, and the validation harness no longer
  registers the build-time specialization provider (compiled probe paths 3 and 5
  are retired).
  The tutorials are reorganized into tracks: `basics` (`tensors`, `iteration`,
  `gradients`, `save_and_load_tensors`, `from_pytorch`, `runtime_configuration`,
  `cargo_features`) and `models_and_training` (`models`,
  `losses_and_optimizers`, `training_loop` with `--model mlp|cnn|gru|transformer`,
  `save_and_load_models`), with guides under [`docs/tutorials`](docs/tutorials/README.md).
  The old `tensor_basics`, `tensor_functionality`, `gradtrack_basics`,
  `layers_and_blocks`, `networks`, `tensor_persistence`, `checkpoint_resume`,
  `mlp_training`, `cnn_training`, `recurrent_training`, `transformer_training`
  and `shuffle_dropout` programs and guides are removed. The `train_station_examples`
  building blocks take PyTorch-style names: module `blocks` is `layers`, `Affine` is
  `Linear`, `Attention` is `MultiheadAttention`, `ParameterStore` and `Slot` are `Parameters`
  and `Param` (state handles are `Buffer`), `Network` is `Model` in module `models`, cell
  `step`, `Dropout::apply` and `Embedding::lookup` are `forward`, and the mean losses are
  `mse_loss`, `l1_loss`, `huber_loss`, `smooth_l1_loss`, `bce_with_logits_loss` and
  `kl_div_loss`. The `optimizers`, `store` and `data` paths are unchanged.
  The point-mass `ppo_tensor`, `dqn_tensor` and `td3_tensor` programs, guides and simulator are
  removed; the `reinforcement_learning` programs (`environments`, `dqn`, `ppo`, `td3`, `sac`) use a
  map-style find-and-deliver environment instead. The `runtime_and_performance` track
  holds `threads`, `ease_vs_speed` and `gpu_fusion` (needs the `cuda` feature): 19 programs and
  guides in four tracks, each with a PyTorch twin under `crates/train-station-examples/pytorch/`.
  No program takes `--learning` or `--evaluate`; each runs one fixed configuration and ends with
  a check that it learned. Programs run with `--release`; the package's tests run with
  `--profile examples-test`.
  See the [package feature guide](crates/train-station/README.md#features).
- Every workspace crate has zero third-party crate dependencies, including
  normal, dev, build and target-specific dependencies. Only workspace path
  dependencies and the standard library are allowed. System/driver FFI and
  separate reference-oracle processes are outside this rule. See the
  [dependency policy](README.md#dependencies).

| Feature | Default | Effect |
|---|---|---|
| `parallel` | On | Library-owned CPU helpers; `CpuThreading::CallerOnly` still forbids helpers for that client. Disabling defaults omits helper startup and submission. |
| `io` | Off | Persistence through `train_station::io`. |
| `cuda` | Off | Optional providers and generation through `train_station::cuda`. |
| `validation` | Off | Hidden, unstable harness controls outside the semver contract. |

Features are additive; `io` and `cuda` do not enable each other. The modules are
absent when their features are off. See the
[feature declarations](crates/train-station/Cargo.toml) and
[public exports](crates/train-station/src/lib.rs).

### Numerical and gradient migration

- **Remainder (P3h).** Tensor `%`, `%=` and `remainder` use the floor quotient,
  with the divisor's sign. Use `fmod` for a truncating quotient and the
  dividend's sign. For example, `-5 remainder 3` is `1`, while `fmod(-5, 3)`
  is `-2`. See the [operator mapping](crates/train-station/src/ops/remainder/mod.rs)
  and [fmod contract](crates/train-station/src/ops/fmod/mod.rs).
- **Leaf gradients (P3d).** A leaf keeps its published gradient across a legal
  update under `no_grad`; subsequent backward passes accumulate into it.
  Call `zero_grad()` or `set_grad(None)` explicitly when starting a new
  accumulation window. Old leaf clones become stale after an update. See
  [mutation ownership](crates/train-station/src/gradtrack/mutation.rs) and
  [gradient-state controls](crates/train-station/tests/gradient_lifecycle/state.rs).
- **Half results (S17.34, P3g).** F16/BF16 `sum`, `mean` and `product` return
  the input half dtype by default after F32 accumulation. Use the `_dims`
  form with `ReduceOptions::all().with_dtype(&F32_DTYPE)` to retain an F32 result.
  Combining an integer or Bool tensor with a half tensor keeps the half dtype
  under the promotion rule. See [sum](crates/train-station/src/ops/sum/mod.rs),
  [mean](crates/train-station/src/ops/mean/mod.rs),
  [product](crates/train-station/src/ops/product/mod.rs) and the
  [half promotion cases](crates/train-station/tests/half_integer_promotion/promotion.rs).
- **IEEE edges (P3c/P3j).** Floating domain edges, such as `log` of a negative
  value, produce IEEE NaN/infinity rather than content errors. True division
  by zero, including integer true division after conversion to F32, returns
  IEEE results. Complex zero divisors produce component IEEE results.
  Integer floor/truncating division and integer remainder/fmod by zero still
  fail. Shape, dtype, device and allocation errors remain fallible. See
  [log](crates/train-station/src/ops/log/mod.rs),
  [true division](crates/train-station/src/ops/div/mod.rs) and the
  [remainder contracts](crates/train-station/src/ops/remainder/mod.rs).
- **Bool and unsigned (P3b/P3i).** Bool and integer sums/products through
  64 bits return I64, including U64; I128 and U128 keep their own dtype.
  Out-of-range shift counts follow the declared PyTorch-compatible results
  instead of being rejected, and mixed integer shifts use the promoted dtype.
  See the [reduction cases](crates/train-station/tests/integer_reductions.rs)
  and [shift cases](crates/train-station/tests/bitwise_shift/main.rs).
- **Integer scalar operands (C6, `68d1b99e`).** Named scalar methods and
  assignment operators accept integer and Bool operands without routing them
  through a floating scalar. An integer/Bool scalar keeps an integer tensor's
  dtype; an integer scalar on Bool yields I64, while a Bool scalar keeps Bool.
  See [ScalarRhs](crates/train-station/src/tensor/scalar_rhs.rs).
- **Gradient control.** Use `tracks_grad`, `is_leaf`, `set_grad`, `grad`,
  `zero_grad`, `retain_grad` and `detach` for explicit gradient state;
  `is_grad_enabled`, `set_grad_enabled`, `no_grad` and `enable_grad` control
  recording. See the [Tensor methods](crates/train-station/src/gradtrack/tensor_api.rs)
  and [public exports](crates/train-station/src/lib.rs).
- **F32 sigmoid/SiLU VJPs (S17.81, `31944358`).** These now use saved-input
  lane-F64 exponential slopes. Gradient bits can differ from the earlier
  scalar slope; the independent VJP bound remains two ULP. C11 (`6963c133`)
  recorded [sigmoid and SiLU seeded sweeps](crates/train-station-validation/src/correctness/oracle/eval_act/tests/mod.rs)
  passing 6,798 inputs per operation on scalar, SSE2 and AVX2, including
  slope-zero neighbors and subnormal tails, with bitwise configuration checks
  and rejected injected faults. This is historical sampled accuracy evidence,
  not an exhaustive F32 proof or a final-tree acceptance result.

### API migration

- **Fallible constructors (S05.30–S05.32).** Replace `new` with `try_new` for
  `CpuExecutor`, `Dtype`, `TensorBuilder`, `NativeAddMulProvider`, I/O `Limits`,
  `CudaProvider` and `CudaFusedProvider`. See the [core package](crates/train-station/)
  and [I/O limits](crates/train-station/src/io/limits.rs).
  The changes landed in `99b254cd`, `358e3b3f` and `8dea928b`.
- **Scatter (S05.33, `047b8e17`).** Rename the `Scatter::src` field to
  [`Scatter::source`](crates/train-station/src/ops/scatter/mod.rs).
- **View signatures.** Replace `narrow(dim, SliceRange)` with
  `narrow(dim, start, length)` (S17.92, `55fc0361`); the final argument is a
  length. `flatten(start_dim, end_dim)` flattens
  an inclusive axis range (N11, `b97a334d`); use `flatten(0, -1)` for the whole
  tensor. See the [view methods](crates/train-station/src/tensor/views.rs).
- **Sampler precision (C4, `e147f87c`).** `Distribution::new(loc, scale)` now
  accepts F64 parameters for `uniform` and `normal`; replace field literals
  with the constructor and builders. `linspace_with` accepts F64 endpoints
  and explicit output options; bare `linspace` retains F32 endpoints and output.
  See [Distribution](crates/train-station/src/ops/shared/random.rs) and
  [linspace](crates/train-station/src/ops/linspace/mod.rs).
- **Formatting and scalar reads (F2, `db35cab7`).** Tensor implements `Debug`
  and `Display` without forcing pending work. Use `item::<T>()` to realize and
  read exactly one logical element with matching dtype; the tensor need not
  be rank zero. See [formatting](crates/train-station/src/tensor/format.rs) and
  [observation](crates/train-station/src/tensor/observe.rs).
- **Errors (F1/F6).** Named methods return `Result`; Rust operators panic at
  the caller with the error kind and message. With unwinding enabled, worker
  panics are rethrown on the calling thread. Common errors name the operation
  and relevant values. See the [public error policy](crates/train-station/README.md#scope).

- **Extensible options (F4, `096cc1a8`).** Growing public enums are non-exhaustive;
  downstream matches need a wildcard arm; closed choices such as `CpuThreading`
  remain exhaustive. `BackwardOptions`, `GradientOptions`, `ConvOptions`,
  `TensorOptions`, `AllocationRequest`, `DeviceIdentity`, sampler and range
  descriptors now have private fields; use constructors, `with_*` builders and getters.
  `CudaProvider::try_new` accepts owned labels, with distinct identities for
  independently created contexts. Renames: `apply_with` to `apply_inputs`,
  `addcmul_with`/`addcmul_with_` to `addcmul_scaled`/`addcmul_scaled_`,
  `addcdiv_with`/`addcdiv_with_` to `addcdiv_scaled`/`addcdiv_scaled_`,
  `layer_norm_with` to `layer_norm_eps`, `rms_norm_with` to `rms_norm_eps`,
  and `fill_with_` to `fill_`. The options-taking `cross_entropy_weighted`
  becomes `cross_entropy_weighted_with`; `cross_entropy_weighted` now uses
  default options. See the [core package](crates/train-station/) and
  [public exports](crates/train-station/src/lib.rs).

- **Reductions (F3, `d2d08c25`).** Use `op()` for all elements, `op_dim(dim, keepdim)` for
  one axis and `op_dims(&options)` for an axis list. Options-taking `mean`,
  `product`, `min`, `max`, `var`, `std` and `norm` become their `_dims` forms;
  `sum_with` becomes `sum_dims`, `min_all`/`max_all` become `min()`/`max()`, and
  `logsumexp(dim, keepdim)` becomes `logsumexp_dim(dim, keepdim)` (no bare form).
  `all`/`any` now take no arguments; replace their optional-axis calls with
  `_dim` or `_dims(&ReduceOptions)`. Empty mask axis lists preserve shape.
  `argmin`/`argmax` require `Option<isize>` explicitly. Bare and one-axis
  `var`/`std` use correction 1, and `norm` uses Euclidean order 2. `min_dim` and
  `max_dim` still return values and indices; their `_dims` forms return values.
  See the [sum API](crates/train-station/src/ops/sum/mod.rs) and
  [exported option types](crates/train-station/src/lib.rs).

- **Kernel and preview paths (F5, `5cb4b7cc`).** Concrete kernel types move
  from the crate root to `train_station::kernels`; kernel authorship contracts
  such as `Kernel` remain at the root. Concrete kernel identities are outside
  the 0.x semver contract. `Plan`, `Region`, `Lowering`, `Generator` and the
  details exposed by `Explanation` are preview in 0.4. `Fusion`,
  `FusionBuilder` and `Executable::explain` remain supported. See the
  [kernel module](crates/train-station/src/kernels.rs) and
  [crate contract](crates/train-station/src/lib.rs).

### Runtime defaults and persistence

- **Memory (E5, `25ee32ec`).** Default backing is unbounded, with a 64 MiB
  ready cache and adaptive retention. Set explicit `MemoryPolicy` limits for
  bounded applications. This removes the previous default memory refusal;
  pending-work limits are a separate control. See
  [configuration](crates/train-station/README.md#configure).
- **CPU workers (E2, `d6055c4f`).** Default helpers are unpinned and use explicit
  8 MiB stacks. Set affinity explicitly when required. See the
  [thread contract](crates/train-station/README.md#build-hardware-and-numerics).
- **AVX-512 (E3, `76b39e03`).** Compiled AVX-512 bodies are excluded from default
  selection pending their deferred correctness coverage. Opt in with
  `RuntimeBuilder::cpu_features`; requests are intersected with detected hardware.
  See the [hardware contract](crates/train-station/README.md#build-hardware-and-numerics).
- **Deferral (E4/E10, `0d55a321`, `ec81eb6d`).** Forward work is realized when
  pending history exceeds 64 invocations or 16 MiB by default. Shape/dtype/device
  errors are returned at the call; content errors may surface at observation,
  and automatic realization retains those failures. `DeferralPolicy::bounded`,
  `immediate` and `unbounded` configure this through the runtime builder, live
  setter or scoped override. Immediate mode reports content errors at the call
  and gives up deferred fusion capture. Backward keeps its internal default
  bound under every forward policy. These are pending-history estimates, not
  process-memory limits. See the [deferral contract](crates/train-station/README.md#scope)
  and [policy](crates/train-station/src/runtime/deferral_policy.rs).
- **CUDA loader (Y2, `f712ce48`).** Enabling `cuda` needs no build-time toolkit
  or link-time CUDA libraries. Native provider construction loads the driver
  and NVRTC at run time and returns a device error if prerequisites are missing.
  This is the limited optional F32 add/mul/rank-2-matmul backend, not broad GPU
  training support. See the [CUDA guide](crates/train-station/README.md#cuda-cuda-feature).
- **Persistence formats and JSON (Z3, `31346485`).** The
  [JSON v1](crates/train-station/docs/json-v1.md) and
  [binary v1](crates/train-station/docs/binary-v1.md) formats are frozen;
  later readers must retain v1 readability. Persistence restores tensor data,
  not graphs or device placement. Replace the former `serde_json::Value`
  dependency with the owned `train_station::io::JsonValue`, `JsonNumber` and
  `JsonObject` types. Number equality preserves the exact lexeme; `1`, `1.0`
  and `1e0` are distinct. See the
  [JSON value model](crates/train-station/src/io/json/value.rs).

### Acceptance status

These notes describe implemented behavior. Hardware-deferred checks are listed in
the package's [verified target scope](crates/train-station/README.md#verified-target-scope).
No new timing result or performance-driven default is selected here.

### Added
- replace train-station with the 0.4 rewrite
    - replace the 0.3 crate, examples and libtorch-validation with the 0.4 workspace
    - crates/train-station: the zero-dependency core (library train_station) with optional io and cuda features
    - crates/train-station-examples: 19 tutorial programs in four tracks with PyTorch twins (unpublished)
    - crates/train-station-validation: correctness and benchmark harness against LibTorch and PyTorch, replacing libtorch-validation (unpublished)
    - docs/: tutorials, the generated support ledger and numerics notes
    - pin the toolchain to Rust 1.98.1 (edition 2024) and share package metadata through [workspace.package]
    - name the core package train-station with the repository, homepage and docs.rs metadata
    - remove references to maintainer-local tooling and design records from committed docs and code
    - keep .github, scripts, CONTRIBUTING.md and .gitmessage for the follow-up CI and release updates

### Fixed
- keep NaN results canonical in optimized builds
    - Rust leaves the sign and payload of a NaN result unspecified, and at opt-level 3 LLVM commutes fadd/fmul operands, folds `a + (-b)` into `a - b`, and constant-folds invalid operations to the positive quiet NaN. Each is exact for numbers but can change which NaN a result carries, so optimized builds broke the first-NaN-in-logical-order contract on these paths while debug builds kept it.
    - sparse gradient accumulation adds through canonical_add (new, with canonical_mul, in lane_ops)
    - the negating canonical sum body sums the seed unchanged and negates once per destination
    - DivRight/Negate sum maps (f32, f64, half) repair NaN products with the operand-ordered NaN
    - softmax VJP (packed and scalar) and var/std VJP repair NaN results with canonical_nan
    - norm and product backward scalar recomputation uses canonical_mul
    - tests whose reference assumed bits the contract leaves open (multi-source NaN sums, folded references) now compare NaN class on those lanes only; every finite and NaN-vs-number assertion stays exact
    - Finite results are unchanged; the finite path pays at most one compare and branch per element.

### Performance
- No performance improvements

### Breaking Changes
- 0.4 is a rewrite from scratch; no 0.3 API is carried forward. See CHANGELOG.md for migration notes.

### Documentation
- update contributing, changelog and release scripts for 0.4
    - CONTRIBUTING.md: the three-crate workspace, the pinned toolchain, and the checks CI runs, with tests in the examples-test profile and core and validation tests run one at a time
    - CHANGELOG.md: restore the 0.1.0 to 0.3.0 history under the 0.4 migration notes, in the Keep a Changelog layout prepare-release.sh maintains
    - scripts/test-examples.sh: run every tutorial program of train-station-examples in release mode
    - scripts/prepare-release.sh: read the version from [workspace.package] and keep the curated 0.4 notes when it writes the release section
    - PR template and branch naming: the 0.4 CI gates and LibTorch validation

### Maintenance
- remove the perf build profile
    - Benchmarks and documented timings run under release, and tests under examples-test, so the perf profile (thin-local LTO, incremental) had no remaining use. The examples-test comment now says it is the profile every test suite runs in, and ease_vs_speed's timing notes no longer mention perf.

- rebuild CI and release workflows for the 0.4 workspace
    - ci.yml (release gate): fmt, clippy -D warnings, feature combinations, catalog, operator-form and layering tests, zero third-party dependencies, the support ledger check, rustdoc -D warnings, the packaged-crate consumer and a publish dry run
    - ci-linux.yml: core library, integration and doc tests (CUDA tests built, not run: hosted runners have no driver), the examples and the validation harness without LibTorch
    - ci-macos.yml and ci-windows.yml: core library tests and an io and cuda build
    - cross-compile.yml: core and example checks for the supported targets
    - release.yml: a version tag on master creates the GitHub release from CHANGELOG.md
    - publish.yml (new): manual crates.io publish of an existing release tag, in the crates-io environment with CARGO_REGISTRY_TOKEN
    - tests run in the examples-test profile (release optimization without per-binary LTO), core and validation tests one at a time because the admission budget is process-wide
    - workflows run on pushes to master and the conventional branch prefixes, and on pull requests
    - scripts/ci-install-rust.sh installs the pinned toolchain; scripts/verify-package.sh builds a consumer of the packaged crate outside the workspace
    - README: CI, crates.io, docs.rs, license and toolchain badges

- fix changelog generation in prepare-release.sh
    - one bullet per commit-body paragraph or list item: wrapped lines are joined
    - leave Co-Authored-By and Signed-off-by trailers out of the changelog
    - take only the BREAKING CHANGE paragraph for the breaking-changes entry
    - skip only the `chore: release version` commit, not every chore that mentions a release
    - drop an empty template section even when curated prose follows it

### Other Changes
- check native matmul packing per ISA with a per-thread counter
    - The forced AVX2 6x16 matmul schedule is served by the whole-product AVX2 driver, which packs its own panels and never calls the native packer, so the test's expectation of counted native blocks could not hold on AVX2-only hosts.
    - AVX-512F hosts force the 14x32 per-tile schedule and require native blocks
    - AVX2-only hosts keep the 6x16 schedule and require zero native blocks
    - both still require bitwise agreement with the incumbent after every input change
    - the test-only block counter is thread-local, so concurrent conv or copy tests cannot satisfy it

- remove always-ignored core tests and gate hardware tests at runtime
    - An ignored test never runs, so each one now either runs everywhere, runs where its hardware exists, or is gone.
    - remove the timing and cost probes (layout retention, item backward, logaddexp near-root density, two-panel GEMM timing, half div_floor and remainder costs)
    - remove the dump recipes: logaddexp error-audit dumps, native emitted-code dump and the serde golden write mode (the corpus is frozen evidence; a mismatch is a regression)
    - keep the failed second-panel reservation check as a normal test: it is the only coverage of that rollback
    - NUMA locality, sparse affinity above CPU 255, AVX-512 reciprocal tails and the two-GPU peer and fused-context tests detect their hardware and return early without it
    - tests/half_remainder is a single-file target now that its cost module is gone

- run or remove every ignored validation test
    - run in CI: the twelve candidate-worker routing tests (cast gradients, construction) and the eight dtype_int candidate tests
    - gate under libtorch-reference: tests that need only the documented reference setup (projection, cast-gradient, empty-extent, tracked-view iteration and half normalization probes, benchmark preflight three-role tests, the PPO conditioning proof, the worker RSS retention bound); worker paths default to this build's executables, and FR_CANDIDATE / TS98_CANDIDATE_WORKER name a candidate built without LibTorch
    - input-gate the workload export on B3_WORKLOAD_EXPORT and the packaged-workload preflight tests on FR_WORKLOAD_FIXTURES
    - remove historical one-offs that needed worker snapshots, prechange candidates, capture switches or evidence directories, and the exhaustive oracle sweeps the validator's --exhaustive mode covers; drop the training_certificates target
    - reference provenance resolves every LibTorch file through one prefix, so tests substitute a fixture install and no longer need a host LibTorch
    - README: document the shim's CMake and CUDA 13.2 toolkit prerequisites (CUDA_NVRTC_LIB, CMAKE_CUDA_ARCHITECTURES) and the separate candidate the reference tests need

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
