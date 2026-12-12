# <img src="assets/icons/benchmark.png" height="44" align="absmiddle" alt=""> Performance

Measured speed against PyTorch and LibTorch, and how to use your own threads with Tensors, trade
ease for speed, run a fused GPU chain and compare the example programs with their PyTorch twins.

## At a glance

| Topic | When to read it | Run |
|---|---|---|
| [Results](#results) | what is faster or slower than PyTorch and LibTorch today, and where each number comes from | see each table |
| [Threads](#threads) | a loader thread, data-parallel training or multi-worker inference | `cargo run --release -p train-station-examples --bin threads` |
| [Ease versus speed](#ease-versus-speed) | a hot step worth fusing, a shared machine, or what the memory pool saves | `cargo run --release -p train-station-examples --bin ease_vs_speed` |
| [GPU fusion](#gpu-fusion) | one fused CUDA kernel, PTX shipped ahead of time | `cargo run --release -p train-station-examples --features cuda --bin gpu_fusion` |
| [PyTorch twins](#pytorch-twins) | the same program in PyTorch, side by side | `.venv/bin/python crates/train-station-examples/pytorch/<section>/<name>.py` |
| [Timing comparison](#timing-comparison) | measured wall-clock against the twins | [`timing-comparison.csv`](timing-comparison.csv) |

Always time release builds. Runtime knobs (worker ceilings, memory policy) are covered in
[Getting started](getting-started.md).

## Results

<p align="center"><img src="assets/charts/headline.png" width="820" alt="Speedup over PyTorch on the same CPU for core operations, supervised training and reinforcement-learning runs."></p>

**Setup.** Intel Core Ultra 9 275HX (24 threads, AVX2, no AVX-512), 31 GiB, Ubuntu 24.04.3 on WSL2,
idle host. Train Station 0.4.0, release profile (`lto = "thin"`, default target CPU; SIMD kernels
are chosen at run time), rustc 1.98.1. PyTorch 2.14.0 CPU (eager) on Python 3.12.3; LibTorch
2.14.0. Operations, supervised training and the pool were measured 2026-12-12; reinforcement
learning 2026-12-09. Speedup is the other engine's time divided by Train Station's: above 1 means
Train Station is faster.

**Where Train Station is faster today:** per-call and per-step work, where framework overhead
dominates: small and medium layers, training steps of small models, and reinforcement-learning
loops. **Where it is slower today:** large compute-bound matrix multiplies, convolutions, and layer
norm and cross-entropy on large rows, where PyTorch uses vendor-tuned kernels. Faster CPU kernels
for these are on the roadmap.

### Operations

Forward and backward, F32, the same worker budget for every engine (4 threads, or all 24 where
noted). Median time per call over 5 processes of 10 blocks each; every case passed correctness
against LibTorch on the same build before it was timed. Each row is a validation benchmark case:
run it with `train-station-validate compare` ([Validation](validation.md#run-a-benchmark-case)).

| Operation | Shape | Train Station | LibTorch | Speedup | PyTorch | Speedup |
|---|---|---|---|---|---|---|
| Linear | input [4, 17, 33], weight [19, 33] | 7.7 µs | 17.1 µs | **2.2×** | 24.4 µs | **3.2×** |
| Batched matmul | [4, 17, 33] · [33, 19] | 8.1 µs | 14.5 µs | **1.8×** | 21.9 µs | **2.7×** |
| Attention | 128 queries, 1024 keys, d 64 | 310 µs | 572 µs | **1.8×** | 368 µs | **1.2×** |
| RMS norm | [256, 4096] | 2.62 ms | 3.51 ms | **1.3×** | 2.97 ms | **1.1×** |
| Cross-entropy | [256, 4096] | 8.11 ms | 1.84 ms | 0.23× | 1.43 ms | 0.18× |
| Layer norm | [256, 4096] | 2.85 ms | 0.15 ms | 0.05× | 0.32 ms | 0.11× |
| Conv2d 3×3, padded (24 threads) | 64 channels, 56 × 56 → 64 channels | 9.39 ms | 1.07 ms | 0.11× | 2.17 ms | 0.23× |

Cases: `contraction-linear-weight-f32-current-order-forward_backward-helpers-allowed-w4`,
`contraction-matmul-broadcast-f32-current-order-forward_backward-helpers-allowed-w4`,
`training-{attention,rms_norm,cross_entropy,layer_norm}-large-w4-ForwardBackward` and
`conv2d-resnet-3x3-pooled-forward_backward`.

Matrix multiply alone (forward, all 24 threads):

| Shape | Train Station | LibTorch | Speedup | PyTorch | Speedup |
|---|---|---|---|---|---|
| [4096, 64] · [64, 4096] | 3.83 ms | 6.20 ms | **1.6×** | 6.21 ms | **1.6×** |
| Linear, input [64, 64], weight [128, 64] | 9.7 µs | 6.4 µs | 0.67× | 124 µs | **12.9×** |
| [1024, 64] · [64, 1024] | 0.35 ms | 0.11 ms | 0.32× | 0.28 ms | 0.80× |
| [1024, 4096] · [4096, 1024] | 14.3 ms | 5.23 ms | 0.37× | 6.43 ms | 0.45× |
| [2048, 4096] · [4096, 2048] | 56.9 ms | 17.6 ms | 0.31× | 19.5 ms | 0.34× |

Cases: `matmul-large-pooled`, `linear-large-pooled`, `matmul-sq1024-k64-pooled`,
`matmul-sq1024-k4096-pooled` and `matmul-sq2048-k4096-pooled`, scope `forward_warm`.

### Supervised training

The [`training_loop`](../crates/train-station-examples/src/bin/models_and_training/training_loop.rs)
example against its [PyTorch twin](../crates/train-station-examples/pytorch/models_and_training/training_loop.py):
the same data, model, AdamW settings and early stopping, batches of 32. Early stopping ends the two
runs at different epochs, so the comparison is time per epoch: whole-process wall-clock (median of
10 alternating runs), minus PyTorch's 0.85 s `import torch`, divided by the epochs run.

| Model | Train Station | PyTorch | Speedup | Test accuracy, TS / PT |
|---|---|---|---|---|
| MLP, 2 → 64 → 64 → 2 | 3.9 ms (30 epochs) | 57.7 ms (18 epochs) | **14.6×** | 0.973 / 0.941 |
| Transformer, 1 block, width 64, 4 heads | 24.3 ms (16 epochs) | 95.7 ms (15 epochs) | **3.9×** | 1.000 / 1.000 |
| CNN | 48.2 ms (25 epochs) | 44.7 ms (30 epochs) | 0.93× | 0.980 / 1.000 |

Run: `cargo run --release -p train-station-examples --bin training_loop -- --model mlp|cnn|transformer`;
the harness is described under [Timing comparison](#timing-comparison).

### Reinforcement learning and start-up

Whole training runs, start to finish: see [Timing comparison](#timing-comparison). `import torch`
takes 0.85 s; a Rust binary starts in under 1 ms.

### Memory pool

Step 6 of [`ease_vs_speed`](#ease-versus-speed): one training step of a transformer-style block,
50 timed steps after 10 warm-up steps, 3 runs.

| Runtime | Buffer requests reused | New system allocations, 50 steps | Median step |
|---|---|---|---|
| Default (pooled) | 99.9% | 7–9 | 0.61–0.64 ms |
| Ready cache 0 bytes | 0% | 7,008–7,014 | 1.13–1.32× slower |

The PyTorch twin's same step: 0.68–0.73 ms median.

## Threads

`Tensor` and `Runtime` are `!Send + !Sync`: a thread owns the Tensors it builds, and work crosses
threads only through explicit types. Library helper threads (the default `parallel` feature) split
large kernels on their own; `CpuThreading::CallerOnly` forbids them.

| Type | Crosses threads as | Carries |
|---|---|---|
| `Transfer` (`tensor.transfer()`, `packet.receive()`) | an immutable, completed value | values and layout; payload bytes shared, not copied; no gradient history |
| `GradientWork`, `GradientBatch` | a sendable work item and its result | parameter values out, boundary gradients back |
| `GradientMerge` | stays on the owner thread | the graph; `GradientMerge::backward_all` consumes it |

The program shows three cases on plain `std::thread` and `std::sync::mpsc`:

- **Loader feeds trainer:** batches cross a bounded `sync_channel` as `Transfer`s; the trainer reads
  the loader's own address, so no payload bytes are copied.
- **Data-parallel training:** `Tensor::gradient_work` per shard, one `backward_all` on the owner.
  The merged gradient matches the single-thread gradient to 8.9e-8 (limit 1e-5; the sums are
  added in another order).
- **Inference on 4 workers:** detached parameters transferred once, forward under `no_grad()`;
  the output is bit-identical to the single-thread output and no worker output tracks a graph.

To bound the memory of several request threads, share one pool with `Runtime::from_shared`. Source:
[`threads.rs`](../crates/train-station-examples/src/bin/runtime_and_performance/threads.rs). PyTorch
twin: [`threads.py`](../crates/train-station-examples/pytorch/runtime_and_performance/threads.py).

## Ease versus speed

One serving step of a transformer-style block on `[64, 256]`: normalize, feed forward (256 to 512 to
256), then `(x + update) * gate`, written three ways.

| Variant | What changes |
|---|---|
| (a) ease | plain Tensor calls and `layer_norm_composed`, default runtime |
| (b) fast | fused `layer_norm`, and the tail as a `Fusion` compiled once with `Specialization::Exact` |
| (c) tuned | (b) on a runtime with `CpuExecutionOptions::with_max_workers(workers / 2)` and `MemoryPolicy::bounded` |

Start with (a), move to (b) when the step is hot, to (c) when you share the machine. A batch that
does not match the compiled layout falls back to the plain calls (`explain` reports `Fallback`):
slower, never wrong. The three outputs agree to a relative 1e-4.

Measured on a 24-thread WSL2 host in the release profile (ms; 10 warm-up runs, 50 timed):

| Variant | Median | Min | Kernels per run |
|---|---|---|---|
| ease | 0.118 | 0.111 | 13 |
| fast | 0.091 | 0.087 | 5 |
| tuned | 0.090 | 0.087 | 5 |

The step is about 0.1 ms, so fast and tuned differ by less than run-to-run noise; the kernel count
is the stable result. Read the median and minimum, not one run.

Step 6 trains the same block: forward, mean squared error, backward and one AdamW update. It runs
once on the default runtime, whose ready cache reuses buffers, and once with
`MemoryPolicy::bounded(usize::MAX, 0)`, a 0-byte ready cache, so every buffer comes from the
system. Both runtimes reach the same loss. Medians of three release runs on a 24-thread WSL2 host
(Intel Core Ultra 9 275HX); ms per step, 10 warm-up steps, 50 timed:

| Runtime | Median | Min | Buffer requests reused | New system allocations in 50 steps |
|---|---|---|---|---|
| pooled (default) | 0.666 | 0.580 | 99.9% | 9 |
| ready cache 0 bytes | 0.737 | 0.628 | 0% | 7014 |

The counters are the stable result: after warm-up the pool serves almost all of the roughly 140
buffer requests per step from memory it already holds. On this small step that saves about 10% of
the time (median and minimum). In nine runs the pooled step was faster every time, but the ratio of
the medians ranged from 1.03 to 1.61. The times are indicative, not a benchmark. The PyTorch twin has no CPU pool to switch off. It times the same step once:
median 1.06 ms, min 0.69 ms. Its 24-thread default pool is sensitive to other load on the host, so
read its minimum. Source:
[`ease_vs_speed.rs`](../crates/train-station-examples/src/bin/runtime_and_performance/ease_vs_speed.rs).
PyTorch twin:
[`ease_vs_speed.py`](../crates/train-station-examples/pytorch/runtime_and_performance/ease_vs_speed.py).

## GPU fusion

`(activations + residual) * gate` on `[64, 1024]` as one fused CUDA kernel, so the sum never goes to
device memory. The program applies it with PTX emitted at run time, then builds the PTX ahead of
time with `Artifact::build`, writes `fused.manifest` and `fused.ptx`, reads them back with
`Artifact::parse` and applies the chain again with `FusedOptions::with_runtime_emission(false)`.

- **Success:** step 4 prints `emitted 0 artifact modules 3 generated launches 1 equals the ordinary
  calls: true`. The program fails with a non-zero status if a check does not hold.
- **No device:** it prints `no CUDA device: <reason>` and exits 0, so judge a CUDA host by the
  step 4 line.
- **Setup:** see [CUDA](cuda.md) for drivers, NVRTC and `CUDA_DRIVER_LIB_DIR` /
  `CUDA_NVRTC_LIB_DIR`.

Source:
[`gpu_fusion.rs`](../crates/train-station-examples/src/bin/runtime_and_performance/gpu_fusion.rs).
PyTorch twin:
[`gpu_fusion.py`](../crates/train-station-examples/pytorch/runtime_and_performance/gpu_fusion.py).

## PyTorch twins

Every example `src/bin/<section>/<name>.rs` has a single-file twin
`pytorch/<section>/<name>.py` with the same `step N:` prints, data recipe, sizes, hyperparameters,
budgets and final check, written in ordinary PyTorch. The `.venv` is the PyTorch comparator
environment described in [Validation](validation.md); CPU is enough.

```sh
.venv/bin/python crates/train-station-examples/pytorch/reinforcement_learning/ppo.py --threads 4
```

- **Same:** steps, shapes, budgets, seeds and acceptance bars. The reinforcement-learning twins
  share [`world.py`](../crates/train-station-examples/pytorch/reinforcement_learning/world.py), a
  bit-exact port of the world.
- **Differs:** the random streams of data and learners, so losses and curves differ in the digits.
- **No equivalent:** Cargo features, compiled fusion and the memory pool print
  `PyTorch: no equivalent, closest is X` and run the closest equivalent.
- **Behaviour the twins expose:** an in-place update on a view writes through to the base in
  PyTorch, while a Train Station view update rebinds only the view; `.to(torch.int64)` truncates
  silently, while Train Station refuses `2.9` unless you choose `CastMode::Truncate`; `torch.load`
  accepts a flipped payload byte, while Train Station refuses a damaged binary file.

## Timing comparison

Whole-process wall-clock of each release-build example against its twin, one process per run,
alternating, CPU only, median of 3 to 10 runs. Measured 2026-12-09 on an Intel Core Ultra 9 275HX
(24 cores), 31 GiB, Ubuntu 24.04.3 on WSL2, rustc 1.98.1, PyTorch 2.14.0 CPU, Python 3.12.3. The
host was idle before every run (CPU busy under 8%). Raw runs:
[`timing-comparison.csv`](timing-comparison.csv).

| Section | Programs | Train Station faster | Median ratio (PyTorch / TS) | Range |
|---|---|---|---|---|
| basics | 7 | 7 | 152 | 51 to 428 |
| models and training | 4 | 4 | 48 | 4.9 to 131 |
| runtime and performance | 2 | 2 | 84 | 84 to 85 |
| reinforcement learning | 6 | 4 | 1.29 | 0.78 to 8.1 |

The large ratios are start-up, not computation: `import torch` takes 0.897 s, a Rust binary starts
in under 1 ms. The learners are the real comparison:

| Program | Train Station | PyTorch (threads) | Ratio | Quality TS / PT |
|---|---|---|---|---|
| `ppo` discrete | 53.8 s | 42.0 s (4) | 0.78 | 0.959 / 0.968 |
| `ppo --actions continuous` | 90.8 s | 84.0 s (4) | 0.93 | 0.886 / 0.887 |
| `dqn` | 126.5 s | 168.0 s (1) | 1.33 | 0.971 / 0.946 |
| `td3` | 133.3 s | 337.9 s (1) | 2.54 | 0.853 / 0.876 |
| `sac` | 206.6 s | 259.9 s (8) | 1.26 | 0.859 / 0.843 |

Train Station uses its all-core pool; each twin uses a fixed thread count. Only `ppo` was swept
(1, 4, 8, 24): 4 is best or tied with 8, and 24 threads is 3.8x slower (`dqn` at 24 is 1.8x
slower). `gpu_fusion` was not timed.

To reproduce, build with `cargo build --release -p train-station-examples --bins`, then from
`crates/train-station-examples/pytorch/timing/` run
`TIMING_SCRATCH=<dir> python3 timing_harness.py jobs|startup|run JOB...` (`startup` expects a
compiled Rust hello world at `<dir>/hello`). `analyze.py` then rewrites
[`timing-comparison.csv`](timing-comparison.csv) and writes the full tables to `<dir>/tables.md`.
Use an idle host.

## Why math results are bit-identical

- The CPU math kernels (exponentials, logarithms, trigonometric, hyperbolic, `erf`, GELU, sigmoid,
  SiLU) use plain IEEE operations in a fixed evaluation order and no host libm. Most use no FMA;
  where an F32 kernel does, every path rounds it once.
- So scalar, SSE2, AVX2 and AVX-512 return the same bits, an element's result does not depend on
  which worker computes it, and the operating system's math library plays no part. The one
  exception: F64 `sin`, `cos` and `tan` of finite inputs at or above 2^20 quarter turns call the
  host function. See the module docs in
  [`ops/shared/math/`](../crates/train-station/src/ops/shared/math/).
- This buys reproducible training runs, tests that compare exact bits, and checkpoints whose stored
  values are exact. Whole-run resume is claimed bit for bit only on the same hardware, build and
  thread configuration; see [Numerics](numerics.md).
- The fixed order and wide intermediates cost some per-operation throughput; the release panel in
  [Validation](validation.md) measures these families against LibTorch.

## CPU threading

How many helper threads the CPU runtime uses, and how to narrow it.

| Setting | Effect |
|---|---|
| Default capacity | Detected physical cores (logical when unknown), capped by the process CPU quota; at least one. Teams count the caller; helpers start lazily, unpinned, with 8 MiB stacks |
| Kernel team ceilings | Analytical elementwise and matrix-product schedules stop at 4 workers; packed matrix-product tuning proposals at 8. These are caps, not measured optima |
| `CpuExecutionOptions::with_max_workers(n)` | Narrows a client's team (0 clamps to 1); never widens executor, process or build limits |
| `with_threading(CpuThreading::CallerOnly)` | Runs that client's work on the calling thread and starts no helper, even if `max_workers > 1` |
| `with_preparation(CpuPreparation::Disabled)` | Fused regions read operands directly instead of sharing a padded or packed copy |
| `TuningPolicy::with_trial_workers(Some(n))` | Caps the team of a tuning trial; `None` inherits the client limit |
| `--no-default-features` | Compiles out helper startup and submission; work runs serially. Another crate can re-enable `parallel` |

- Change a live client with `Runtime::reconfigure_cpu_execution(&options)` (or
  `CpuExecutor::reconfigure_client`) and the trial ceiling with `Runtime::set_trial_workers`.
  They validate like registration, fail inside an execution scope, and change nothing on error.
  Issued teams keep their size; cached plans compiled under other limits are not reused.
- Affinity is set at registration through `CpuExecutionOptions` and cannot change live.
- A provider that needs library helpers (`Provider::requires_library_helpers`) is rejected at
  `RuntimeBuilder::install` for a caller-only client or a build without helpers.
- **Fork before first library use.** A child forked after helpers start has no helper threads, and
  submitting a team can wait forever; use `CpuThreading::CallerOnly` in such a child.
