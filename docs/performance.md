# <img src="assets/icons/benchmark.png" height="44" align="absmiddle" alt=""> Performance

Measured speed against PyTorch and LibTorch, and how to use your own threads with Tensors, trade
ease for speed, run a fused GPU chain and compare the example programs with their PyTorch twins.

## At a glance

| Topic | When to read it | Run |
|---|---|---|
| [Results](#results) | what is faster or slower than PyTorch today, on the same cores and at the defaults, and how it was measured | `speed_comparison` |
| [Threads](#threads) | a loader thread, data-parallel training or multi-worker inference | `cargo run --release -p train-station-examples --bin threads` |
| [Ease versus speed](#ease-versus-speed) | a hot step worth fusing, a shared machine, or what the memory pool saves | `cargo run --release -p train-station-examples --bin ease_vs_speed` |
| [Speed comparison](#speed-comparison) | Train Station against PyTorch on BERT-base, GPT-2 small, ResNet, ImageNet and SAC/TD3 shapes, operations and training steps | `cargo run --release -p train-station-examples --bin speed_comparison` |
| [GPU fusion](#gpu-fusion) | one fused CUDA kernel, PTX shipped ahead of time | `cargo run --release -p train-station-examples --features cuda --bin gpu_fusion` |
| [PyTorch twins](#pytorch-twins) | the same program in PyTorch, side by side | `.venv/bin/python crates/train-station-examples/pytorch/<section>/<name>.py` |
| [Timing comparison](#timing-comparison) | measured wall-clock against the twins | [`timing-comparison.csv`](timing-comparison.csv) |

Always time release builds. Runtime knobs (worker ceilings, memory policy) are covered in
[Getting started](getting-started.md).

## Results

<p align="center"><img src="assets/charts/headline.png" width="820" alt="Speedup over PyTorch on the same 4 CPU cores for core operations and an MLP training step, and full reinforcement-learning runs at default settings."></p>

**Setup.** Intel Core Ultra 9 275HX (24 cores of two classes, AVX2, no AVX-512), 31 GiB, Ubuntu
24.04.3 on WSL2, idle host. Train Station 0.4.0, release profile (`lto = "thin"`, default target
CPU; SIMD kernels are chosen at run time), rustc 1.98.1. PyTorch 2.14.0 CPU (eager) on Python
3.12.3. Speedup is PyTorch's time divided by Train Station's: above 1 means Train Station is
faster. Operations and training steps measured 2026-12-12, reinforcement learning 2026-12-09.

### Operations and training steps

The [`speed_comparison`](#speed-comparison) example and its PyTorch twin, F32: eleven core
operations at BERT-base, GPT-2 small, ResNet, ImageNet and SAC/TD3 shapes (forward + backward) and
MLP and transformer training steps at batches 32 and 64. Each figure is the median of three
alternating process runs per side; each run reports the median of at least one second of calls.
**4 cores each:** both processes pinned to CPUs 0–3 (`taskset -c 0-3`, PyTorch
`OMP_NUM_THREADS=4`). **Defaults:** each library as installed (Train Station sizes its teams by the
work and leaves a quarter of the 24 cores free; PyTorch uses 24 threads).

- **Core for core, Train Station averages 1.1× PyTorch's speed** (geometric mean) and is faster on
  10 of the 15 workloads. At each library's defaults on all 24 cores it averages 0.8×.
- **Faster on both budgets:** attention and causal attention (1.5–2.0×) and MLP training steps
  (1.7–1.9×).
- **Faster core for core:** the SAC/TD3 and BERT-base projection linear layers, softmax,
  cross-entropy and 3×3 convolution.

Run `speed_comparison` and its twin to see every figure on your own machine.

### Where Train Station is slower today

We have identified operations that are slower than PyTorch today, and we are improving them in
the coming releases. Every release targets the slowest operations first and keeps refining the
kernels. The ones you are most likely to meet:

- **Layer norm.** It accumulates its statistics in F64 in a fixed order, so every SIMD level and
  thread count gives the same bits
  ([Why math results are bit-identical](#why-math-results-are-bit-identical)); PyTorch accumulates
  in F32.
- **GELU and other transcendental elementwise functions** (`tanh`, `exp`).
- **Large matrix multiplies, wide linear layers and convolutions on all cores.** Core for core they
  are close to PyTorch or ahead; PyTorch's vendor-tuned kernels scale further across a whole
  machine. This also makes transformer training steps slower at the defaults.
- **Some convolution shapes:** deep, strided and depthwise convolutions and the 7×7 stem.
- **Reductions over one very long vector** (`sum` of millions of elements), which do not yet scale
  with workers.

Found a slow operation or shape?
[Report it](https://github.com/ewhinery8/train-station/issues/new?template=feature_request.yml)
through the feature request form (kind: Performance) and include the shape, dtype and your timing.

### Reinforcement learning and start-up

Whole training runs, start to finish, at default settings: TD3 2.5×, DQN 1.3×, SAC 1.3× faster;
PPO 0.8–0.9×. Details and every program pair: [Timing comparison](#timing-comparison). `import
torch` takes 0.85 s; a Rust binary starts in under 1 ms.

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
large kernels on their own; `runtime::CpuThreading::CallerOnly` forbids them.

| Type | Crosses threads as | Carries |
|---|---|---|
| `Transfer` (`tensor.transfer()`, `packet.receive()`) | an immutable, completed value | values and layout; payload bytes shared, not copied; no gradient history |
| `gradtrack::GradientWork`, `gradtrack::GradientBatch` | a sendable work item and its result | parameter values out, boundary gradients back |
| `gradtrack::GradientMerge` | stays on the owner thread | the graph; `GradientMerge::backward_all` consumes it |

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
| (b) fast | fused `layer_norm`, and the tail as a `plan::Fusion` compiled once with `plan::Specialization::Exact` |
| (c) tuned | (b) on a runtime with `runtime::CpuExecutionOptions::with_max_workers(workers / 2)` and `memory::MemoryPolicy::bounded` |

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
system. Both runtimes reach the same loss. Three release runs on an idle 24-core WSL2 host (Intel
Core Ultra 9 275HX), 2026-12-12; ms per step, 10 warm-up steps, 50 timed:

| Runtime | Median | Buffer requests reused | New system allocations in 50 steps |
|---|---|---|---|
| pooled (default) | 0.61–0.64 | 99.9% | 7–9 |
| ready cache 0 bytes | 1.13–1.32× the pooled median | 0% | 7,008–7,014 |

The counters are the stable result: after warm-up the pool serves almost all of the roughly 140
buffer requests per step from memory it already holds. On this small step that saves 11–24% of the
time, and the pooled step was faster in every run. The times are indicative, not a benchmark. The
PyTorch twin has no CPU pool to switch off. It times the same step once: median 0.68–0.73 ms, min
0.64–0.66 ms. Its 24-thread default pool is sensitive to other load on the host, so read its
minimum. Source:
[`ease_vs_speed.rs`](../crates/train-station-examples/src/bin/runtime_and_performance/ease_vs_speed.rs).
PyTorch twin:
[`ease_vs_speed.py`](../crates/train-station-examples/pytorch/runtime_and_performance/ease_vs_speed.py).

## Speed comparison

Operations and training steps at the shapes of BERT-base, GPT-2 small, ResNet, ImageNet and SAC/TD3
models. Run the program and its PyTorch twin on the same machine and compare them line by line. F32
on the CPU, the default runtime and the default `torch` intra-op threads; each side prints its
thread count.

| Part | Items |
|---|---|
| Operations: one call is forward, `sum` (cross entropy: its mean) and backward, then the gradients cleared | `linear-rl` [256, 256], 256 → 256 (SAC/TD3); `linear-proj` [32, 128, 768], 768 → 768 and `linear-ffn` 768 → 3072 (BERT-base); `matmul-1024`; `attention` q, k, v [32, 12, 128, 64]; `attention-causal` [8, 12, 512, 64]; `layer-norm` [32, 128, 768]; `softmax` [32, 12, 128, 128]; `gelu` [32, 128, 3072], erf form; `cross-entropy` [256, 1000]; `conv2d` [32, 64, 56, 56], 3 × 3, 64 channels, padding 1 (ResNet stage 1) |
| Training: one step is forward, cross entropy, backward and one AdamW update (lr 1e-3, weight decay 0.01), batches 32 and 64 | `mlp` 64 → 256 → 256 → 3 with ReLU; `transformer` [B, 64 tokens, 64 features] → 256 wide, 2 pre-norm encoder blocks (4 heads, feed-forward 1024, tanh GELU), final layer norm, mean over tokens → 3 classes |

- Both sides call the same fused operations (`linear`, `matmul`, `scaled_dot_product_attention`,
  `layer_norm`, `softmax`, `gelu`, `cross_entropy`, `conv2d`). Train Station realizes the loss,
  every gradient and every updated parameter inside the timer.
- Up to 10 warm-up calls, then timed calls until they total one second and at least 5 ran. Each
  item prints `host: <name> <shape> median <ms> min <ms> calls <n>`, the same lines in the same
  order on both sides. A debug build makes one call of each.
- `--only ops|training` and `--batch 32|64` narrow a run. Use an idle host and the release profile.

Source:
[`speed_comparison.rs`](../crates/train-station-examples/src/bin/runtime_and_performance/speed_comparison.rs).
PyTorch twin:
[`speed_comparison.py`](../crates/train-station-examples/pytorch/runtime_and_performance/speed_comparison.py).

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
slower). `gpu_fusion` and `speed_comparison` were not timed.

To reproduce, build with `cargo build --release -p train-station-examples --bins`, then from
`crates/train-station-examples/pytorch/timing/` run `TIMING_SCRATCH=<dir> python3 timing_harness.py
jobs|startup|run JOB...` (`startup` expects a compiled Rust hello world at `<dir>/hello`).
`analyze.py` then rewrites [`timing-comparison.csv`](timing-comparison.csv) and writes the full
tables to `<dir>/tables.md`. It replaces the CSV only with a complete run and never over uncommitted
edits; `git checkout -- docs/timing-comparison.csv` restores the published file. Use an idle host.

## Why math results are bit-identical

- The CPU math kernels (exponentials, logarithms, trigonometric, hyperbolic, `erf`, GELU, sigmoid,
  SiLU) use plain IEEE operations in a fixed evaluation order and no host libm. Most use no FMA;
  where an F32 kernel does, every path rounds it once.
- So scalar, SSE2 and AVX2 return the same bits, an element's result does not depend on
  which worker computes it, and the operating system's math library plays no part. The
  exceptions call the host function, so their last bits can differ between operating systems:
  F64 `sin`, `cos` and `tan` of finite inputs at or above 2^20 quarter turns, F64 `pow` with a
  general exponent, and the component functions of complex `asin`, `atan`, `tan`, `tanh` and the
  other complex functions. See the module docs in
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
| Kernel team sizes | A team grows with the work. Every kernel offers 1, 2 and 4 workers under its own grain. Elementwise, fused and row-wise (softmax-class) kernels also take 8 workers when every worker sees 4 MiB of issued traffic, as a one-column matrix product (matrix-vector) does when every worker sees 4 MiB of its left operand. Attention and F32 and F64 matrix products with more than one output column (`matmul`, `bmm`, `linear` and the products of their backward passes) take the widest of 8, 16 or 32 workers that leaves every worker 4 Mi flops. A team above four leaves a quarter of the client limit free, so it needs a limit of at least 10. Convolution, reductions, copies and half and integer matrix products stop at 4. Automatic tuning also measures the machine's other worker classes up to 8 workers for matrix products, and keeps one that is faster. The shares are measured on one 24-core host of two core classes, not tuned per machine |
| `runtime::CpuExecutionOptions::with_max_workers(n)` | Narrows a client's team (0 clamps to 1); never widens executor, process or build limits |
| `with_threading(CpuThreading::CallerOnly)` | Runs that client's work on the calling thread and starts no helper, even if `max_workers > 1` |
| `with_preparation(runtime::CpuPreparation::Disabled)` | Fused regions read operands directly instead of sharing a padded or packed copy |
| `runtime::TuningPolicy::with_trial_workers(Some(n))` | Caps the team of a tuning trial; `None` inherits the client limit |
| `--no-default-features` | Compiles out helper startup and submission; work runs serially. Another crate can re-enable `parallel` |

- Change a live client with `Runtime::reconfigure_cpu_execution(&options)` (or
  `runtime::CpuExecutor::reconfigure_client`) and the trial ceiling with
  `Runtime::set_trial_workers`. They validate like registration, fail inside an execution scope,
  and change nothing on error. Issued teams keep their size; cached plans compiled under other
  limits are not reused.
- Affinity is set at registration through `CpuExecutionOptions` and cannot change live.
- A provider that needs library helpers (`runtime::Provider::requires_library_helpers`) is rejected
  at `RuntimeBuilder::install` for a caller-only client or a build without helpers.
- **Fork before first library use.** A child forked after helpers start has no helper threads, and
  submitting a team can wait forever; use `CpuThreading::CallerOnly` in such a child.
