# Ease versus speed

## Purpose

You serve one step of a transformer-style block at a fixed batch size: normalize, feed forward, then
`(x + update) * gate`. This guide writes that step three ways and compares them on counters and on
time:

- **(a) Ease.** Plain Tensor calls with the defaults, and the readable composition
  `layer_norm_composed` (mean, variance, `rsqrt` as separate Tensors).
- **(b) Fast.** The fused library operation `layer_norm` (one pass, no stored intermediates), and
  the residual add and gate defined as a `Fusion` and compiled once for the serving shape.
- **(c) Tuned.** Variant (b) on a runtime configured with the guidance of
  [Runtime configuration](../basics/runtime_configuration.md): a worker ceiling that leaves room for other
  request threads and a ready cache that holds the working set.

Start with (a). Move to (b) when the step is hot, and to (c) when you share the machine. The
defaults are portable; the tuned numbers are examples, derived from this machine's worker
capacity, not recommendations.

PyTorch version: [`pytorch/runtime_and_performance/ease_vs_speed.py`](../../../crates/train-station-examples/pytorch/runtime_and_performance/ease_vs_speed.py)

## Prerequisites

[Tensors](../basics/tensors.md), [Models](../models_and_training/models.md)
(fused against composed normalization) and [Runtime configuration](../basics/runtime_configuration.md).

## Shapes

| Name | Shape | dtype |
|---|---|---|
| `input`, `gate`, result | `[64, 256]` | F32 |
| `first` weight, bias | `[512, 256]`, `[512]` | F32 |
| `second` weight, bias | `[256, 512]`, `[256]` | F32 |

## Steps

1. **Ease.** `layer_norm_composed(x, gain, shift)`, then `relu(linear)`, `linear`, then
   `x.add(&update)?.mul(&gate)`. `measure` runs the step: ten warm-up runs are discarded, fifty are
   timed with `std::time::Instant`, and each run is realized (`eval`) inside the timer and read
   (`item`) after it stops, so deferred work cannot be skipped. It also records one run's kernel
   dispatches (`selected_paths`), the plan-cache hits and pool misses over the timed runs, and the
   pool's backing charge.
2. **Fast.** `Fusion::builder` defines `(activations + update) * gate` over `[batch, 256]` (the batch
   axis is a runtime extent), and `compile` with `Specialization::Exact` reads only the layouts of the
   serving shape: nothing runs. The block calls `layer_norm` and `executable.apply`. A batch of 5
   rows does not match the compiled layout, so `explain` reports `Fallback` with miss `Layout` and the
   plain calls run: slower to start, never wrong. A tracked input (one that requires a gradient) is
   never detached; the result trains and its gradient equals the plain calls (checked by
   `tests/compiled_fusion.rs`).
3. **Tuned.** The same code on `Runtime::builder()` with `with_max_workers(workers / 2)` and
   `MemoryPolicy::bounded(64 MiB, 32 MiB).with_retention(Fixed)`. Tensors belong to the runtime that
   built them, so the block is rebuilt there.
4. **Same block.** The three outputs agree to a relative `1e-4` (they differ in rounding order, not
   in the function). Fast and tuned run the same fused code and match exactly here.
5. **Counters and timing.** One table. `kernels` is the dispatch count of one run: the fused
   normalization and the compiled tail replace many small kernels with few. `plan hits` stays 0:
   the held executable is applied directly, with no cache lookup. `pool miss` counts new pool
   acquisitions over the timed runs.

## Timing rules

Lines that start with `host:` depend on this machine and the build profile, and nothing asserts on
them. The program prints the profile it runs from (the executable's directory: `release`, or `perf`
for the repository's faster iteration profile, `[profile.perf]` in the root `Cargo.toml`). Run it with `--release`; a
debug build prints a note, discards one run, times three, and its numbers mean nothing. Compare a
few `perf` rows against `release` before relying on that profile. Report the median and a spread,
never one run, and run on an otherwise idle machine.

## Run

```sh
cargo run --release -p train-station-examples --bin ease_vs_speed
```

## Expected output

The counts are fixed by the code; the `host:` rows are one `--release` run on a 24-thread WSL2 host
while other agents compiled on two of its cores (about 2.6 load). The program times a step in
milliseconds: 10 warm-up runs, then the median, minimum and standard deviation of 50. Over three
consecutive runs the medians were stable: ease 0.117, 0.118 and 0.121 ms, fast 0.089, 0.091 and 0.090
ms, tuned 0.088, 0.090 and 0.094 ms. The standard deviation is not: an occasional slow run (another
process taking a core) raised it from 0.005 to 0.077 ms, so read the median and the minimum. The
step is about 0.1 ms, so fast and tuned differ by less than the run-to-run noise here; the counters
(13 kernels against 5) are the stable result.

```text
host: build profile release; timings depend on this machine
step 1: (a) ease, the readable composition, default runtime
step 2: (b) fast, fused normalization and a compiled tail
another batch size (5 rows): Fallback, miss Some(Layout), equals the plain calls: true
step 3: (c) tuned, (b) with 12 workers per call, 32 MiB ready
step 4: the variants compute the same block
largest relative difference: ease against fast 2.8e-6, fast against tuned 0.0e0 (limit 1e-4)
step 5: 10 warm-up runs discarded, 50 timed (ms)
host: name     median      min      std  kernels plan hits pool miss pool MiB
host: ease      0.118    0.111    0.007       13         0         4        3
host: fast      0.091    0.087    0.059        5         0         1        3
host: tuned     0.090    0.087    0.005        5         0         2        3
kernels: dispatches of one run; plan hits and pool misses: counted over the timed runs
artifacts: summary.txt
```

## Next

[GPU fusion](gpu_fusion.md) (needs a CUDA device), or the [tutorial index](../README.md).
