# Timing comparison: Train Station examples against their PyTorch twins

Raw per-run numbers: [`timing_comparison.csv`](timing_comparison.csv) (seconds rounded to 0.1 ms,
so a millisecond-scale median or ratio recomputed from it can differ from the tables below by about
1%). Twins: [`crates/train-station-examples/pytorch/`](../../crates/train-station-examples/pytorch/README.md).

## Purpose and summary

Each Train Station example program (release build) was timed against its PyTorch twin, one
process per run, on one idle host, CPU only. What was measured is the wall-clock of the whole
process from launch to exit. What was not measured: GPU runs (`gpu_fusion` has no CPU run), kernel
throughput in isolation, memory use, other hardware, or other thread counts for most twins.

Honest reading:

- **The 7 basics, 4 models and training programs and 2 runtime programs finish in 5 ms to 0.4 s
  in Train Station and in 0.9 to 2.8 s in PyTorch. Most of that gap is not computation.** A bare
  `python -c "import torch"` takes 0.90 s on this host; a Rust binary starts in under 1 ms. Ratios of
  50 to 430 for the basics programs are interpreter and library start-up, not a speed-up of the same
  work. The "startup-corrected" table removes `import torch` and still leaves Train Station ahead,
  but by 1.5 to 20 times for most programs (outliers explained below).
- **The five reinforcement-learning programs are the real comparison** (42 s to 5.6 min, start-up
  is under 1%). Train Station is faster on `td3` (2.5x), `dqn` (1.33x), `sac` (1.26x) and slower on
  `ppo` (PyTorch 1.28x faster discrete, 1.08x faster continuous). The twins use 1, 4 or 8 threads;
  Train Station uses its own all-core pool.
- Both sides exited 0 in every run and reached comparable quality (table), with different random
  streams after the world.

## Machine

| item | value |
|---|---|
| CPU | Intel Core Ultra 9 275HX, 24 cores, 1 thread per core |
| RAM, OS | 31 GiB, Ubuntu 24.04.3 on WSL2 (kernel 6.6.87.2) |
| Toolchain | rustc 1.98.1, `cargo build --release -p train-station-examples --bins` (15 m 39 s, only `train-station-examples` recompiled; 18 binaries) |
| PyTorch | 2.14.0+cu132, Python 3.12.3, CPU path, `.venv` from `crates/train-station-validation/python/requirements.txt` |
| Date | 2026-12-09 |
| Load | 1-minute load average at the start of each of 24 batches: 0.42 to 1.47 (all under 1.5); instantaneous CPU busy share before every run under 8% (max 6.0%); after batches 0.7 to 24 (a batch's own all-core runs; the next run waits for idle) |

The harness waits for an instantaneous idle CPU before each run, not only the 1-minute average, because the average stays high for minutes after an all-core run. Unrelated daemons on the host (Docker, an editor server) used under 1% CPU.

## Method and fairness

- One Python harness (`crates/train-station-examples/pytorch/timing/timing_harness.py`) runs `subprocess.run` with
  `time.perf_counter` around it, stdout and stderr to a file, `--output` to a scratch directory.
  Rust: `target/release/<bin>`; PyTorch: `.venv/bin/python crates/train-station-examples/pytorch/<track>/<name>.py`,
  both with default arguments. RL: `ppo` twice (discrete, and `--actions continuous` on both sides).
- Alternating runs Rust, PyTorch, Rust, ... Repetitions by size of the first (probe) pair:
  under 10 s: probe discarded, 10 measured; 10 to 60 s: probe discarded, 5 measured; over 60 s: probe counted,
  3 measured, no warm-up. Reported: median (min to max). Ratio is PyTorch median over Train Station median.
- Fixed costs, median of 10 after one discarded: `python -c "import torch"` 0.897 s (0.870 to 0.913);
  `python -c pass` 7.9 ms; a Rust hello-world 0.7 ms; `/bin/true` 0.6 ms.
- Same host and idle conditions, both CPU: Train Station F32 on its own all-core pool; torch CPU with
  the thread counts hard-coded in each twin (ppo 4, dqn 1, td3 1, sac 8; other twins keep the torch
  default of 24). Random streams differ after the world, so curves and qualities differ in the
  digits; quality is shown for both.
- Work is the same by construction (same steps, sizes, budgets), with two visible exceptions:
  `training_loop` Train Station ran 30 epochs, the twin early-stopped after 18; `ease_vs_speed` and
  `from_pytorch` twins include a `torch.compile` first call (about 0.7 s and more in-process).

## Results

Train Station (TS) and PyTorch (PT): median (min to max). Ratio = PT / TS; "faster" is the one with the
smaller time. All exits 0.

### basics (10 measured runs each, after 1 warm-up)

| example | TS | PT | ratio | faster | notes |
|---|---|---|---|---|---|
| tensors | 6.7 ms (6.0 to 8.2) | 1.01 s (0.99 to 1.03) | 152 | TS | startup-dominated |
| iteration | 5.0 ms (4.4 to 14.3) | 0.92 s (0.91 to 0.97) | 184 | TS | startup-dominated |
| gradients | 7.5 ms (6.3 to 8.4) | 0.95 s (0.92 to 0.99) | 126 | TS | startup-dominated |
| from_pytorch | 6.4 ms (6.0 to 24.5) | 2.75 s (2.64 to 2.83) | 428 | TS | 1.85 s of PT beyond `import torch`, the `torch.compile` step is one visible part; not further attributed |
| runtime_configuration | 21.5 ms (20.6 to 23.3) | 1.09 s (1.06 to 1.12) | 51 | TS | startup-dominated |
| cargo_features | 14.2 ms (13.2 to 23.4) | 0.94 s (0.91 to 0.98) | 66 | TS | startup-dominated |
| save_and_load_tensors | 5.6 ms (4.7 to 7.3) | 0.91 s (0.90 to 0.96) | 163 | TS | startup-dominated |

### models and training (10 measured runs each, after 1 warm-up)

| example | TS | PT | ratio | faster | notes |
|---|---|---|---|---|---|
| models | 11.9 ms (9.9 to 22.7) | 0.95 s (0.94 to 1.08) | 80 | TS | startup-dominated |
| losses_and_optimizers | 13.5 ms (12.7 to 15.4) | 1.76 s (1.70 to 1.80) | 131 | TS | 0.86 s beyond `import torch`, not attributed |
| save_and_load_models | 0.40 s (0.38 to 0.42) | 1.94 s (1.89 to 2.03) | 4.9 | TS | real work (CNN, 2 epochs, checkpoints); first epoch accuracy 1.000 vs 0.984 |
| training_loop (mlp) | 0.12 s (0.11 to 0.13) | 1.82 s (1.76 to 3.84) | 15 | TS | TS 30 epochs, PT early-stopped at 18; test accuracy 0.973 vs 0.941 (bar 0.9) |

### runtime and performance (10 measured runs each, after 1 warm-up)

| example | TS | PT | ratio | faster | notes |
|---|---|---|---|---|---|
| threads | 10.8 ms (9.2 to 13.5) | 0.91 s (0.85 to 1.02) | 85 | TS | startup-dominated |
| ease_vs_speed | 33.8 ms (32.5 to 36.2) | 2.83 s (2.67 to 3.33) | 84 | TS | PT includes a 0.7 s `torch.compile` first call; the programs' own per-run medians (ms, median of 11 runs) are equal: ease 0.117 vs 0.121, fast 0.088 vs 0.088, tuned 0.089 vs 0.092 |

`gpu_fusion`: not timed (needs the `cuda` feature, which would recompile the core; its twin ran on the GPU).

### reinforcement learning

| example | TS | PT (shipped threads) | ratio | faster | runs | quality TS / PT |
|---|---|---|---|---|---|---|
| environments (tiny) | 0.14 s (0.13 to 0.14) | 1.10 s (1.06 to 1.14) | 8.1 | TS | 10 | no learner; startup-dominated |
| ppo discrete (tiny) | 53.8 s (53.4 to 54.5) | 42.0 s (41.9 to 45.6) | 0.78 | PT | 5 | ratio 0.959 / 0.968 |
| ppo continuous (small) | 90.8 s (90.2 to 91.9) | 84.0 s (83.9 to 85.7) | 0.93 | PT | 3 | ratio 0.886 / 0.887 |
| dqn (tiny, PT 1 thread) | 126.5 s (126.3 to 133.0) | 168.0 s (166.2 to 171.8) | 1.33 | TS | 3 | 0.971 / 0.946 of optimal return |
| td3 (small, PT 1 thread) | 133.3 s (132.9 to 135.2) | 337.9 s (337.0 to 338.8) | 2.54 | TS | 3 | ratio 0.853 / 0.876 |
| sac (small, PT 8 threads) | 206.6 s (206.1 to 222.2) | 259.9 s (258.9 to 273.5) | 1.26 | TS | 3 | ratio 0.859 / 0.843 |

TS's third `sac` run (222 s) started with 6% background CPU use, the highest of any run. Only the
`tiny` preset of `environments` was timed (the `small` and `volume` presets were not).

### Startup-corrected view (sub-10 s programs)

Subtracting the measured `import torch` (0.897 s) from PyTorch and Rust's hello-world (0.7 ms) from Train
Station, and dividing: tensors 19, iteration 6, gradients 7, runtime_configuration 9, cargo_features 3.3,
save_and_load_tensors 3.5, models 5, threads 1.6, environments 1.5, save_and_load_models 2.6,
training_loop 7.7, losses_and_optimizers 68, ease_vs_speed 58, from_pytorch 326. This is an indicative
split, not a speed-up: Python's own start (7.9 ms) and the PyTorch work are mixed in the remainder, and
the last three include PyTorch compile or setup costs. Treat anything under about 10 as "equal within what
start-up hides".

### Aggregate (from the tables above)

| track | programs | TS faster | PT faster | median ratio | range |
|---|---|---|---|---|---|
| basics | 7 | 7 | 0 | 152 | 51 to 428 |
| models and training | 4 | 4 | 0 | 48 | 4.9 to 131 |
| runtime and performance | 2 | 2 | 0 | 84 | 84 to 85 |
| reinforcement learning | 6 | 4 | 2 | 1.29 | 0.78 to 8.1 |
| all | 19 | 17 | 2 | 66 | 0.78 to 428 |

Excluding the 14 sub-10 s examples whose ratio is mostly start-up, the five learning programs
(ppo x2, dqn, td3, sac) give: TS faster 3, PT faster 2, median ratio 1.26.

## PyTorch thread count (one full run each, `ppo.py` discrete)

| threads | 1 | 4 (shipped) | 8 | 24 |
|---|---|---|---|---|
| seconds | 81.6 | 43.7 (5 runs: 41.9 to 45.6) | 44.7 | 159.2 |

The shipped 4 is best or tied with 8 (within the run-to-run range); 1 thread is 1.9x slower and 24
threads 3.8x slower. Other twins, one run at 24 threads: `dqn` 304 s against 168 s at the shipped 1
thread (1.8x slower; quality 0.966 against 0.946). The `td3 --threads 24` run was stopped after
about 31 minutes without finishing (no result; shipped 1 thread finishes in 338 s). `sac --threads 24` and
`ppo --actions continuous --threads 24` were never started. So 24 PyTorch threads is not usable for
these small update steps on this host, and the shipped counts (1 to 8) are not a handicap on an idle
host: only `ppo` was swept over {1, 4, 8, 24}; for `dqn`, `td3`, `sac` and `ppo` continuous the best of
{1, 4, 8} was not measured.

## Not timed

`gpu_fusion` (CUDA); `environments --preset small|volume`; `training_loop --model cnn|gru|transformer`
(only the default `mlp`); thread sweeps beyond those above. Nothing failed: 0 non-zero exits in 349
recorded runs.

## How to reproduce

```sh
cargo build --release -p train-station-examples --bins
# for each program, alternating, from the workspace root (output directories are scratch):
target/release/<name> [--actions continuous] --output /tmp/out-rust
.venv/bin/python crates/train-station-examples/pytorch/<track>/<name>.py [--actions continuous] --output /tmp/out-py
# PyTorch thread sweep:
.venv/bin/python crates/train-station-examples/pytorch/reinforcement_learning/ppo.py --threads 1
# start-up cost:
.venv/bin/python -c "import torch"
```

The harness and the table generator are in `crates/train-station-examples/pytorch/timing/`:
`TIMING_SCRATCH=<dir> python3 timing_harness.py jobs|run JOB...|startup` appends to
`<dir>/results.jsonl` (`startup` expects a compiled Rust hello world at `<dir>/hello`), then
`analyze.py` rewrites `docs/tutorials/timing_comparison.csv` and writes the tables to
`<dir>/tables.md`. Or time each command from launch to exit with `time.perf_counter` around
`subprocess.run`, on an idle host (check `uptime`; no builds or tests running), with the repetitions
above. Printed `host: elapsed` figures agree with the wall-clock to within 2 s.
