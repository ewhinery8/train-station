# PyTorch twins of the Train Station examples

Every program in `crates/train-station-examples/src/bin/<track>/<name>.rs` has a matching
single-file PyTorch script here: `pytorch/<track>/<name>.py`. Open the two side by side. A twin
has the same numbered `step N:` prints, the same data recipe, model sizes, hyperparameters and
budgets, and the same final check as the Rust program; it uses ordinary PyTorch
(`nn.Module`, `torch.optim`, `torch.save` with `weights_only=True`) rather than a transliteration.

```sh
.venv/bin/python crates/train-station-examples/pytorch/<track>/<name>.py [options]
```

The `.venv` is the PyTorch comparator environment described in
[`crates/train-station-validation/README.md`](../../train-station-validation/README.md#reproduce-the-python-environment) (torch 2.14, CPU is enough;
CUDA steps print `skipped: <reason>` when no device is usable).

| Track | Twins |
|---|---|
| basics | `tensors`, `iteration`, `gradients`, `from_pytorch`, `runtime_configuration`, `cargo_features`, `save_and_load_tensors` |
| models_and_training | `models`, `losses_and_optimizers`, `training_loop`, `save_and_load_models` |
| runtime_and_performance | `threads`, `ease_vs_speed`, `gpu_fusion` |
| reinforcement_learning | `environments`, `dqn`, `ppo`, `td3`, `sac` (they share `world.py`) |

## What is the same and what differs

- **Same:** steps, prints, shapes, sizes, budgets, seeds, acceptance bars, and (for
  reinforcement learning) the world itself: `world.py` ports the Train Station generator
  bit-for-bit, so the map, the held-out episodes, the optimum and the random baseline equal the
  Rust program's.
- **Differs:** the random streams of data generators and learners (torch's generator, not Train
  Station's), so losses, curves and byte sizes differ in the digits. Each twin says so once in its
  docstring and sets its own thresholds from measured runs.
- **Not comparable:** features with no PyTorch counterpart (Cargo features, `Runtime::compile`
  fusion, the memory pool, deferral policy) are marked `PyTorch: no equivalent, closest is X`
  in the print, and the twin runs the closest honest equivalent.
- **One shared module:** the reinforcement-learning twins import `world.py` (about 1,350 lines:
  environment, evaluation, optimum, reporting) instead of repeating it in five files. It is the
  only import between twins.

## Where the two libraries behave differently (each shown by running both programs)

- An in-place update on a view writes through to the base tensor in PyTorch; in Train Station a
  Tensor is an immutable snapshot, so the update rebinds only the view's handle.
- `.to(torch.int64)` truncates silently; a Train Station float-to-integer cast refuses a value
  such as `2.9` unless you choose `CastMode::Truncate`.
- `torch.save` keeps `requires_grad`; Train Station files store dtype, shape and exact bits only.
- A flipped payload byte loads without error through `torch.load` (only `zipfile.testzip()`
  names it); Train Station refuses a damaged binary file.
- The same seeded matmul gives different bits at 24 and at 1 thread in PyTorch (the twin checks
  repeatability at one thread count instead).

Timing comparisons of the two sets of programs (release builds, one idle host, with the
raw per-run numbers) are in [`docs/tutorials/timing_comparison.md`](../../../docs/tutorials/timing_comparison.md).
