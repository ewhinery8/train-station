<p align="center"><img src="assets/hero.jpg" alt="Train Station" width="100%"></p>

# Train Station documentation

Everything you need to use, tune and verify Train Station. API details live in the
[API reference](https://docs.rs/train-station); these guides cover how the pieces fit together.

## Guides

| | Guide | Read it to |
|---|---|---|
| <img src="assets/icons/pipeline.png" width="48" alt=""> | [Examples and learning path](examples.md) | Run every example program, and learn the library in a recommended order |
| <img src="assets/icons/tensor.png" width="48" alt=""> | [Getting started](getting-started.md) | Install, choose features, work with tensors and gradients, map PyTorch code |
| <img src="assets/icons/model.png" width="48" alt=""> | [Training](training.md) | Build models, pick losses and optimizers, write a training loop, save and load |
| <img src="assets/icons/yard.png" width="48" alt=""> | [Reinforcement learning](reinforcement-learning.md) | Run and adapt the DQN, PPO, SAC and TD3 programs |
| <img src="assets/icons/benchmark.png" width="48" alt=""> | [Performance](performance.md) | Measured speed against PyTorch, threads, runtime tuning and GPU fusion |
| <img src="assets/icons/op.png" width="48" alt=""> | [Numerics](numerics.md) | Understand NaN and precision rules, masks, state and mixed precision |
| <img src="assets/icons/kernels.png" width="48" alt=""> | [CUDA](cuda.md) | Set up and use the optional GPU providers |
| <img src="assets/icons/memory.png" width="48" alt=""> | [File formats](file-formats.md) | Read or write the JSON v1 and binary v1 persistence formats |
| <img src="assets/icons/scheduler.png" width="48" alt=""> | [Validation](validation.md) | Check correctness and speed against LibTorch and PyTorch |

## Reference data

| File | Contents |
|---|---|
| [Support ledger](support-ledger/README.md) | Every operation and dtype Train Station supports, generated from the code |
| [Timing comparison](timing-comparison.csv) | Raw timings of each example program against its PyTorch twin |

## Examples

[Examples and learning path](examples.md) lists all 20 programs with their options and run times,
and the order to work through them. Every guide also links to its programs in
[`crates/train-station-examples/src/bin`](../crates/train-station-examples/src/bin), each with a
PyTorch twin in [`crates/train-station-examples/pytorch`](../crates/train-station-examples/pytorch).
Run one with:

```sh
cargo run --release -p train-station-examples --bin <name>
```
