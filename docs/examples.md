# <img src="assets/icons/pipeline.png" height="44" align="absmiddle" alt=""> Examples and learning path

Twenty runnable programs teach Train Station from a first Tensor to a full reinforcement-learning
agent. This page lists every program, shows how to run it, and gives a recommended order for
learning the library.

## Running an example

From a clone of the repository:

```sh
git clone https://github.com/ewhinery8/train-station
cd train-station
cargo run --release -p train-station-examples --bin tensors
```

- **Use `--release`.** Debug builds are many times slower. Every timing in these guides is a
  release build.
- **Each program prints numbered steps** (`step 1:`, `step 2:` ...) and explains what it is doing
  as it goes. Read the output beside the source.
- **Each program checks itself.** It ends by testing what it claims (an accuracy bar, a share of
  the optimum, a bit-exact resume) and exits non-zero if a check fails.
- **`--output DIRECTORY`** sets where a program writes `summary.txt` and any files it saves. The
  default is `<temp>/train-station-examples/<program>`.
- **Every program has a PyTorch twin** under
  [`crates/train-station-examples/pytorch`](../crates/train-station-examples/pytorch) with the same
  steps and prints. Run it from the same section, for example
  `python crates/train-station-examples/pytorch/basics/tensors.py`, in an environment with PyTorch
  installed (CPU is enough). See [PyTorch twins](performance.md#pytorch-twins).

## Learning path

Work through the stages in order. Each stage lists its programs and the guide section to read
alongside them. Stages 1 and 2 take an afternoon; every program in them runs in under a second.

### 1. Tensors and gradients

The core value type and automatic differentiation.

1. [`tensors`](#basics): create, inspect, slice, reduce, index, cast and move Tensors.
2. [`iteration`](#basics): loop over a batch or a sequence with zero-copy views.
3. [`gradients`](#basics): `backward`, accumulation, `detach`, `no_grad` and higher-order
   gradients.
4. [`from_pytorch`](#basics): if you know PyTorch, see every habit mapped to its Train Station
   form, and the behaviours that differ.

Read: [Getting started](getting-started.md) (Tensors, Iteration, Gradients, Coming from PyTorch).

### 2. Models and training

Plain-struct models, losses, optimizers and a complete training loop.

1. [`models`](#models-and-training): write a model by hand, then build an MLP, CNN, GRU and
   transformer from the shared layers.
2. [`losses_and_optimizers`](#models-and-training): the common losses, five optimizers,
   gradient accumulation and clipping.
3. [`training_loop`](#models-and-training): one readable supervised loop with validation and
   early stopping. Run it once per model: `--model mlp`, `cnn`, `gru`, `transformer`.
4. [`save_and_load_tensors`](#basics), then [`save_and_load_models`](#models-and-training):
   persistence, inference artifacts and training checkpoints that resume bit for bit.

Read: [Training](training.md).

### 3. Configure and deploy

What to set, if anything, when your program shares a machine, ships to users or uses threads.

1. [`cargo_features`](#basics): which Cargo features to enable and what each changes.
2. [`runtime_configuration`](#basics): the defaults, worker ceilings and memory pooling.
3. [`threads`](#runtime-and-performance): move work between your own threads, data-parallel
   training and multi-worker inference.

Read: [Getting started](getting-started.md) (Cargo features, Runtime configuration) and
[Performance](performance.md#threads) (Threads).

### 4. Performance

Make a hot step faster and measure it on your machine.

1. [`ease_vs_speed`](#runtime-and-performance): the same step written for ease, with fusion,
   and on a tuned runtime; what the memory pool saves.
2. [`speed_comparison`](#runtime-and-performance): Train Station against PyTorch on common model
   shapes. Run its PyTorch twin on the same machine and compare.
3. [`gpu_fusion`](#runtime-and-performance): one fused CUDA kernel with PTX built ahead of time
   (needs the `cuda` feature and an NVIDIA GPU; otherwise it says so and succeeds).

Read: [Performance](performance.md), [Numerics](numerics.md) and, for GPUs, [CUDA](cuda.md).

### 5. Reinforcement learning

Four complete agents in one shared world. Start with `environments`; each learner then takes one
to four minutes.

1. [`environments`](#reinforcement-learning): the world every agent plays in, its rewards and
   its best possible score.
2. [`dqn`](#reinforcement-learning): discrete moves from a replay buffer.
3. [`ppo`](#reinforcement-learning): on-policy learning, discrete or continuous actions.
4. [`td3`](#reinforcement-learning), then [`sac`](#reinforcement-learning): continuous control
   with two critics.

Read: [Reinforcement learning](reinforcement-learning.md).

### Mastering the library

Once the path is done:

- **Read the source of a program you ran.** Each program is a few hundred lines of plain Rust, and
  the shared models, layers, losses and optimizers it uses are in
  [`crates/train-station-examples/src`](../crates/train-station-examples/src).
- **Change one thing and re-run.** Swap an optimizer in `training_loop`, a preset in `dqn`, or a
  shape in `speed_comparison`; each program's final check tells you whether it still works.
- **Compare with the PyTorch twin** to see what is the same, what differs, and why.
- **Look up operations** in the [API reference](https://docs.rs/train-station) and every supported
  operation and dtype in the [support ledger](support-ledger/README.md).

## All programs

Run any program with `cargo run --release -p train-station-examples --bin <name>`. Times are
typical release-build run times on a 24-core desktop.

### Basics

| Program | What it teaches | Options | Time | Guide |
|---|---|---|---|---|
| `tensors` | Create, inspect, slice, combine, reduce, index, cast and move Tensors; replayable random values; what an error looks like | | < 1 s | [Tensors](getting-started.md#tensors) |
| `iteration` | Loop over a batch or time steps with zero-copy views; stack the results back | | < 1 s | [Iteration](getting-started.md#iteration) |
| `gradients` | Training and inference side by side: leaves, `backward`, `detach`, `no_grad`, higher-order gradients | | < 1 s | [Gradients](getting-started.md#gradients) |
| `from_pytorch` | Each PyTorch idiom, then the working Train Station code | | < 1 s | [Coming from PyTorch](getting-started.md#coming-from-pytorch) |
| `cargo_features` | What `parallel`, `io` and `cuda` change; run it under different feature sets | | < 1 s | [Cargo features](getting-started.md#cargo-features) |
| `runtime_configuration` | The defaults, worker ceilings and memory pool limits | | < 1 s | [Runtime configuration](getting-started.md#runtime-configuration) |
| `save_and_load_tensors` | Save and load in one call, named Tensors, limits for untrusted files, damaged files refused | | < 1 s | [Saving and loading](training.md#saving-and-loading) |

### Models and training

| Program | What it teaches | Options | Time | Guide |
|---|---|---|---|---|
| `models` | A model is a struct and a `forward` method; MLP, CNN, GRU and transformer from shared layers | | < 1 s | [Models](training.md#models) |
| `losses_and_optimizers` | Common losses with hand-checkable numbers, five optimizers, accumulation and clipping | | < 1 s | [Losses and optimizers](training.md#losses-and-optimizers) |
| `training_loop` | A complete supervised loop: minibatches, clipping, AdamW, validation, early stopping, a held-out test | `--model mlp\|cnn\|gru\|transformer` (default `mlp`) | < 1 s | [Training loop](training.md#training-loop) |
| `save_and_load_models` | Inference artifacts, training checkpoints, a bit-exact resume | | < 1 s | [Models and checkpoints](training.md#models-and-checkpoints) |

### Runtime and performance

| Program | What it teaches | Options | Time | Guide |
|---|---|---|---|---|
| `threads` | Use your own threads with Tensors: a loader, data-parallel training, inference | | < 1 s | [Threads](performance.md#threads) |
| `ease_vs_speed` | One step written for ease, with fusion and on a tuned runtime; what the memory pool saves | | < 1 s | [Ease versus speed](performance.md#ease-versus-speed) |
| `speed_comparison` | Operations and training steps at common model shapes, timed for comparison with PyTorch | `--only ops\|training`, `--batch 32\|64` | about 20 s | [Speed comparison](performance.md#speed-comparison) |
| `gpu_fusion` | A fused CUDA kernel and ahead-of-time PTX; needs `--features cuda` | | < 1 s | [GPU fusion](performance.md#gpu-fusion) |

### Reinforcement learning

| Program | What it teaches | Options | Time | Guide |
|---|---|---|---|---|
| `environments` | The shared world: map, rewards, episode ends, baselines and the best possible score | `--preset tiny\|small\|volume` (default `tiny`) | < 1 s | [Environments](reinforcement-learning.md#environments) |
| `dqn` | Double DQN with replay and a target network | `--preset` (default `tiny`) | about 2 min | [DQN](reinforcement-learning.md#dqn) |
| `ppo` | PPO with GAE, discrete or continuous actions | `--actions discrete\|continuous`, `--lambda`, `--preset` | 1–1.5 min | [PPO](reinforcement-learning.md#ppo) |
| `td3` | TD3: an actor, two critics and three guards against over-estimation | `--preset` (default `small`) | about 2 min | [TD3](reinforcement-learning.md#td3) |
| `sac` | Soft Actor-Critic with a learned temperature | `--preset` (default `small`) | about 3.5 min | [SAC](reinforcement-learning.md#sac) |

To run every program in one go (about 11 minutes, most of it the four learners):
`scripts/test-examples.sh`. Add `--cuda` to include `gpu_fusion`.
