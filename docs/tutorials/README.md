# Train Station tutorials

Executable guides for building and training with Tensors. Every program lives in
`crates/train-station-examples/src/bin/<track>/` and has one guide in
`docs/tutorials/<track>/` with the same name. Programs run on F32 CPU, need no download and no
optional hardware (except `gpu_fusion`), use fixed seeds, and finish within a fixed work budget.
Each program and its guide take 5 to 15 minutes to read.

## I want to ...

| I want to ... | Run this |
|---|---|
| learn the Tensor basics (create, view, broadcast, reduce, index, cast) | `tensors` |
| loop over a batch or a sequence without copying | `iteration` |
| get gradients, switch them off for inference, update a parameter | `gradients` |
| translate what I know from PyTorch | `from_pytorch` |
| configure memory and threads | `runtime_configuration` |
| choose Cargo features | `cargo_features` |
| build an MLP, CNN, GRU or transformer | `models` |
| pick a loss and an optimizer, accumulate and clip gradients | `losses_and_optimizers` |
| train a model end to end with validation and early stopping | `training_loop` |
| save and load tensors (JSON, binary, named archives) | `save_and_load_tensors` |
| save a model or resume training exactly | `save_and_load_models` |
| use my own threads with Tensors, or serve with a compiled function | `threads`, `ease_vs_speed` |

```sh
cargo run --release -p train-station-examples --bin tensors
```

## PyTorch twins

Every program has a single-file PyTorch twin in
[`crates/train-station-examples/pytorch/`](../../crates/train-station-examples/pytorch/README.md)
with the same steps and checks, for side-by-side comparison.
Wall-clock timings of each program against its twin are in [Timing comparison](timing_comparison.md).

## Reading order

Follow each track in order; every guide names its prerequisites and its next guide.

### Basics and setup

| Guide | Program | Needs |
|---|---|---|
| [Tensors](basics/tensors.md) | `tensors` | nothing |
| [Iteration](basics/iteration.md) | `iteration` | Tensors |
| [Gradients](basics/gradients.md) | `gradients` | Tensors |
| [Save and load tensors](basics/save_and_load_tensors.md) | `save_and_load_tensors` | Tensors, Gradients |
| [From PyTorch](basics/from_pytorch.md) | `from_pytorch` | Tensors, Gradients |
| [Runtime configuration](basics/runtime_configuration.md) | `runtime_configuration` | Tensors, Gradients |
| [Cargo features](basics/cargo_features.md) | `cargo_features` | Tensors |

### Models and training

| Guide | Program | Needs |
|---|---|---|
| [Models](models_and_training/models.md) | `models` | Gradients |
| [Losses and optimizers](models_and_training/losses_and_optimizers.md) | `losses_and_optimizers` | Models |
| [Training loop](models_and_training/training_loop.md) | `training_loop` | Losses and optimizers |
| [Save and load models](models_and_training/save_and_load_models.md) | `save_and_load_models` | Training loop, Save and load tensors |

### Reinforcement learning

Five programs share one find-and-deliver world; see the [track overview](reinforcement_learning/README.md).

| Guide | Program | Needs |
|---|---|---|
| [Environments](reinforcement_learning/environments.md) | `environments` | Tensors |
| [DQN](reinforcement_learning/dqn.md) | `dqn` | Environments, Losses and optimizers |
| [PPO](reinforcement_learning/ppo.md) | `ppo` | Environments, DQN |
| [TD3](reinforcement_learning/td3.md) | `td3` | Environments, DQN, PPO |
| [SAC](reinforcement_learning/sac.md) | `sac` | Environments, DQN, TD3 |

### Runtime and performance

| Guide | Program |
|---|---|
| [Threads](runtime_and_performance/threads.md) | `threads` |
| [Ease versus speed](runtime_and_performance/ease_vs_speed.md) | `ease_vs_speed` |
| [GPU fusion](runtime_and_performance/gpu_fusion.md) | `gpu_fusion` (needs a CUDA device and the `cuda` feature) |

See also [Numerics, masks and state recipes](../numerics-masks-and-state.md): stable numerics,
mask semantics, state management, explicit-cast mixed precision and the inference-artifact
versus resume-checkpoint distinction.

## Running a guide

Always run the programs with `--release`: the library is built for optimized code, and debug
timings are meaningless (a debug build prints a note saying so). Run the package's tests with
`cargo test --profile examples-test -p train-station-examples --test <name>`: the profile has the
release optimization level but skips the slow release link step of every test executable.

Every program accepts `--output DIRECTORY` (default `<temp dir>/train-station-examples/<program>`)
and writes `summary.txt` there; programs with a metric series also write `metrics.csv`.
`losses_and_optimizers`, `training_loop` and `save_and_load_models` run one fixed configuration
and end with a check that the model learned. `training_loop` also takes
`--model mlp|cnn|gru|transformer`.
A guide lists only the options its program supports.

## Conventions every guide follows

Each guide states: purpose, prerequisites, tensor shapes, numbered steps that mirror the
program's `step_N` functions, the exact run command, expected output and artifacts, and the
next guide. A concept is explained once, in the first guide that needs it.

The example structs (`Linear`, `Parameters`, `AdamW`, `Sgd` and the rest) are ordinary
application code in the unpublished `train-station-examples` package. The Tensor library has
no model, optimizer or trainer abstraction, and the examples do not add one.

Performance habits shown throughout: keep data in Tensors, observe a scalar to the host only
at a labeled "Observation boundary" and only sparsely, let `backward` consume each graph so a
long run keeps no history alive, and never trim the memory pool inside a loop. The programs
carry no timing assertions.
