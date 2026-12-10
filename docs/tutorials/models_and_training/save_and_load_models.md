# Save and load models

## Purpose

Keep a trained model to serve predictions, or stop a training run and continue it later. An
inference artifact, a training checkpoint with every state a resume needs, a resume that equals
the uninterrupted run bit for bit, a pause inside gradient accumulation, and a damaged checkpoint
refused before anything changes. About 12 minutes.

PyTorch version: [`pytorch/models_and_training/save_and_load_models.py`](../../../crates/train-station-examples/pytorch/models_and_training/save_and_load_models.py)

## Prerequisites

[Training loop](training_loop.md) and [Save and load tensors](../basics/save_and_load_tensors.md).

## What to save

| You want to | Save | Why |
|---|---|---|
| predict (inference artifact) | parameters and buffers | the forward pass reads both; batch normalization in inference mode uses its running statistics, which are buffers because no loss trains them |
| resume training (checkpoint) | also AdamW first and second moments | they hold the update history; SGD's velocity (`Sgd::velocity()`) plays the same role |
| | AdamW step counts | they set the bias correction of the next update |
| | the random key `[seed, counter]` | the next batch (shuffle, dropout) is drawn from it, so the same batches follow |
| | epoch and step | they say where the loop continues |
| pause inside gradient accumulation | also `grad()` of each parameter | the earlier batches' gradient exists nowhere else; without it the update uses only the later batches |

Hyperparameters (learning rate, betas) are constants in the code that builds the run, so a
resume rebuilds them; if yours change while training, save them as text in the manifest too.

## Tensor shapes

| Name | Shape | Role |
|---|---|---|
| `conv.weight`, `conv.bias` | `[16, 1, 3, 3]`, `[16]` | convolution parameters |
| `norm.gain`, `norm.shift` | `[16]` | batch-norm parameters |
| `norm.running_mean`, `norm.running_variance` | `[16]` | buffers |
| `head.weight`, `head.bias` | `[3, 144]`, `[3]` | linear head parameters |
| `adamw.first_moment.<name>`, `adamw.second_moment.<name>` | as the parameter | optimizer state |
| `gradient.<name>` | as the parameter | only in `paused.tsb` |

## Steps

1. **Train.** `Run` (`src/support/run.rs`) owns a model, its `Parameters`, an `AdamW`, a random
   key and the epoch and step counters. Each update adds the gradients of two batches, then the
   optimizer applies them. The program prints the parameter and buffer names and the accuracy
   before and after the first two epochs, and fails unless it rose by at least 0.25.
2. **Inference artifact.** `save_model(&path, &manifest, (&parameters, &[]))` writes parameters
   and buffers as a named archive, with a manifest of text fields that says what the file is.
   `load_model` into a freshly built model (zero values) checks the manifest and every name,
   shape and dtype before reading, then fills it. `Mode::Inference` outputs equal the original's.
3. **Training checkpoint.** `save_checkpoint` passes the AdamW moments as extra Tensors to
   `save_model` and writes the integers with `Manifest::with_words`: epoch and step, the key, and
   the AdamW step counts. Entries carry SHA-256 digests.
4. **Resume.** `restore_checkpoint` builds a new `Run`, calls `load_model`, rebuilds the optimizer
   with `AdamW::from_parts`, reads the integers with `read_words` (header only) and returns it.
   Assign the result only on `Ok`. The restored run and the original, both trained to epoch 4,
   match in every value, key and counter.
5. **Gradient accumulation.** Pause after one of the two batches: the checkpoint now also holds
   `gradient.<name>`, restored with `set_grad`. Finishing the update from it equals the
   uninterrupted run; zeroing the gradients first does not.
6. **Refuse before applying.** `tamper` flips one payload byte (digest mismatch) or writes
   manifest version 2 (`Mismatch::Version`). Both loads fail with a clear error; the live run is
   untouched. `tests/checkpoint.rs` also covers a reshaped weight, a renamed entry, a changed dtype and a
   truncated file.

## Run

```sh
cargo run --release -p train-station-examples --bin save_and_load_models
```

Accepts only `--output DIRECTORY`.

## Expected output and artifacts

```text
parameters: ["conv.weight", "conv.bias", "norm.gain", "norm.shift", "head.weight", "head.bias"]
buffers: ["norm.running_mean", "norm.running_variance"]
epoch 2, accuracy 1.000 (untrained 0.406)
inference.tsb: 4156 bytes
reloaded model, outputs bit-identical: true
checkpoint.tsb: 11572 bytes, 20 Tensors
key GeneratorState { seed: 21, counter: 87040 }, AdamW steps [40, 40, 40, 40, 40, 40]
epoch 4, every value bit-identical: true
restored 6 gradients, one per parameter
equal to the uninterrupted run: with gradients true, without false
flipped payload byte: persistence error: SHA-256 digest mismatch for entry `norm.shift`
manifest version 2: checkpoint rejected (Version): `example.version` is `2`, this program needs `1`
```

Artifacts: `summary.txt`, `inference.tsb`, `checkpoint.tsb`, `paused.tsb`. A file holds Tensor
values and text only: no Rust object, graph or code.

## Next

The Reinforcement learning track: [Environments](../reinforcement_learning/environments.md), or
the [track overview](../reinforcement_learning/README.md).
