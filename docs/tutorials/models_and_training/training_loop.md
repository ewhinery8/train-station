# Training loop

## Purpose

One complete supervised loop, written once and used for four models. `--model
mlp|cnn|gru|transformer` selects the model from [Models](models.md) and its generated task;
everything else is the same: shuffled minibatches from a replayable key, forward and backward,
a non-finite-gradient policy, global-norm clipping, AdamW, validation under `no_grad` each epoch,
metrics and early stopping, then a check on held-out data that the model learned. About 10 minutes.

PyTorch version: [`pytorch/models_and_training/training_loop.py`](../../../crates/train-station-examples/pytorch/models_and_training/training_loop.py)

## Prerequisites

[Models](models.md) and [Losses and optimizers](losses_and_optimizers.md).

## Tensor shapes

| Name | Shape (mlp) | Notes |
|---|---|---|
| `train.inputs` / `train.labels` | `[512, 2]` / `[512]` I64 | the model's own input shape |
| batch indices | `[32]` I64 | `Sampler::epoch()` yields full batches only |
| `logits` | `[32, 2]` | `[rows, classes]` for every model |
| `validation`, `test` inputs | `[128, 2]`, `[256, 2]` | held-out sets from their own seeds |

The transformer's labels are `[count, 6]` (next-token targets at the six scored positions) and
its logits `[B*6, 8]`; the loop reshapes labels to `[numel]` so one loss serves all four.

## Steps

1. **Data.** `Architecture::samples(&mut Stream::new(seed), count)` generates a task from a
   seed, so it replays exactly: 512 training, 128 validation and 256 test samples, each from
   its own seed. Nothing is downloaded.
2. **Model and optimizer.** `Model::new(architecture, &mut builder)`, `AdamW::new(settings,
   store.parameters())`. The stable defaults are named constants: AdamW learning rate 0.01,
   weight decay 0.01, global gradient norm at most 1.0, early stopping after 5 epochs without a
   validation-loss improvement of 1e-4, at most 30 epochs of 16 batches of 32. The test
   accuracy of the untrained model is measured here.
3. **The loop.** Per epoch, `train_epoch` takes the shuffled index batches from `Sampler`
   (the epoch order is a permutation drawn from a counter-based key that advances by
   `samples - 1`, shown in the log as "shuffle counter"; saving that key resumes the same
   order, see [Save and load models](save_and_load_models.md)). Per batch: gather rows with
   `index_select`, forward in `Mode::Train`, `cross_entropy`, `backward`, then
   `finite_gradient_step` with `NonFinitePolicy::Skip`: if any gradient is NaN or infinite the
   update is skipped and the parameters and optimizer state stay untouched; otherwise the
   gradients are clipped with `clip_global_norm` and `optimizer.step` runs. The per-batch loss
   stays a Tensor and is accumulated; only the epoch mean is observed.

   **Validation.** After each epoch `validate` runs under `no_grad` with `Mode::Inference` and
   observes two scalars (loss, accuracy). Both go to `metrics.csv`.

   **Early stopping.** `EarlyStopping::observe(loss)` returns `Improved`, `Waiting` or `Stop`
   after `patience` epochs without a finite improvement.
4. **Prove it learned.** The test set was used by no step above (not for gradients, not for
   stopping). The program prints the untrained and trained test accuracy of the final weights
   and fails with `did not learn` unless the trained accuracy reaches the model's bar and is at
   least 0.25 above the untrained one.

## Run

```sh
cargo run --release -p train-station-examples --bin training_loop -- --model mlp
cargo run --release -p train-station-examples --bin training_loop -- --model transformer
```

There is one configuration: up to 30 epochs of 512 samples with early stopping. Accepts
`--model NAME` (default `mlp`) and `--output DIRECTORY`.

## Expected output and artifacts

```text
6 parameter tensors, 4482 elements; AdamW lr 0.01, weight decay 0.01, gradient norm <= 1
epoch 1: train 0.7503, validation 0.6544, accuracy 0.547, skipped 0, shuffle counter 511
epoch 30: train 0.0532, validation 0.0338, accuracy 0.984, skipped 0, shuffle counter 15330
test accuracy: untrained 0.500, trained 0.973 (loss 0.0548); bars: at least 0.9 and 0.25 over untrained
```

That is `mlp`. Every run is deterministic; all four models end as follows:

| `--model` | Epochs run | Test accuracy untrained -> trained | Bar | Release run time |
|---|---|---|---|---|
| `mlp` | 30 (the cap) | 0.500 -> 0.973 | 0.90 | 0.11 s |
| `cnn` | 25 (early stop) | 0.297 -> 0.980 | 0.90 | 1.2 s |
| `gru` | 6 (early stop) | 0.477 -> 1.000 | 0.95 | 0.25 s |
| `transformer` | 16 (early stop) | 0.142 -> 1.000 | 0.95 | 0.38 s |

Run times are the median of three `--release` runs on the development host (24 logical CPUs) with
other builds running, so they are host-dependent upper bounds; the three runs of each model were
within 0.02 s. The bars sit below the lowest test
accuracy measured on three seeds (the seed offsets 0, 1 and 2 moved every seed of the run): mlp
0.973, 0.965, 0.984; cnn 0.980, 1.000, 1.000; gru 1.000 on all three; transformer 1.000 on all
three. No bar is below 0.9. Artifacts: `summary.txt` and `metrics.csv` (validation loss and
accuracy per epoch, named `<model>.validation_loss` and `<model>.validation_accuracy`).

## Next

[Save and load models](save_and_load_models.md).
