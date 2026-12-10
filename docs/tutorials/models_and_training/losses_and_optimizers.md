# Losses and optimizers

## Purpose

The common losses and optimizers as ordinary functions and structs over Tensors, with numbers
you can check by hand, then gradient accumulation and global-norm clipping. There is no trainer
or optimizer abstraction. About 10 minutes.

PyTorch version: [`pytorch/models_and_training/losses_and_optimizers.py`](../../../crates/train-station-examples/pytorch/models_and_training/losses_and_optimizers.py)

## Prerequisites

[Gradients](../basics/gradients.md) (the update-under-`no_grad` loop) and
[Models](models.md).

## Tensor shapes

| Name | Shape | Role |
|---|---|---|
| `prediction`, `target` | `[3]` | regression losses |
| `logits`, `classes` | `[3, 3]`, `[3]` I64 | classification losses |
| `w` | `[2]`, `1 -2` | parameter minimizing `sum(w^2)` (gradient `2w`) |
| `inputs`, `targets`, `weight` | `[3]`, `[3]`, `[1]` | accumulation |

## Steps

1. **Regression losses.** `mse_loss` is `mean((p - t)^2)`; for `[1,2,3]` against `[1,1,5]` that is
   `(0 + 1 + 4) / 3 = 1.6667` with gradient `2 (p - t) / 3`. `l1_loss` is the mean absolute error (`1.0`).
   `huber_loss(p, t, delta)` is quadratic for `|e| <= delta` and linear beyond (`0.6667` at 1).
2. **Classification and similarity.** `bce_with_logits_loss` takes logits, so `+-1000` stays finite
   where a hand-written `log(sigmoid(x))` overflows. `cross_entropy(logits, classes)` is stable
   (`log_softmax` plus a gather) and equals the core's fused `Tensor::cross_entropy`.
   `kl_div_loss(log_probs, target)` and `cosine_loss(a, b, epsilon)` complete the set.
3. **Optimizers.** `Sgd` (momentum, Nesterov), `AdamW`, `RmsProp` and `Adagrad` are structs
   built from a settings struct and the parameter list; `step(&mut parameters, &gradients)` is
   one update. The program runs each from `w = [1, -2]` for 200 updates, logs the trajectory
   sparsely and fails unless the loss `sum(w^2)` ends below 1% of its starting value 5. A parameter whose gradient is absent (`None`) is skipped; a
   zero gradient still moves it when momentum carries velocity. Always `zero_gradients` after a
   step. There is no learning-rate schedule in `src/optimizers`: `learning_rate` is a field
   of the settings, so a schedule is a loop that builds the settings you want.
4. **Accumulation and clipping.** Two microbatches of 2 and 1 samples are each divided by the
   full batch size 3 and back-propagated into the same leaf; the sum equals the full-batch
   gradient `-11.3333`. `clip_global_norm(&mut gradients, max_norm)` scales all gradients
   together (norm 5 clipped to 1). It must run before the optimizer step and after
   a finiteness check, which [Training loop](training_loop.md) shows.

## Run

```sh
cargo run --release -p train-station-examples --bin losses_and_optimizers
```

Accepts only `--output DIRECTORY`.

## Expected output and artifacts

```text
mse_loss    1.6667 (hand: (0 + 1 + 4) / 3)
cross_entropy 0.6379; the core's fused cross_entropy 0.6379
sgd_momentum  update 20: w = [-0.349253, 0.698505]
sgd_momentum  loss 5.0000 -> 0.000000
rmsprop       loss 5.0000 -> 0.004917
accumulated gradient [-11.333334] (full batch: 2 (-1 - 4 - 12) / 3)
norm 5.0 clipped to 1 -> [[0.5999999, 0.0], [0.79999983]]
```

Artifacts: `summary.txt` and `metrics.csv` (one loss series per optimizer).

## Next

[Training loop](training_loop.md).
