# Gradients

## Purpose

GradTrack in two workflows side by side. **Training** needs gradients: leaves, `backward`,
accumulation, consumed versus retained history, `retain_grad`, `detach`, a safe parameter
update and higher-order gradients. **Inference** needs none: `no_grad` versus `detach`, what
is recorded, what recording costs in memory, and nesting `enable_grad`. About 10 minutes.

PyTorch version: [`pytorch/basics/gradients.py`](../../../crates/train-station-examples/pytorch/basics/gradients.py)

## Prerequisites

[Tensors](tensors.md). [Iteration](iteration.md) is optional.

## Tensor shapes

| Name | Shape | Role |
|---|---|---|
| `x` | `[3]`, `1 2 3` | trainable leaf |
| `weight` | `[2]`, `1 -2` | parameter updated once |
| `point` | `[]`, `2` | scalar leaf for `y = x^3` |
| `weight`, `input` (step 6) | `[128, 128]` | six `tanh(x W)` layers |

## Steps: training

1. **Leaf, backward, accumulate.** `requires_grad(true)` makes a leaf. For `loss = sum(x^2)`,
   `loss.backward()` publishes `x.grad() = 2x`. A second backward adds to the slot;
   `zero_grad()` empties it (`None`, not zeros).
2. **History is consumed.** `backward` releases the graph as it walks it, so a long run keeps
   no old graphs. A second `backward` on the same loss is a `Gradient` error. Pass
   `BackwardOptions::new().with_retain(true)` to `backward_with` to differentiate again.
   Intermediate values keep no gradient unless you call `retain_grad()` on them.
3. **Clone versus detach.** `x.clone()` is another handle on the same leaf, so a gradient
   through the clone lands on `x`. `x.detach()` is a constant (`sum(x * detach(x))` has
   gradient `x`). `x.detach().requires_grad(true)` is a new, independent leaf.
4. **Update under `no_grad`.** Updating a recording leaf is an error; do it inside
   `let _guard = no_grad();`. `weight.sub_(&step)` gives `[0.8, -1.6]`. Every optimizer in
   [Losses and optimizers](../models_and_training/losses_and_optimizers.md) runs this loop.
5. **Higher-order.** `Tensor::gradients(&[&y], &[&x], options)` returns gradients as values and
   never touches `x.grad()`. With `GradientOptions::new().with_create_graph(true)` the result is
   differentiable again: `y = x^3` at `x = 2` gives `dy/dx = 12` and `d2y/dx2 = 12`.

## Steps: inference

6. **Inference records nothing.** The program runs six layers three ways and reads live bytes
   from the runtime's memory counters while the result is alive: with recording on the graph
   keeps every layer's saved values (786432 bytes in the reference run); under `no_grad`, or
   with the weight `detach`ed, only the result stays (65536 bytes) and `tracks_grad()` is
   false. `detach` cuts one value; `no_grad` stops recording for everything inside the scope.
   The counters are bytes, not time; this guide makes no timing claim.
7. **Nesting.** `no_grad()` and `enable_grad()` are guards that restore the previous mode when
   dropped, so `enable_grad` inside `no_grad` records again and the outer mode returns after.
   `no_grad` is not an eval mode: it changes whether history is recorded, never what an
   operation computes. Layers that behave differently at inference take an explicit flag (see
   [Models](../models_and_training/models.md)).

## Run

```sh
cargo run --release -p train-station-examples --bin gradients
```

Accepts only `--output DIRECTORY`.

## Expected output and artifacts

```text
x.grad() = 2x -> Some([2.0, 4.0, 6.0])
second backward on one loss -> Gradient error
weight after the update -> [0.800000, -1.600000]
y = x^3 at 2: dy/dx = 12, d2y/dx2 = 12
recording: 786432 live bytes, tracked: true
no_grad: 65536 live bytes
grad enabled true; inside no_grad tracked false; inside enable_grad true
```

Artifact: `summary.txt`. The program stops with an error if a stated failure does not occur.

## Next

[From PyTorch](from_pytorch.md).
