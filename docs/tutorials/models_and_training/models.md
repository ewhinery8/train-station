# Models

## Purpose

Build models the way an application does: a model is a struct of layers plus a `forward`
method, and its parameters live in one `Parameters`. The layers carry the `torch.nn` names
(`Linear`, `Conv2d`, `LayerNorm`, `MultiheadAttention`, ...). The program writes one small model
by hand, then builds an `Mlp`, a `Cnn`, a `Gru` and a one-block `Transformer` from the shared
layers and runs one forward and one backward pass of each. About 10 minutes.

PyTorch version: [`pytorch/models_and_training/models.py`](../../../crates/train-station-examples/pytorch/models_and_training/models.py)

## Prerequisites

[Gradients](../basics/gradients.md).

## Tensor shapes

| Model | Input | Logits | Task |
|---|---|---|---|
| `ThreeLayers` (step 1) | `[B, 4]` | `[B, 3]` | none, hand-written |
| `Mlp` | `[B, 2]` | `[B, 2]` | two rings |
| `Cnn` | `[B, 8, 8, 1]` channels-last | `[B, 3]` | line images |
| `Gru` | `[B, 16, 2]` | `[B, 2]` | delayed recall |
| `Transformer` | `[B, 8]` I64 tokens | `[B*6, 8]` | repeating tokens |

## Parameter ownership

There is no `nn.Module` base class. `Builder` creates Tensors and gives back `Param` handles
(and `Buffer` handles for non-trainable state); each layer (`Linear`, `Conv2d`, `GruCell`, ...)
stores only handles, so a layer is `Copy` and owns no Tensor. `builder.finish()` returns the
`Parameters`, which owns every trainable Tensor (`store.parameters()`, one list in registration
order for an optimizer, as `model.parameters()` is in PyTorch), every named non-trainable
**buffer** Tensor such as batch-norm running statistics (`store.buffer_names()`), and the
gradients (`store.gradients()`, `store.zero_gradients()`). `forward` takes `&store`, so the
same layer can be applied at every step of a loop, and two layers that hold the same `Param`
share one parameter: the transformer's output layer reuses the token table, and its gradient
is the sum of both uses.

## Steps

1. **A model is a struct.** `ThreeLayers { input_layer, hidden_layer, output_layer }` builds
   three `Linear` layers from a `Builder` and `forward` applies them with a GELU between each
   pair. `Parameters` lists `input_layer.weight [64, 4]`, `hidden_layer.weight [64, 64]` and
   `output_layer.weight [3, 64]` with their biases; the weight layout is `[out, in]` because
   `linear` computes `x Wt + b`.
2. **`Mlp`.** A `Feedforward` (a `Sequential` of `Linear` layers and activations) of widths
   `[2, 64, 64, 2]` with tanh between the layers.
3. **`Cnn`.** The images are stored channels-last; `permute(&[0, 3, 1, 2])` reads them as NCHW
   with no copy. Then convolution, batch norm, relu, a 2x2 max pool, `flatten`, and a `Linear`
   head. Batch norm has running statistics, so `forward` takes `Parameters` mutably and an
   explicit `Mode::Train` or `Mode::Inference`: the library never infers the mode.
4. **`Gru`.** One `GruCell` applied in an ordinary `for` loop over the time axis with
   `select(1, step)`; the last state feeds the `Linear` head.
5. **`Transformer`.** Token and position embeddings, pre-norm causal attention with a residual
   connection, a residual `Feedforward` layer, a final layer norm and the tied output layer.

Each model step prints the shape flow, the loss and how many parameter tensors received a
gradient (all of them). The four models live in `src/support/models/` and are reused by
[Training loop](training_loop.md).

## Run

```sh
cargo run --release -p train-station-examples --bin models
```

Accepts only `--output DIRECTORY`.

## Expected output and artifacts

```text
step 1: a model is a struct of layers (input, hidden, output) plus forward
  parameter input_layer.weight [64, 4]
  parameter input_layer.bias [64]
  parameter hidden_layer.weight [64, 64]
  parameter hidden_layer.bias [64]
  parameter output_layer.weight [3, 64]
  parameter output_layer.bias [3]
forward [5, 4] -> [5, 3]
mlp: [B,2] -> 64 -> 64 -> [B,2] tanh MLP
  loss 1.4460; 6 of 6 parameter tensors got a gradient (4482 elements), 0 buffers
cnn: [B,8,8,1] -> conv3x3 [B,16,6,6] -> ... -> [B,3]
  loss 1.1214; 6 of 6 parameter tensors got a gradient (627 elements), 2 buffers
gru: [B,16,2] -> GRU cell per step [B,64] -> head [B,2]
  loss 0.6975; 6 of 6 parameter tensors got a gradient (13186 elements), 0 buffers
transformer: ...
  loss 2.5777; 20 of 20 parameter tensors got a gradient (51136 elements), 0 buffers
```

Artifact: `summary.txt`.

## Next

[Losses and optimizers](losses_and_optimizers.md).
