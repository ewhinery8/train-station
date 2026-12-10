# From PyTorch

## Purpose

A tour for a PyTorch user. Each numbered step prints the PyTorch idiom, then the working Train
Station code and its result, covering what you need to read the rest of the project. About 12
minutes.

PyTorch version: [`pytorch/basics/from_pytorch.py`](../../../crates/train-station-examples/pytorch/basics/from_pytorch.py)

## Prerequisites

[Tensors](tensors.md) and [Gradients](gradients.md).

## Steps

1. **Creation and dtypes.** `Tensor::from_slice`, `zeros`, `ones`, `full`; `cast(&F64_DTYPE)`
   replaces `.double()`. The default dtype is F32 on the CPU.
2. **Views and copy-on-write.** `view.add_scalar_(100.0)` does not change the base. In PyTorch
   `y = x.view(3, 2); y.add_(100)` writes through the shared storage; here an in-place method
   rebinds only that handle to a new value, because Tensor values are immutable snapshots.
3. **Explicit random keys.** There is no `torch.manual_seed`. `Tensor::normal(shape, key,
   Distribution::new(0.0, 1.0))` takes a `GeneratorState`; the same key gives the same values,
   and you advance the counter yourself by the samples you drew.
4. **`foo` versus `foo_`, `Result` versus panic.** `a.add(&b)?` is out of place and returns a
   `Result`; `b.add_(&a)?` updates the handle. The operators `&a + &b` and `+=` exist and
   panic with the same message the `Result` carries, so use methods where input can be bad.
5. **GradTrack.** `requires_grad(true)`, `backward()`, `grad()`, `no_grad()` as a guard value
   and `detach()` map directly; see [Gradients](gradients.md) for the differences (history is
   consumed by default; a clone is the same leaf).
6. **No `nn.Module`, optimizer or DataLoader in core.** Layers, losses and optimizers are
   application code in the `train-station-examples` package, and they carry the PyTorch names:
   `nn.Linear` is `Linear`, `nn.Conv2d` is `Conv2d`, `F.mse_loss` is `mse_loss`,
   `torch.optim.SGD` is `Sgd`. A model is a plain struct of layers whose parameters live in one
   `Parameters` (what `model.parameters()` returns in PyTorch); `input.linear(&weight,
   Some(&bias))` is `F.linear` on bare Tensors. See [Models](../models_and_training/models.md) and
   [Losses and optimizers](../models_and_training/losses_and_optimizers.md).
7. **Deferred execution and fusion.** `x.exp()?.add_scalar(1.0)?` builds work that is realized
   when you read (`item`, `to_vec`) or call `eval()`; errors from deferred work appear at that
   point. `Fusion::builder` plus `runtime.compile` plays the role of `torch.compile` for a
   chosen function; the Runtime and performance track covers it.
8. **Threads and devices.** `Tensor` is `!Send`: a thread owns the Tensors it builds.
   `tensor.transfer()` makes a `Transfer` packet that can cross threads and `receive()` turns it
   back into a Tensor. `to_device(&device)` is explicit.
9. **Saving and loading.** `torch.save(x, path)` is `x.to_json()` / `x.save_binary(path,
   &ArchiveOptions::default())`, and `torch.load` is `Tensor::from_json` / `load_binary` with a
   `LoadContext`. `torch.save(model.state_dict(), path)` is `save_model(&path, &manifest,
   (&parameters, &[]))` and `model.load_state_dict(...)` is `load_model` into a freshly built
   `Parameters`; it checks names and shapes before changing anything. Files hold values only, never
   Python objects, so there is no pickle risk. [Save and load tensors](save_and_load_tensors.md)
   covers every Tensor format; [Save and load models](../models_and_training/save_and_load_models.md)
   covers parameters, buffers, optimizer state and resuming.

## Layers, losses and optimizers

The `train-station-examples` package names each building block after its PyTorch counterpart,
so the type or function you would guess is the one that exists. Import paths are
`train_station_examples::layers::<module>`, `::losses`, `::optimizers` and `::store`.

| PyTorch | Train Station |
|---|---|
| `nn.Linear(i, o)` | `Linear::new(&mut builder, "name", LinearShape { input: i, output: o, bias: true })?` |
| `nn.Conv1d` / `nn.Conv2d` | `Conv1d` / `Conv2d` (`layers::conv`, options in `ConvSpec`) |
| `nn.LayerNorm` / `nn.RMSNorm` / `nn.BatchNorm1d`, `BatchNorm2d` | `LayerNorm` / `RmsNorm` / `BatchNorm` (`layers::norm`) |
| `nn.Embedding` | `Embedding` (`layers::embedding`) |
| `nn.Dropout` | `Dropout` (`layers::dropout`, explicit random key) |
| `nn.MultiheadAttention` | `MultiheadAttention` (`layers::attention`) |
| `nn.RNNCell` / `nn.GRUCell` / `nn.LSTMCell` | `RnnCell` / `GruCell` / `LstmCell` (`layers::recurrent`) |
| `nn.Sequential(Linear, ReLU, ...)` | `Feedforward` (`layers::feedforward`) |
| `F.max_pool2d` / `F.avg_pool2d` | `max_pool2d` / `avg_pool2d` (`layers::pooling`) |
| `layer(x)` (calls `forward`) | `layer.forward(&parameters, &x)?` |
| `model.parameters()` | `Parameters::parameters()` (`store::Parameters`; a handle is a `Param`) |
| `F.mse_loss` / `F.l1_loss` / `F.huber_loss` / `F.smooth_l1_loss` | `mse_loss` / `l1_loss` / `huber_loss` / `smooth_l1_loss` |
| `F.cross_entropy` / `F.binary_cross_entropy_with_logits` / `F.kl_div` | `cross_entropy` / `bce_with_logits_loss` / `kl_div_loss` |
| `torch.optim.SGD` / `AdamW` / `RMSprop` / `Adagrad` | `Sgd` / `AdamW` / `RmsProp` / `Adagrad` |
| `opt.step()` / `opt.zero_grad()` | `optimizer.step(parameters.parameters_mut(), &gradients)?` / `parameters.zero_gradients()?` |

## PyTorch to Train Station

| PyTorch | Train Station |
|---|---|
| `torch.tensor([1., 2.])` | `Tensor::from_slice(&[1.0f32, 2.0])?` |
| `torch.zeros(2, 3)` / `ones` / `full` | `Tensor::zeros(&[2, 3])?` / `ones` / `Tensor::full(&shape, v)?` |
| `torch.arange(0, 5)` | `Tensor::arange(Arange::new(0.0f32, 5.0, 1.0))?` |
| `torch.linspace(0, 1, 5)` | `Tensor::linspace(0.0, 1.0, 5)?` |
| `torch.randn(2, 3)` | `Tensor::normal(&[2, 3], key, Distribution::new(0.0, 1.0))?` |
| `torch.rand` / `randint` / `randperm` | `Tensor::uniform` / `Tensor::randint` / `Tensor::randperm(n, key)` |
| `x.shape`, `x.dtype` | `x.shape()`, `x.dtype()` |
| `x.reshape` / `permute` / `transpose` | `x.reshape(&[..])?` / `x.permute(&[..])?` / `x.transpose(0, 1)?` |
| `x.unsqueeze(1)` / `x.flatten(1)` | `x.unsqueeze(1)?` / `x.flatten(1, -1)?` |
| `x[1]` / `x.narrow` / `x.index_select` | `x.select(0, 1)?` / `x.narrow(1, 1, 2)?` / `x.index_select(0, &idx)?` |
| `torch.gather` / `torch.where` | `x.gather(1, &idx)?` / `a.where_cond(&mask, &b)?` |
| `torch.cat` / `torch.stack` | `Tensor::concatenate(&[&a, &b], 0)?` / `Tensor::stack(&[&a, &b], 0)?` |
| `x.sum(dim, keepdim)` | `x.sum_dim(dim, keepdim)?` or `x.sum_dims(&ReduceOptions::new(axes, keepdim))?` |
| `x.mean()` / `x.argmax(1)` | `x.mean()?` / `x.argmax(Some(1), false)?` |
| `x @ y` | `x.matmul(&y)?` |
| `F.linear(x, w, b)` | `x.linear(&w, Some(&b))?` |
| `F.softmax(x, 1)` / `F.log_softmax` | `x.softmax(1)?` / `x.log_softmax(1)?` |
| `F.cross_entropy(logits, y)` | `logits.cross_entropy(&y)?` |
| `x.float()` / `x.long()` | `x.cast(&F32_DTYPE)?` / `x.cast_with(&I64_DTYPE, options)?` |
| `x.item()` / `x.tolist()` | `x.item::<f32>()?` / `x.to_vec::<f32>()?` |
| `x.requires_grad_()` / `loss.backward()` | `x.requires_grad(true)?` / `loss.backward()?` |
| `x.grad` / `x.grad.zero_()` | `x.grad()` / `x.zero_grad()?` |
| `x.detach()` | `x.detach()` |
| `with torch.no_grad():` | `let _guard = no_grad();` |
| `torch.autograd.grad` | `Tensor::gradients(&[&y], &[&x], options)?` |
| `y.add_(x)` | `y.add_(&x)?` |
| `x.to("cuda")` | `x.to_device(&device)?` |
| `x.clone()` | `x.clone()` is another handle on the same value and leaf; `detach()` makes a new one |
| `torch.save(x, path)` / `torch.load(path)` | `x.save_binary(path, &options)?` / `Tensor::load_binary(path, &context)?` (JSON: `save_json` / `load_json`) |
| `torch.save({"a": x, "b": y}, path)` | `save_archive(path, &[("a", &x), ("b", &y)], &options)?`; read with `Archive::open_file(path, Limits::default())?.load(&["a"], &context)?` |
| `safetensors.torch.save_file` / `load_file` | the binary format is safetensors; `ArchiveProfile::Portable` writes plain safetensors |
| `torch.save(model.state_dict(), path)` | `save_model(&path, &manifest, (&parameters, &[]))?` |
| `model.load_state_dict(torch.load(path))` | `load_model(&path, &manifest, (&mut parameters, &[]))?` into a freshly built `Parameters` |
| `torch.save({"model": ..., "optimizer": opt.state_dict()}, path)` | model entries plus optimizer tensors as extras; see [Save and load models](../models_and_training/save_and_load_models.md) |

## Run

```sh
cargo run --release -p train-station-examples --bin from_pytorch
```

Accepts only `--output DIRECTORY`.

## Expected output and artifacts

```text
torch: y = x.view(3, 2); y.add_(100)   # x changes too
ours:  y.add_scalar_(100.0) -> y[0] 101, x[0] 1
ours:  a.add(&ones)? -> Err(Shape); the `+` operator panics with the same message
ours:  Linear + mse_loss + Sgd::step -> losses [0.4577, 0.1171, 0.0310]
ours:  Tensor is !Send; tensor.transfer() -> Transfer -> receive() -> [7.0, 8.0]
torch: torch.save(model.state_dict(), path); model.load_state_dict(torch.load(path))
ours:  save_model(&path, &manifest, (&parameters, &[])) / load_model(..., (&mut parameters, &[])) -> ["model.weight", "model.bias"]
```

Artifacts: `summary.txt`, `state.tsb`.

## Next

[Models](../models_and_training/models.md).
