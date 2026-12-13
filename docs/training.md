# <img src="assets/icons/model.png" height="44" align="absmiddle" alt=""> Training

Build models, pick losses and optimizers, write a training loop, then save Tensors, models and
resumable checkpoints. Everything here is ordinary application code over public Tensor
operations in the unpublished `train-station-examples` package: the core has no trainer, module
system or optimizer abstraction.

**At a glance**

| Topic | Key idea | Example program |
|---|---|---|
| [Models](#models) | A model is a struct of layers plus `forward`; one `Parameters` owns every Tensor | `models` |
| [Losses and optimizers](#losses-and-optimizers) | Plain functions and structs with PyTorch names | `losses_and_optimizers` |
| [Training loop](#training-loop) | One loop for four models: finite check, clip, AdamW, validation, early stop | `training_loop` |
| [Saving and loading](#saving-and-loading) | JSON or safetensors-compatible binary; inference artifacts and exact resume | `save_and_load_tensors`, `save_and_load_models` |

Import paths are `train_station_examples::layers::<module>`, `::losses`, `::optimizers` and
`::store`. Numerical rules for losses, masks and state are in [Numerics](numerics.md).

## Models

- `Builder` creates Tensors and returns `Param` handles (and `Buffer` handles for non-trainable
  state). A layer stores only handles, so it is `Copy` and owns no Tensor.
- `builder.finish()` returns the `Parameters`: every trainable Tensor in registration order
  (`parameters()`, what an optimizer takes), named buffers such as batch-norm running statistics
  (`buffer_names()`), and gradients (`gradients()`, `zero_gradients()`).
- `forward` takes `&Parameters`, so one layer applies at every step of a loop. Two layers holding
  the same `Param` share it; its gradient is the sum of both uses (the transformer's tied output).
- Train versus inference is an explicit `Mode` argument where it matters (batch norm, dropout).
  The library never infers it, and `no_grad` does not set it.
- Weight layout is `[out, in]` because `linear` computes `x Wᵀ + b`.

```rust
struct ThreeLayers { input_layer: Linear, hidden_layer: Linear, output_layer: Linear }

impl ThreeLayers {
    fn forward(&self, store: &Parameters, input: &Tensor) -> Result<Tensor, TensorError> {
        let first = Activation::Gelu.apply(&self.input_layer.forward(store, input)?)?;
        let second = Activation::Gelu.apply(&self.hidden_layer.forward(store, &first)?)?;
        self.output_layer.forward(store, &second)
    }
}
```

| PyTorch | `train_station_examples` |
|---|---|
| `nn.Linear(i, o)` | `Linear::new(&mut builder, "name", LinearShape { input: i, output: o, bias: true })?` |
| `nn.Conv1d` / `nn.Conv2d` | `Conv1d` / `Conv2d` (`layers::conv`, options in `ConvSpec`) |
| `nn.LayerNorm` / `nn.RMSNorm` / `nn.BatchNorm1d`, `2d` | `LayerNorm` / `RmsNorm` / `BatchNorm` (`layers::norm`) |
| `nn.Embedding` / `nn.Dropout` | `Embedding` / `Dropout` (explicit random key) |
| `nn.MultiheadAttention` | `MultiheadAttention` (`layers::attention`) |
| `nn.RNNCell` / `nn.GRUCell` / `nn.LSTMCell` | `RnnCell` / `GruCell` / `LstmCell` (`layers::recurrent`) |
| `nn.Sequential(Linear, ReLU, ...)` | `Feedforward` (`layers::feedforward`) |
| `F.max_pool2d` / `F.avg_pool2d` | `max_pool2d` / `avg_pool2d` (`layers::pooling`) |
| `layer(x)` / `model.parameters()` | `layer.forward(&parameters, &x)?` / `Parameters::parameters()` |

The four shared models (`Mlp`, `Cnn`, `Gru`, `Transformer`) live in
[`src/support/models/`](../crates/train-station-examples/src/support/models/).

**Example:** `models` writes a three-layer model by hand, then runs one forward and backward pass
of an MLP, a CNN (channels-last input read as NCHW by `permute`), a GRU and a one-block
transformer, checking every parameter gets a gradient. Run:
`cargo run --release -p train-station-examples --bin models` ·
[Rust](../crates/train-station-examples/src/bin/models_and_training/models.rs) ·
[PyTorch](../crates/train-station-examples/pytorch/models_and_training/models.py)

## Losses and optimizers

| Kind | Functions and types |
|---|---|
| Regression | `mse_loss`, `l1_loss`, `huber_loss(p, t, delta)`, `smooth_l1_loss` |
| Classification | `cross_entropy` (stable; equals the core's fused `Tensor::cross_entropy`), `bce_with_logits_loss`, `kl_div_loss` |
| Similarity | `cosine_loss(a, b, epsilon)` |
| Optimizers | `Sgd` (momentum, Nesterov), `AdamW`, `RmsProp`, `Adagrad` |
| Helpers | `clip_global_norm(&mut gradients, max_norm)`, `zero_gradients` |

- An optimizer is built from a settings struct and the parameter list;
  `optimizer.step(parameters.parameters_mut(), &gradients)?` is one update.
- A parameter whose gradient is `None` is skipped entirely; a zero gradient is a real update.
- `learning_rate` is a settings field, so a schedule is a loop that builds the settings you want.
- **Accumulation:** divide each microbatch loss by the full batch size; microbatches of 2 and 1
  then sum to the full-batch gradient. Clip after a finiteness check and before the step.
- Checkable numbers: `mse_loss([1,2,3], [1,1,5]) = (0 + 1 + 4) / 3 = 1.6667`; global norm 5
  clipped to 1 scales every gradient by 0.2.

**Example:** `losses_and_optimizers` computes each loss with hand-checkable values, runs five
optimizer configurations on `sum(w^2)` from `w = [1, -2]` for 200 updates, and shows accumulation
and clipping. Run: `cargo run --release -p train-station-examples --bin losses_and_optimizers` ·
[Rust](../crates/train-station-examples/src/bin/models_and_training/losses_and_optimizers.rs) ·
[PyTorch](../crates/train-station-examples/pytorch/models_and_training/losses_and_optimizers.py)

## Training loop

One loop serves four models; `--model mlp|cnn|gru|transformer` picks the model and its generated
task. The order per batch is fixed: forward, loss, backward, **finite check**, clip, step, clear.

```rust
for indices in sampler.epoch()? {
    let inputs = rows(&data.inputs, &indices)?;
    let labels = rows(&data.labels, &indices)?;
    let logits = model.forward(store, (&inputs, Mode::Train))?;
    let loss = cross_entropy(&logits, &labels.reshape(&[labels.numel()])?)?;
    loss.backward()?;

    // A non-finite gradient skips the update; otherwise clip, then step.
    let gradients = store.gradients();
    let outcome = finite_gradient_step(NonFinitePolicy::Skip, &gradients, |gradients| {
        let mut clipped = gradients.to_vec();
        clip_global_norm(&mut clipped, MAX_GRADIENT_NORM)?;
        optimizer.step(store.parameters_mut(), &clipped)
    })?;
    skipped += usize::from(outcome == StepOutcome::Skipped);
    store.zero_gradients()?;
    total = total.add(&loss.detach())?;   // observed once per epoch
}
```

- **Data** is generated from seeds (512 train, 128 validation, 256 test); nothing is downloaded.
- **Shuffling** comes from a counter-based key (`Sampler`); saving the key resumes the same order.
- **Validation** runs each epoch under `no_grad` with `Mode::Inference` and observes two scalars.
- **Early stopping:** `EarlyStopping::observe(loss)` returns `Improved`, `Waiting` or `Stop`; a NaN
  never counts as an improvement.
- **Settings:** AdamW learning rate 0.01, weight decay 0.01, gradient norm at most 1.0, patience 5
  epochs with minimum improvement 1e-4, at most 30 epochs of 16 batches of 32.
- **Proof of learning:** the untouched test set must reach the model's bar and beat the untrained
  model by at least 0.25, or the program fails.

| `--model` | Epochs run | Test accuracy untrained -> trained | Bar | Release run time |
|---|---|---|---|---|
| `mlp` | 30 (the cap) | 0.500 -> 0.973 | 0.90 | 0.11 s |
| `cnn` | 25 (early stop) | 0.297 -> 0.980 | 0.90 | 1.2 s |
| `gru` | 6 (early stop) | 0.477 -> 1.000 | 0.95 | 0.25 s |
| `transformer` | 16 (early stop) | 0.142 -> 1.000 | 0.95 | 0.38 s |

Runs are deterministic. Times are the median of three runs on a 24-thread development host and are
host-dependent. Each bar sits below the lowest accuracy measured on three seeds.

**Example:** `training_loop` trains, validates, early-stops and proves on held-out data that the
model learned; it writes `metrics.csv`. Run:
`cargo run --release -p train-station-examples --bin training_loop -- --model mlp` ·
[Rust](../crates/train-station-examples/src/bin/models_and_training/training_loop.rs) ·
[PyTorch](../crates/train-station-examples/pytorch/models_and_training/training_loop.py)

## Saving and loading

Persistence is the `io` feature (`train_station::io`), on by default. Files hold Tensor values,
whether each Tensor required gradients, and text: no `.grad`, gradient history, graph, executable,
device identity or code. The wire formats are specified in
[File formats](file-formats.md).

### Tensors

One call saves or loads with the defaults, onto the calling thread's runtime:

| Format | Save / load | Choose it for |
|---|---|---|
| Binary | `x.save(path)?` / `Tensor::load(path)?` | Size and speed (1024 F32 values: 4280 bytes versus 9191 as JSON) |
| JSON | `x.save_json(path)?` / `Tensor::load_json(path)?` | Human-readable files, small data, JSON tools |
| Named tensors | `io::save_named(path, [("w", &w), ...])?` / `io::load_named(path)?` | A model's parameters in one file, loaded as a `BTreeMap<String, Tensor>` |

```rust
let weights = weights.requires_grad(true)?; // a parameter; `bias` is a plain value
save_named(&path, [("weights", &weights), ("bias", &bias)])?;
let loaded = load_named(&path)?;
assert!(loaded["weights"].tracks_grad() && !loaded["bias"].tracks_grad());
```

- Both formats are exact: dtype, shape and bits, including NaN payloads, infinities, `-0.0`,
  subnormals and I64 beyond 2^53.
- As with `torch.save`/`torch.load`, `requires_grad` is saved and restored: a Tensor saved while
  it required gradients (a leaf, or a recorded output) loads as a new trainable leaf with no
  `.grad` and no history; anything else loads as a plain value. Either way,
  `requires_grad(true)` or `requires_grad(false)` changes a loaded Tensor; save `x.detach()` to
  store `x` as plain data.
- The defaults load any well-formed file whose bytes are present, at any size: reading allocates
  in proportion to the file's length, and the header bounds (rank 64, 65,536 entries, 16 MiB of
  metadata) stop a small file from making the reader build a large structure. Writes use the
  same defaults, so whatever you save with them loads back.
- The binary format is safetensors. `ArchiveProfile::Portable` writes plain safetensors that
  Python's `safetensors` reads; the default profile also stores `i128`, `u128` and custom dtypes.

**Control.** The `_with` forms take options:

| You want to | API |
|---|---|
| Write digests, the portable profile, application fields or a sync | `x.save_with(path, &ArchiveOptions::default().with_digests(true))?`, `save_archive(path, &entries, &options)?`, `x.save_json_with(path, &JsonOptions)?` |
| Load onto a given runtime, cap memory, require digests or a profile, load plain values | `Tensor::load_with(path, &context)?`, `Tensor::load_json_with`, `io::load_named_with(path, &context)?` with a `LoadContext` |
| Inspect an archive, or load only some entries | `Archive::open_file(path)?` (or `open_file_with(path, &context)`), then `entries()`, `load(&names, &context)` |
| Read and write memory or streams | `to_binary`, `from_binary`, `write_binary`, `read_binary`, `to_json`, `from_json`, ... |

- `LoadContext::new(&runtime)` names the runtime the Tensors live in and is the one place for read
  settings: `with_limits` (for example a `selected_bytes` cap on uploads),
  `with_required_digests`, `with_required_profile` and `with_restore_requires_grad(false)`, which
  loads everything as plain values. Open an archive and load from it with the same context.
- `Archive::open_file` reads only the header: `entries()` lists names, dtypes and shapes;
  `load(&["bias"], &context)` reads just those entries.
- `ArchiveOptions::with_digests(true)` stores a SHA-256 per entry, so a changed byte fails with
  kind `Integrity`. Digests detect damage; they do not authenticate a file.

```rust
let mut archive = Archive::open_file(&path)?;
assert!(archive.entry("weights").unwrap().requires_grad()); // read from the header alone
let selected = archive.load(&["weights"], &LoadContext::new(&runtime))?;
```

**Example:** `save_and_load_tensors` round-trips JSON and binary, shows what a file keeps and
drops, loads one archive entry, and refuses an oversized and a damaged file. Run:
`cargo run --release -p train-station-examples --bin save_and_load_tensors` ·
[Rust](../crates/train-station-examples/src/bin/basics/save_and_load_tensors.rs) ·
[PyTorch](../crates/train-station-examples/pytorch/basics/save_and_load_tensors.py)

### Models and checkpoints

| You want to | Save | API |
|---|---|---|
| Predict (inference artifact) | Parameters and buffers (running statistics) plus a manifest | `save_model(&path, &manifest, (&parameters, &[]))?`, `load_model` |
| Resume training (checkpoint) | Also optimizer moments and step counts, the random key, epoch and step | `save_checkpoint` / `restore_checkpoint` ([`src/checkpoint/`](../crates/train-station-examples/src/checkpoint/)) |
| Pause inside accumulation | Also each parameter's `grad()` | Restore with `set_grad` |

- Optimizer state goes in as extra Tensors (`AdamW::from_parts` rebuilds it); integers go in the
  manifest with `Manifest::with_words` and come back with `read_words` (header only).
- Parameters come back trainable: they were saved as requires-grad leaves, so `load_model` gets
  new trainable leaves and an optimizer can step them at once; buffers, moments and gradients were
  saved as plain values and stay plain. An inference reader that wants no tracking loads with
  `with_restore_requires_grad(false)`.
- `load_model` fills a freshly built model and checks the manifest and every name, shape, dtype
  and parameter `requires_grad` **before** reading any payload. A renamed entry, a reshaped or F64
  weight, a wrong version, a truncated file or a flipped byte is rejected with the target
  unchanged. Assign a restored run only on `Ok`.
- Hyperparameters are code constants a resume rebuilds; save them in the manifest if they change.
- Resume is bit-identical to the uninterrupted run on the same host; see
  [Determinism](numerics.md#determinism) for the scope.

| PyTorch | Train Station |
|---|---|
| `torch.save(x, p)` / `torch.load(p)` | `x.save(p)?` / `Tensor::load(p)?` |
| `torch.save({"a": x}, p)` / `torch.load(p)` | `io::save_named(p, [("a", &x)])?` / `io::load_named(p)?` |
| `safetensors.torch.save_file` / `load_file` | `save_archive` with `ArchiveProfile::Portable` / `io::load_named` or `Archive` |
| `torch.save(model.state_dict(keep_vars=True), p)` (keeps `requires_grad`) | `save_model(&p, &manifest, (&parameters, &[]))?` |
| `model.load_state_dict(torch.load(p))` | `load_model(&p, &manifest, (&mut parameters, &[]))?` |
| `{"model": ..., "optimizer": opt.state_dict()}` | Model entries plus optimizer Tensors as extras |

**Example:** `save_and_load_models` trains a CNN with AdamW, saves an inference artifact and a
checkpoint, resumes bit for bit (also mid-accumulation) and refuses a tampered checkpoint. Run:
`cargo run --release -p train-station-examples --bin save_and_load_models` ·
[Rust](../crates/train-station-examples/src/bin/models_and_training/save_and_load_models.rs) ·
[PyTorch](../crates/train-station-examples/pytorch/models_and_training/save_and_load_models.py)
