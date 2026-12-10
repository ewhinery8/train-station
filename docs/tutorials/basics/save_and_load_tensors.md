# Save and load tensors

## Purpose

Keep Tensors in a file, hand them to another program, or read a file you do not fully trust.
One Tensor as JSON and as binary, what a file keeps and drops, several named Tensors in one
archive, loads refused by a size limit or a damaged byte, and the PyTorch and safetensors
mapping. About 10 minutes.

PyTorch version: [`pytorch/basics/save_and_load_tensors.py`](../../../crates/train-station-examples/pytorch/basics/save_and_load_tensors.py)

## Prerequisites

[Tensors](tensors.md) and [Gradients](gradients.md).

## Which format

| Format | Choose it for |
|---|---|
| JSON (`to_json`, `save_json`) | a human-readable file, small data, interchange with tools that read JSON |
| Binary (`to_binary`, `save_binary`, `save_archive`) | size and speed, several Tensors in one file, loading only some of them |

Both are exact. The `io` feature (on in this package) provides them as `train_station::io`.

## Tensor shapes

| Name | Shape | dtype | Role |
|---|---|---|---|
| `weights` | `[2, 2]` | F32 | step 1 |
| `image` | `[32, 32]` | F32 | step 2 size comparison |
| `weights`, `bias`, `step` | `[3, 2]`, `[2]`, `[1]` | F32, F32, I64 | the archive of step 5 |

## Steps

1. **JSON.** `to_json()` returns the document, `save_json(path, &JsonOptions::default())` writes
   it atomically, and `Tensor::from_json(&text, &context)` or `Tensor::load_json(path, &context)`
   read it back. A `LoadContext` names the runtime the new Tensor lives in. Readers and writers
   work too (`read_json`, `write_json`, `from_json_bytes`).
2. **Binary.** `to_binary(&options)` gives bytes, `save_binary(path, &options)` a file, and
   `from_binary` / `load_binary` read them. The same 1024 values take less than half the bytes.
3. **What is kept.** dtype, shape and exact bits: NaN, infinity, `-0.0` and subnormals are
   written as `"bits:..."` strings, and I64 values beyond 2^53 as decimal strings, so no
   number passes through a lossy float.
4. **What is dropped.** A file holds values, not history. A Tensor with gradient history loads
   as a plain value in the context's runtime (`tracks_grad()` is false). `requires_grad(true)`
   makes it a new leaf you can train.
5. **A named archive.** `save_archive(path, &[("weights", &weights), ...], &options)` writes
   several Tensors. `Archive::open_file(path, Limits::default())` reads only the header, so
   `entries()` lists names, dtypes and shapes at no cost. `load(&["bias"], &context)` reads just
   those entries; `load_all` reads every one, in file order.
6. **Refused loads.** `Limits` bound what a load may allocate: rank, entries, bytes per Tensor,
   bytes per file (defaults 64, 4096, 256 MiB, 1 GiB). A `LoadContext::with_limits` stricter than
   the file refuses it with kind `Limit` before the payload is read. `with_digests(true)` stores a
   SHA-256 per entry, so one changed byte fails with kind `Integrity`. Every error is an
   `IoError` with a `kind()` and a message.
7. **The binary format is safetensors.** An eight-byte length, a JSON header, then raw
   little-endian values. `ArchiveProfile::Portable` writes plain safetensors, which Python's
   `safetensors` reads (specified in `crates/train-station/docs/binary-v1.md`, which records the
   exchange test). The default profile also stores `i128`, `u128` and custom dtypes, which a
   generic reader sees as opaque bytes. Neither format stores pickled objects or code.

| PyTorch | Train Station |
|---|---|
| `torch.save(x, p)` / `torch.load(p)` | `save_binary` / `load_binary` (or `save_json` / `load_json`) |
| `torch.save({"a": x}, p)` | `save_archive`; `Archive::load(&["a"], &context)` |
| `safetensors.torch.save_file` / `load_file` | `save_archive` / `Archive` with `ArchiveProfile::Portable` |

## Run

```sh
cargo run --release -p train-station-examples --bin save_and_load_tensors
```

Accepts only `--output DIRECTORY`.

## Expected output and artifacts

```text
to_json: {"format":"train-station.tensor","version":1,"dtype":"f32","shape":[2,2],"encoding":"values","data":[0.5,-1.25,2.0,4.0]}
1024 F32 values: 9191 bytes as JSON, 4280 bytes as binary; both reloads identical: true
I64 beyond 2^53 are decimal strings: {"format":"train-station.tensor","version":1,"dtype":"i64","shape":[3],"encoding":"values","data":["9223372036854775807","-9007199254740993","0"]}
before saving: tracks_grad true, is_leaf false
after loading: tracks_grad false; the values are kept: [2.0, 4.0, 6.0]
entry step     i64 [1]
entry bias     f32 [2]
entry weights  f32 [3, 2]
load(&["bias"]) read one entry: bias = [0.1, -0.2]
limit of 4096 bytes: Limit: tensor native/wire extent exceeds policy
one changed byte: Integrity: SHA-256 digest mismatch for entry `tensor`
80 bytes; header: {"tensor":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}
```

Artifacts: `summary.txt`, `weights.json`, `image.bin`, `model.tsb`.

## Next

[From PyTorch](from_pytorch.md); for models and optimizer state,
[Save and load models](../models_and_training/save_and_load_models.md).
