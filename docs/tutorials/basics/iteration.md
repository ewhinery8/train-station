# Iteration

## Purpose

Loop over a batch or a sequence in plain Rust without copying data: `Tensor::iter`,
`Tensor::iter_axis` and `collect_tensor`, including per-sample and per-timestep loops, tracked
iteration that still differentiates, and the empty and rank-0 rules. About 8 minutes.

PyTorch version: [`pytorch/basics/iteration.py`](../../../crates/train-station-examples/pytorch/basics/iteration.py)

## Prerequisites

[Tensors](tensors.md): shapes, views and observation.

## Tensor shapes

| Name | Shape | Role |
|---|---|---|
| `values` | `[3]` | `iter()` yields three rank-0 elements |
| `batch` | `[3, 2]` | `iter_axis(0)` yields three `[2]` samples |
| `sequence` | `[2, 4, 1]` | `iter_axis(1)` yields four `[2, 1]` time steps |
| `weights` | `[3]` | tracked leaf for the gradient step |

## Steps

1. **`iter()`** yields rank-0 views in row-major order; it is an `ExactSizeIterator` and a
   `DoubleEndedIterator`, so `len()` and `rev()` work.
2. **`iter_axis(0)`** yields one lower-rank view per position of an axis. For a batch that is
   one sample per iteration; negative axes wrap.
3. **`iter_axis(1)`** over `[batch, time, features]` walks the time steps. The loop keeps the
   state as an ordinary Tensor and pushes it into a `Vec`; `collect_tensor(1)` stacks the
   states back into `[2, 4, 1]`.
4. **`collect_tensor(axis)`** stacks items on a new axis, like `Tensor::stack`. Items may be
   reordered (`rev`) or transformed (`map`) first; the first `Err` item ends the collection.
5. **Items copy no storage.** An item is the same storage under a lower-rank layout. The
   program shows it with addresses: row `i` of a `[3, 2]` batch starts `i * 2 * 4` bytes after
   the batch (the same `host_read().as_ref().as_ptr().addr()` check the thread examples use).
   Iterating also never evaluates a deferred owner.
6. **Tracked iteration still differentiates.** With recording on and a tracked source, each
   item records its position, so `loss = sum(index * weight^2)` built from `weights.iter()`
   gives `d loss / d weights = [0, 4, 12]`. The cost of `N` items over `M` elements is
   `O(N + M)`. Mutating the leaf after creating the iterator makes a later `backward` fail.
7. **Edge rules.** An empty Tensor yields nothing; a rank-0 Tensor yields itself once;
   `iter_axis` of a rank-0 Tensor is an `Index` error; `collect_tensor` of no items is a
   `Shape` error because no dtype or shape exists.

## Run

```sh
cargo run --release -p train-station-examples --bin iteration
```

Accepts only `--output DIRECTORY`.

## Expected output and artifacts

```text
sample 2: shape [2] norm 7.810
last state [3.062500, 6.812500]
reversed rows [5.000000, 6.000000, 3.000000, 4.000000, 1.000000, 2.000000]
row 1 starts 8 bytes into the batch
d loss / d weights = 2 * index * weight -> [0.000000, 4.000000, 12.000000]
collect_tensor of no items -> Some(Shape)
```

Artifact: `summary.txt`.

## Next

[Gradients](gradients.md).
