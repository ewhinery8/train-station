# Tensors

## Purpose

Create Tensors, read their shape and dtype, view and combine them, reduce them, pick elements
by index or mask, change dtype, move between devices, draw replayable random values and read
the errors a mistake produces. Reading time: about 10 minutes with the program open.

PyTorch version: [`pytorch/basics/tensors.py`](../../../crates/train-station-examples/pytorch/basics/tensors.py)

## Prerequisites

None. Rust and the workspace build are the only requirements.

## Tensor shapes

| Name | Shape | dtype | Values |
|---|---|---|---|
| `matrix` | `[2, 3]` | F32 | `1 2 3 / 4 5 6` |
| `classes` | `[3]` | I64 | `1 2 3` |
| `scores` | `[3, 4]` | F32 | step 5 table |

Rank counts axes; `numel` counts elements. A rank-0 Tensor (`Tensor::scalar`) has one element.

## Steps

1. **Create.** `Tensor::scalar`, `from_iter(values, &shape)`, `from_slice`, `arange`,
   `linspace`, `full`, `zeros` and `ones` build F32 CPU Tensors; an integer slice builds an
   integer dtype. `shape()`, `rank()` and `dtype()` read metadata and cost nothing.
2. **Views share data; updates copy.** `transpose`, `select`, `narrow` and `reshape` return
   Tensors that read the same storage through a different layout. An in-place method such as
   `view.add_scalar_(100.0)` does not write through that storage: it computes a new value and
   rebinds only the `view` handle, so `matrix` is unchanged. A Tensor value is an immutable
   snapshot, which is why a view is always safe to hold.
3. **Broadcasting.** Shapes align from the last axis and size-1 axes stretch: `[2,3] + [3]`
   adds the row to every row; `[2,3] + [2,1]` adds the column to every column. A mismatch such
   as `[2,3] + [2]` returns an `Err` of kind `Shape` whose message names both shapes.
4. **Reductions.** `sum()` reduces every element; `sum_dims(&ReduceOptions::new(axes, keepdim))`
   reduces named axes, and `keepdim = true` leaves a length-1 axis so the result broadcasts
   back. `logsumexp_dim` stays finite where `log(sum(exp))` overflows to infinity.
5. **Indexing and masks.** `index` takes `IndexSpec` items (an index or a slice), `index_select`
   picks whole rows, `gather` picks one element per row, a comparison such as `gt` makes a Bool
   mask and `masked_select` keeps the true positions in row-major order. `argmax` returns I64
   indices.
6. **Dtype casts are explicit.** `cast(&F64_DTYPE)` widens and stays differentiable. F32 to
   I64 is exact by default: `2.9` is refused, and because execution is deferred the error
   appears when the result is realized (`eval`, or the first read), not when `cast` is written.
   `cast_with` picks the rule, for example `CastMode::Truncate`.
7. **Devices.** `to_device(&device)` is explicit and never implicit. This host registers only
   the CPU, so moving to the CPU is the identity and a device of another runtime is refused
   with kind `Device`. A GPU is one more registered device (optional `cuda` feature).
8. **Random keys.** `GeneratorState::new(seed).with_counter(counter)` names a position in a
   counter-based stream. The same key always gives the same bits; advancing the counter by the
   number of samples drawn gives the next, non-overlapping samples. Nothing advances in the
   background.

Every `to_vec` or `item` call is an **observation boundary**: it realizes pending work and
copies data to the host. The program observes only to print or compare.

## Run

```sh
cargo run --release -p train-station-examples --bin tensors
```

Accepts only `--output DIRECTORY`; runs in well under a second.

## Expected output and artifacts

```text
matrix [2, 3] f32
[2,3] + [2,1] -> [101.000000, 102.000000, 103.000000, 204.000000, 205.000000, 206.000000]
[2,3] + [2] -> Shape error
sum() 21
logsumexp([1000, 1000]) [1000.693176]
masked_select(scores > 0) -> shape [8] [4.000000, 7.000000, ...]
Truncate -> [2, -2, 0]
same key: identical bits; key advanced by 6 samples: new values
```

Artifact: `summary.txt` (the same lines as the console). The program fails with a non-zero exit
status if any stated property does not hold.

## Next

[Iteration](iteration.md).
