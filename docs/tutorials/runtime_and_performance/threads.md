# Threads

## Purpose

You have CPU threads of your own and want to use them with Tensors: a loader that prepares the
next batch while the trainer works, training on shards of a batch, or serving requests on several
workers. This guide shows three small, realistic cases with nothing but `std::thread` and
`std::sync::mpsc`.

PyTorch version: [`pytorch/runtime_and_performance/threads.py`](../../../crates/train-station-examples/pytorch/runtime_and_performance/threads.py)

## Two kinds of threads

- **Library helper threads** are started by the library itself (the default `parallel` feature) to
  split one large kernel, such as a matrix product, across cores. You never see them; a client can
  forbid them with `CpuThreading::CallerOnly`, and they share the CPU budget described in
  [Runtime configuration](../basics/runtime_configuration.md).
- **Application threads** are the ones you spawn. `Tensor` and `Runtime` are `!Send + !Sync`: a
  thread owns the Tensors it builds, and each thread has its own default runtime. Work crosses
  threads only through the explicit types below, so there is no hidden sharing to race on.

| Type | Crosses threads as | Carries |
|---|---|---|
| `Transfer` (`tensor.transfer()`, `packet.receive()`) | an immutable, completed value | the values and layout; the payload bytes are shared, not copied; no gradient history (detach a tracked tensor first) |
| `GradientWork` and `GradientBatch` | a sendable work item and its result | captured parameter values out, boundary gradients back |
| `GradientMerge` (the receipt) | stays on the owner thread | the original graph; `GradientMerge::backward_all` consumes it |

## Prerequisites

[Gradients](../basics/gradients.md) and
[Runtime configuration](../basics/runtime_configuration.md).

## Shapes

Batch `[64, 16]` F32; a linear model `weight [4, 16]`, `bias [4]` (step 2); a two-layer network
`[32, 16]`, `[32]`, `[4, 32]`, `[4]` (step 3). Four workers take 16 rows each.

## Steps

1. **A loader thread feeds the trainer.** The loader draws batches in its own runtime and sends
   `(batch.transfer(), address)` through a bounded `sync_channel` (it stays one batch ahead). The
   trainer calls `packet.receive()` and reads the very address the loader recorded, so the handoff
   copied no payload bytes; each batch also equals a local redraw of the same seeded stream.
2. **Data-parallel training that keeps the gradient.** For each shard the trainer calls
   `Tensor::gradient_work(&[&weight, &bias])`, which returns a sendable `GradientWork` and a
   `GradientMerge` receipt, and sends the work item and the shard (as `Transfer`s) to a worker.
   The worker's closure runs inside its own runtime on leaves that require gradients, computes
   its shard's loss and returns a `GradientBatch`. The trainer collects the batches in capture
   order and calls `GradientMerge::backward_all`: one owner pass sums the shard gradients into
   `weight.grad()`. Each shard loss is divided by the whole batch, so the sum is the mean-batch
   gradient. The program compares it with the single-thread gradient: the difference is below
   `1e-5` (the sums are added in another order, so the last F32 bits can differ).
3. **Inference on several workers.** Gradients are not needed, so nothing records a graph. The
   trainer detaches the parameters (a tracked tensor cannot be transferred), transfers them once,
   and each worker receives the same read-only snapshot, runs the forward under `no_grad()` on its
   slice of the request and sends the result back as a `Transfer`. The trainer joins the workers
   in request order and concatenates. The output equals the single-thread output (here
   bit-for-bit, and the program allows `1e-5`), and a counter shows that 0 of 4 worker outputs
   `tracks_grad()`, while the same forward on the tracked parameters does.

**Branches of a layer.** The same API carries independent branches of a model when their losses
add, such as ensemble members or heads over a shared trunk: run the trunk on the trainer, call
`Tensor::gradient_work(&[&trunk_output, &head_weight, &head_bias])` per head, and let each worker
compute its head loss. The merge sums the heads' cotangents on the trunk output and traverses the
trunk once. (A scratch run of two heads matched the single-thread gradients exactly; the program
omits it to stay short.) It does not fit branches that are combined before one shared loss, such as
the heads of multi-head attention: a worker can only run backward from its own scalar output.

## Facts for sizing

- A transferred block returns to the pool that issued it, if that pool still exists; receiving
  does not move its charge. Drop the received tensor and packet before relying on reuse.
- Each `GradientWork::run` uses a fresh fork of the worker's runtime with empty local caches. Bound
  the queue and the number of concurrent batches yourself.
- Errors are not `Send`, so a worker thread reports a failure as text and the trainer rebuilds it.
- To bound the aggregate memory of several request threads, share one pool: see
  `Runtime::from_shared` in the `Runtime` rustdoc and `crates/train-station/tests/memory_recipes.rs`.

## Run

```sh
cargo run --release -p train-station-examples --bin threads
```

## Expected output

The counts, the two limits and the tracked-forward flag are asserted; the bit-identical flag is
reported, not required. No timing is measured.

```text
figures are addresses, counts and gradient differences; no timing is measured
step 1: a loader thread prepares batches and hands them to the trainer
4 batches: 4 read at the loader's address, 4 equal to a local redraw
step 2: data-parallel training: 4 workers, one merged gradient
merged against single-thread gradient: largest difference 8.9e-8 (limit 1e-5)
step 3: inference on 4 workers, each holding the parameters once
equal to the single-thread output: largest difference 0.0e0, bit-identical true
outputs that recorded a graph: 0 of 4 on the workers; the single-thread tracked forward: true
artifacts: summary.txt
```

The two differences depend on the machine's kernels; they stay below the limit.

## Next

[Ease versus speed](ease_vs_speed.md).
