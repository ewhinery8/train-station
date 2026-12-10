# Runtime configuration

## Purpose

You can train and serve with no configuration at all. This guide starts there, then shows the two
things an application configures when it shares a machine:

- **Threading** (the library's `torch.set_num_threads`): how many CPU threads one client may use,
  whether the library may start helper threads at all, and how to narrow the limit while running.
- **Memory pooling** (the library's allocator cache): how many bytes the shared pool may hold, how
  many freed bytes it keeps ready for reuse, when to give them back, and how to read the pool's
  charges with `memory_stats`.

PyTorch version: [`pytorch/basics/runtime_configuration.py`](../../../crates/train-station-examples/pytorch/basics/runtime_configuration.py)

A last, short step covers the forward deferral policy. Every control is an ordinary builder or
option type on the public API. There is no global registry and library configuration reads no
environment variable (only the optional `cuda` loader reads `CUDA_DRIVER_LIB_DIR` and
`CUDA_NVRTC_LIB_DIR` as extra search directories). The program prints limits, counts and pool
charges, never times and never process RSS (a pool charge is the library's accounting of buffers
it owns; the operating system's resident size moves only if the allocator returns pages).

| PyTorch habit | Here |
|---|---|
| `torch.set_num_threads(n)` | `CpuExecutionOptions::new().with_max_workers(n)`; the count includes the calling thread |
| run on the calling thread only | `with_threading(CpuThreading::CallerOnly)` |
| caching allocator, `empty_cache()` | `MemoryPolicy` (backing limit, ready cache), `Runtime::trim_memory()` |
| `memory_allocated()` | `Runtime::memory_stats()` (`backing_charge`, `cached_charge`) |

## Prerequisites

[Tensors](tensors.md) and [Gradients](gradients.md).

## Shapes

`[3]` vectors in step 1, `[192, 192]` matrices in step 2, one-mebibyte `[262144]` F32 tensors in
steps 3 and 4, and `[1024]` vectors in step 5. All F32 on the CPU.

## Steps

1. **No configuration.** `Tensor::from_slice`, `mul`, `backward` and the rest use a built-in CPU
   runtime of the calling thread. Training (loss, gradient) and inference on the same weights
   match the closed form. Defaults: unbounded memory with a 64 MiB ready cache and adaptive
   retention, library helper threads allowed, forward deferral of 64 calls or 16 MiB.
2. **Threading: one bounded CPU budget, two clients.** There are two kinds of threads. *Library
   helper threads* are started by the library (the default `parallel` Cargo feature) to split one
   large kernel across cores; a *caller-only* client never uses them and computes on the thread
   that calls. `CpuExecutor::try_new` with `with_max_workers(2)` is the executor shared by two
   runtimes. The training client may use the caller plus one helper (limit 2: the count includes
   the calling thread); the `CpuThreading::CallerOnly` client never submits to a helper (limit 1,
   and the executor starts none for its work). The executor's *capacity* is what it can start; a
   client's *limit* is what that client may use. A client narrows the budget and never widens it.
   `reconfigure_cpu_execution` narrows a client live: the next call plans under the new limit.
3. **Memory pooling: the shared pool, the ready cache and idle trim.** One runtime owns one pool
   and every tensor it creates draws from it. Eight live mebibytes charge 8 MiB
   (`memory_stats().backing_charge()`). On release the blocks stay *ready*
   (`cached_charge()` is 8 MiB) so the next burst reuses them without asking the system. `trim_memory()`
   retires exactly those blocks. Call it at an application idle boundary, never inside a training loop.
4. **Memory pooling: a hard cap and a throughput budget.** *Minimum footprint*:
   `MemoryPolicy::bounded(4 MiB, 0)` with `packed_cache_limits(0, 0)` and `plan_cache_limit(0, 0)`.
   The cap is hard (a fifth mebibyte is refused with `ErrorKind::Allocation` before any effect) and
   nothing is retained after release. *Throughput inside a budget*: `bounded(8 MiB, 2 MiB)` keeps
   exactly 2 MiB ready after a burst, and later bursts reuse it with no new backing.
   `RetentionMode::Fixed` holds ready blocks up to the cache limit; the default `Adaptive` follows
   recent demand and shrinks when it falls. Size a bounded policy for forward saves, gradients
   and scratch together, not only parameters.
5. **Forward deferral (short).** A call may return before its kernel runs; the result is realized
   at observation (`to_vec`, `item`, `eval`, `backward`) or when pending history exceeds the policy
   bound. A policy changes *when* work runs, never a value. A chain of 100 adds under the default
   policy is cut automatically once (pending history stays at or below 64 invocations); under
   `DeferralPolicy::immediate()` every call completes at the call and fused planning is given up.
   `bounded(invocations, bytes)` and `unbounded()` are the other presets; shape, dtype and device
   errors are always reported at the call.

## Where the rest is

The configuration reference lists every setting with its default, scope and how to inspect it:
the `Runtime` and `RuntimeBuilder` rustdoc and `crates/train-station/README.md` (Configure,
CPU threading). The defaults suit any hardware; none of the numbers here is a recommendation
(a 2-worker budget or a 4 MiB cap is chosen to make the counts easy to read).

## Run

```sh
cargo run --release -p train-station-examples --bin runtime_configuration
```

The program accepts only `--output DIRECTORY` and finishes in a fraction of a second.

## Expected output

Each stated figure is asserted; the program fails with a non-zero status otherwise.

```text
figures are limits, counts and pool charges (not RSS); no timing is measured
step 1: no configuration, training and inference
training: loss [4.5], gradient [1.0, 2.0, 3.0] (equals the inputs)
inference on the same weights: [4.5]
defaults: ready cache 64 MiB, retention Adaptive, threading HelpersAllowed, deferral 64 invocations or 16 MiB
step 2: threading, one bounded CPU budget and two clients
executor capacity 2; training limit 2, caller-only limit 1
after reconfigure_cpu_execution(max 1): training limit 1
step 3: memory pooling, the shared pool, ready cache and idle trim
8 MiB live: backing charge 8 MiB; after release: cached 8 MiB
trim_memory retired 8 MiB
step 4: memory pooling, a hard cap and a throughput budget
hard 4 MiB cap: charge 4 MiB, a fifth MiB refused with Allocation: true; after release backing 0, cached 0
8 MiB backing, 2 MiB ready: after a 6 MiB burst cached 2 MiB; two warm MiB reuse it, backing 2 MiB
step 5: forward deferral, a short look at when pending work is realized
100 adds: default forced 1 realization(s), pending history at most 64; immediate forced 100
artifacts: summary.txt
```

Built with `--no-default-features` (no library helpers) the same run passes and step 2 reports
training limit 1, because a client's limit is then the caller alone.

## Next

[Cargo features](cargo_features.md): which Cargo features exist and what each one turns on. For
threads of your own and compiled functions, see [Threads](../runtime_and_performance/threads.md)
and [Ease versus speed](../runtime_and_performance/ease_vs_speed.md).
