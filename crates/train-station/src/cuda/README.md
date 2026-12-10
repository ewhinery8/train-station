# Optional CUDA provider

Enable the core crate's `cuda` feature to use `train_station::cuda`. It adds the
providers, runtime loader, pure-Rust PTX emitter and build-time `Artifact` without
crate dependencies. With the feature off, the module does not exist.
Building, linking and starting an enabled binary need no CUDA libraries or toolkit.
The native ABI is restricted to x86-64 Linux GNU (`x86_64-unknown-linux-gnu`,
including WSL2). On other core-supported targets the enabled
module exposes the same API, but provider construction returns `ErrorKind::Device`
with "CUDA companion supports Linux 64-bit only" and links no native CUDA code.
This portable API does not establish native CUDA support there. `FusedProbe::new`
remains infallible; without native work all its counters stay zero.

```toml
train-station = { version = "0.4", features = ["cuda"] }
```

```rust,no_run
use train_station::{BuiltinCpuProvider, Runtime, Tensor};
use train_station::cuda::CudaProvider;

let mut builder = Runtime::builder().install(BuiltinCpuProvider)?;
let provider = CudaProvider::try_new(0, "training")?;
let device = provider.install_device(&mut builder)?;
let runtime = builder.default_device(device).build()?;
runtime.enter(|| -> Result<(), train_station::TensorError> {
    let left = Tensor::ones(&[32, 64])?;
    let right = Tensor::full(&[64, 32], 0.25)?;
    let output = left.matmul(&right)?;
    output.eval()?;
    let host = output.to_device(runtime.cpu_device().unwrap())?;
    assert_eq!(host.to_vec::<f32>()?[0], 16.0);
    Ok(())
})?;
# Ok::<(), train_station::TensorError>(())
```

Install the CPU provider first for the shared dtypes, operation definitions and
differentiation rules. `install_device` returns the exact catalog device needed
for default placement. Ordinary `builder.install(provider)` is also supported.
Each provider owns a driver context and an owned diagnostic label, so runtime
enumeration can pass `format!("gpu-{ordinal}")` directly. `label()` reads that
label. The device identity uses the `"cuda"` context family and a process-local
opaque instance; equal labels do not equate independently created contexts.
Clones share the instance, and installing one instance twice fails. The backend
validates exact catalog-qualified instances. Foreign Transfer reception also
requires the original backend owner, as defined by core, so identical labels
in independently installed providers do not permit foreign storage reuse.
No names are allocated permanently.

Install a fused provider after the CUDA provider it was created from, or a clone
sharing that native context. A fused provider for an uninstalled instance is
refused before loading generated modules. `provider_identity()` identifies the
ordinary or fused provider instance for ownership and forced selection; portable
timing names still describe the implementation, with device target facts in its
tuning key. Core retains the verified catalog with
each executable and admits matching device operands at invocation.

For native launch/wait evidence, create a `CudaProbe` and pass its shared owner to
`CudaProvider::try_new_with_probe`. Its `launches()` counts successful
`cuLaunchKernel` calls from ordinary and generated kernels in that context;
graph launches and DMA copies are excluded. `host_waits()` counts flight event
waits and stream drains, including failure/drop cleanup, even when work already
completed. It excludes queries and explicit backend synchronization. Ordinary
construction leaves observation off and performs no probe counter updates.

The resident-chain test (`cargo test --profile examples-test -p train-station --features cuda
--test fused resident_chain_counts_host_waits`) fences uploads before comparing
ordinary Add→Mul with one generated kernel at 1 and 1,048,579 elements, once and
four times on resident inputs. It checks bitwise results, native launch/wait
counts, explicit CPU readback and completed teardown with tuning disabled.
CUDA dependency admission remains off: both paths retain their synchronous
completion boundary. Core's opt-in dependency path and unknown-provenance
fallback have existing `device_submission` controls:
`chain_submits_before_first_completion_and_observation_waits`,
`predecessor_failure_never_reads_or_publishes_downstream_storage` and
`absent_capability_and_effects_finish_before_the_next_launch`.

The test checks counters, not latency or peak memory; fewer waits alone are not a
speedup. The completion boundary follows the
[CUDA 13.2 event contract](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-driver-api/group__CUDA__EVENT.html).

| Capability | Supported domain |
|---|---|
| Add, Mul | F32, equal shapes, contiguous live inputs, scalars/empties/offsets/tails; Mul uses `__fmul_rn` with the same ordered NaN repair |
| Add/Mul paths | Scalar SIMT fallback (kernel `cuda`) and 16-byte-aligned `float4` loads/stores with guarded scalar tail (kernel `cuda-vector`), both at version `1.0.0` |
| Matmul | F32 rank-2 matrices, live positive/negative strides including transposes, empty M/N/K and tile tails; nonempty outputs require M ≤ 2,097,120 and ceil(N/32) ≤ 2,147,483,647 |
| VJP | Add stores its first output-shaped seed directly; Mul (`gy * factor` through the device Mul kernel) needs contiguous output-shaped seeds; Matmul also accepts strided rank-2 seeds; both requested inputs and repeated leaf-gradient accumulation with contiguous contributions |
| Constants | Dense F32 zeros/ones/full allocated and filled directly on the selected CUDA device |
| Host values | Explicit upload through the core pool's pinned staging; observations require explicit `to_device(cpu)` |
| Peer copy | Native peer copy when CUDA reports access, otherwise visibly selected core-budgeted pinned staging |
| Allocation | Device, portable pinned host and managed backing; transfers accept device/pinned backing |

Constructor placement follows the runtime's default device unless `TensorOptions`
selects an explicit device. `zeros`, `ones`, `full`, their `*_with` and `*_like`
forms, and `empty`/`empty_with`/`empty_like` require native fill for the exact
target dtype. CUDA supports dense F32 fill only; other value-constructor dtypes
return `ErrorKind::Device` before allocation, including for empty shapes. `empty`
allocates without filling, then initializes valid values with native fill before
safe observation. It requires that capability at construction. These constructors
never fill on the CPU and upload implicitly. Selecting the CPU explicitly keeps
its usual dtype support, and `*_like` uses the source's device and runtime.

Data-carrying constructors `scalar`, `from_slice`, `from_bool_slice`, `from_iter`
and `TensorBuilder::finish` pack caller-supplied values on the CPU and explicitly
upload to the owning runtime's non-CPU default device through pool-budgeted pinned
staging. This permits uploading I64 or other installed dtypes without promising
CUDA arithmetic or native fill for them. Upload errors return before publication;
an empty input needs no transfer. `TensorBuilder` uses the runtime passed to
`try_new`, even when a different runtime is current at `finish`.

Broadcast Add/Mul, batched/vector Matmul and other operations have no CUDA kernels
here. An operation, dtype, layout or shape outside the CUDA domain returns
`ErrorKind::Device`, with the operation, requested device and refusal reason in
the message (for example, `no eligible kernel`). `ErrorKind::Catalog` identifies
registry or explicit dispatch-configuration faults, such as a duplicate kernel
identity or an unregistered forced kernel. Unsupported work never falls back to
CPU execution or an implicit transfer. A forward kernel is eligible
only where its declared VJP closure is supported. Strided Add/Mul is rejected;
rank-2 strided Matmul is supported. Matmul preserves the strict ascending-K F32
FMA chain and final negative canonical NaN, also for a product with one output
column, which the CPU kernels sum on the fused tree: the two providers' bits can
differ there. Tensor cores, TF32, BF16 MMA and
approximate arithmetic are not selected under any policy in this provider.

For `[M, K] @ [K, N]`, valid empty outputs (M=0 or N=0) complete without a
kernel launch and are exempt from the grid limits. K=0 with nonempty output
still requires an admitted grid to write positive zeros. Nonempty outputs beyond
either limit are rejected during kernel selection before submission, with no
CPU fallback. These limits apply separately to each requested Matmul VJP:
`gy @ right.T` and `left.T @ gy`. An empty forward result does not exempt a
nonempty gradient from its own grid limits.

Live strided operands may themselves be leaves. Backward through an earlier
slice/index/unfold or broadcast view requires device scatter/reduction adjoints
outside this provider; core rejects those paths before host pointer access.

Add's equal-shape VJP only detaches the seed, so a first transposed or expanded
seed can be published as a strided gradient without a CUDA arithmetic kernel.
Accumulating another contribution into that gradient requires CUDA Add and
returns `ErrorKind::Device` if either contribution is noncontiguous. Mul needs
CUDA Mul to form its first contribution and rejects such seeds immediately.
These failures leave previously published leaf gradients unchanged. Repeated
accumulation of contiguous F32 contributions is supported on CUDA.

Build inclusion is distinct from runtime eligibility and validation: enabling
`cuda` on x86-64 Linux GNU includes the
native ABI and runtime loader, and does not prove driver/compiler/device availability.
`CudaProvider::try_new` checks the driver and NVRTC versions and creates the context/module; kernel selection then
checks the operation, dtype, live layout and context. Shared CPU dtype registration
does not supply CUDA kernels. The generated [support ledger](../../../../docs/support-ledger/README.md)
marks all six F32 forward/VJP cells hardware-deferred. The device tests have run on one
RTX 5080 Laptop GPU (`sm_120`) under Linux x86-64/WSL2. Other GPUs, drivers and targets
are unverified, and a successful build does not establish complete GPU training support.

<a id="completion-and-failure"></a>

One context-owned nonblocking stream serializes its submissions. Per-invocation
events retain code/context and all last-access resources. The common synchronous
dependency fallback waits for predecessors; there is no multi-stream overlap. A failed
launch drains before returning. The process aborts if a context pop fails while restoring
the caller's context, including during construction; if a flight cannot enter its context
for a blocking wait or destruction; if an event wait fails and the subsequent stream drain also fails; or if destruction of an unretired
flight cannot join its recorded event or partially submitted stream. Returning without
last-access proof would permit core-owned operand leases to be freed while the device
might still access them. These paths do not unwind or return `TensorError`.
Ordinary unsupported, allocation and launch errors with established retirement return
`TensorError`. The source and
destination leases of an explicit copy or fill retire when core's terminal wait
establishes last access, on success and on terminal failure, even while a token
clone or the provider flight stays alive; code and graph instances stay with the
flight until it is destroyed.

## Resource and helper policy

Core's shared `MemoryPolicy` backing limit covers CUDA device, managed and pinned
staging requests, including device frames and in-flight leases. Reservations precede
backend allocation and roll back if no backing was issued. Issued backing, including
rejected allocations and escaped handle clones, remains charged until confirmed
last-owner destruction. Ready retention is a subset of that charge. Forks share the
pool; staging copies use the client's CPU admission.

A failed context entry or physical free leaves the release unconfirmed and its
backing charged until pool destruction. CUDA can report an earlier asynchronous
error even after a free succeeds, so no ambiguous free is retried. The issuing
context is retained until process exit. `CudaProvider::release_failures()` exposes
the first eight records per context, with native status, address, extent and memory
kind; `unconfirmed_release_count()` and `unconfirmed_release_bytes()` include excess
failures with saturating counters. These uncertain extents are distinct from
`trim_memory()`'s confirmed reclaimed bytes, and do not measure live device memory.

| Resource | Bound and accounting boundary |
|---|---|
| Outstanding submissions | Core admits at most 64 per runtime owner, including launching and draining work; their allocation leases remain charged to the pool |
| Generated variants | `CompileLimits` bounds candidate attempts and retained variant count/bytes; the byte limit is checked after generation and does not cap compiler workspace |
| Loaded generated modules | Each entry has at most eight schedules; its code charge is PTX length plus a **4 KiB estimate per distinct module**, included in compiled/plan-cache accounting |
| Graph instances | Four per context, each charged a **16 KiB estimate**; this limits instance count, not actual driver memory |

Pool accounting excludes Rust heap and native compiler/driver overhead. Plan-cache
limits bound cache residency, not separately held live `Executable` handles; evicted
code stays alive through its last submission. The module/graph estimates are not hard
native-memory limits. Contexts, the authored module and the driver's JIT cache also
remain outside the pool. These controls do not bound total process memory or VRAM.

Both CUDA providers use `Provider::requires_library_helpers() == false`: Rust-side
construction, generation, loading and launch run inline, without a library compiler
service or a second executor. `CpuThreading::CallerOnly` permits this device work
and forbids library helpers; it does not constrain CUDA/NVRTC/driver service threads.
Providers that declare library helpers are rejected by core when helpers are
forbidden, including helper-disabled builds and caller-only reconfiguration.

## Generated fusion (optional)

`CudaFusedProvider::try_new(&cuda_provider)` registers a generator, installed after the
CUDA provider. At `Runtime::compile` time it recognizes by structure a strict linear
chain of one to eight `add`/`mul` nodes over at most four equal-shape contiguous F32
operands of its context, emits PTX text (`fused_ptx::emit`, pure Rust, no driver or
toolkit needed to call it), and loads it with `cuModuleLoadDataEx`. Every node is an
explicit `add.rn.f32`/`mul.rn.f32` (never `fma`, `.ftz` or `.approx`) followed by a
branch-free repair of the canonical NaN rule, so results equal the two ordinary kernels
bit for bit. One thread owns `N` (1, 2, 4 or 8) consecutive elements; the vector entry is
chosen at launch only when every input and output address meets its emitted access
alignment: eight bytes for width two, 16 bytes for widths four and eight (which uses two
four-wide accesses). At least `N` elements must exist; otherwise the scalar entry runs.
A partial last thread uses per-lane predicated accesses: nothing past the count is read
or written. Exact variants bake the count; the
shape variant takes it as an argument.

Any other region, dtype, device, layout or numerics declines with a reason, and a module
that fails to load fails generation; core then runs the unfused device expression. A
failure after a launch started is returned once and never replayed. Tracked inputs
expand to the ordinary composition. Modules are owned by the generated entry and by
every in-flight submission, and are unloaded after the last access event.

Empty regions run unfused. Recognition also requires one pure, fresh final output,
every external operand used, and each later node to consume the previous result
exactly once. Generated entries enforce their exact/runtime count and grid limits;
offsets can select the scalar entry when alignment prevents vector loads. Graph
replay uses these same generated kernels and guards, adding no operations, dtypes
or derivative capability. A generation decline uses the complete ordinary device
expression only if its kernels support that domain; otherwise it returns the
ordinary unsupported-operation error.

### CUDA graph instances (optional, off by default)

`FusedOptions::with_graphs(true)` launches generated kernels through pooled, address-bound
CUDA graph instances instead of `cuLaunchKernel`. Each context owns a fixed pool of four
instances ([`src/cuda/fused/graph/mod.rs`](fused/graph/mod.rs)): one graph with one kernel node, built for one module function
with `cuGraphCreate`, `cuGraphAddKernelNode_v2` and `cuGraphInstantiateWithFlags`. A call
claims a free instance of its function by compare-and-swap, validates its guards (context,
function, equal contiguous operands, alignment, grid extent), rebinds the node to its own
addresses and extent with `cuGraphExecKernelNodeSetParams_v2`, and launches the executable
with `cuGraphLaunch` on the context stream. The invocation keeps the instance leased in its
flight, so the slot is reusable only after the flight's event fence; a lease also holds the
module, so a module is never unloaded under an instance in flight. Concurrent calls beyond
the pool never rebind a leased instance: they launch ordinarily. A rejected build or rebind
(before anything was launched) destroys the instance, runs that one call as an ordinary
launch and recaptures on the next call; a failure after the launch started is terminal and
never replayed, and its instance is destroyed after the stream drains. Free instances of a
module are destroyed before the module is unloaded. The `Executable` stays data-free:
instances belong to the context pool and to the flights that lease them.

Bounds: four instances per context, charged at a documented estimate of 16 KiB each (the
driver reports no size; labelled estimate) against a 256 KiB graph budget, tallied by
`FusedProbe::graph_bytes`. The probe also counts `graph_launches`, `graph_rebinds`,
`graph_builds`, `graph_fallbacks` (prelaunch miss, ordinary launch) and
`graph_busy_ordinary` (pool exhausted), and `graph_instances_live`. Results are bit-identical
to the ordinary launch. The option is **off by default**. On an RTX 5080 Laptop GPU
(WSL2, five fresh processes per case, 95% bootstrap intervals), graph launches were never
slower than `cuLaunchKernel` of the same kernel, but were measurably faster only at 65,537
and 1,048,579 elements (speedups 1.069 and 1.051), not at 17 or 4,097 elements.

### Device tuning (optional)

A generated entry publishes up to eight (block, width) schedules (`cuda-b256-v4` is the
analytical default) to core's bounded tuning. The recipe that runs fenced, bitwise-validated
trials of every schedule on explicit request:

```rust,ignore
let policy = TuningPolicy::default()
    .with_mode(TuningMode::Explicit)
    .with_gate_issued_bytes(1)
    .with_gate_flops(1)
    .with_candidates(9)
    .with_scratch_bytes(256 << 20); // at least the largest output, in bytes
let runtime = builder.tuning(policy).install(fused)?.build()?;
runtime.prepare(&compiled, &[&x, &y, &z])?;
```

`Runtime::prepare` bypasses the CPU issued-bytes gate; the shipped automatic mode keeps it
and searches inside ordinary calls (about 65,536 elements and above for this chain), which
costs the first calls of a region. Measured on an RTX 5080 Laptop GPU, preparation costs 5.5 ms
(65,537 elements), 0.25 s (1,048,577) and 0.7 to 1.3 s (4,194,304), and the analytical
default won in 746 of 754 preparations (no measured speedup from a neighbouring schedule), so
the default is the recommendation. `TuningMode::Disabled` removes the search.

### Startup policies

The strict F32 `(x + y) * z` chain supports three startup policies:

| Policy | Configuration | Generated modules per shape entry |
|---|---|---|
| Default only | `FusedOptions::new().with_candidates(false)`; no preparation | One |
| Prepared family | `FusedOptions::new()`; explicit `Runtime::prepare` | At most three |
| Application artifact | Matching `Artifact::parse` output; runtime emission disabled; explicit preparation | At most three |

Widths share one module for each distinct block (`schedules` in `fused/schedule.rs`,
`load_schedules` in `fused/load.rs`); rejected candidate blocks reduce the count. A custom
default block of 1,024 can add a fourth block; the family still has at most eight schedules.
Applying a compiled entry loads no further modules. Preparation is optional, bounded work at a
time the application chooses; it may keep the default schedule or choose the complete ordinary
expression, and does not guarantee a faster schedule. PTX artifacts keep the driver JIT and any
lazy first-use work, so compile time alone does not measure startup. The per-module code charge
(`RESIDENT_ESTIMATE` in `fused/provider/mod.rs`) is an estimate, not measured driver residency.

`tests/startup/mod.rs` (in the `aot` target) shares one `CudaProvider` context across the three
policies and checks bits, loaded/live module counts and teardown at 1, 10 and 1,000 calls on
resident inputs. No timing or peak-memory result is established by these tests.

### Build-produced PTX artifact (optional)

A deployment that forbids runtime PTX emission can ship the generated PTX instead.
`Artifact::build(&nodes, options, count)` is the pure-Rust twin of runtime emission: it
returns one PTX module per distinct block of the schedules `options` publishes
(`fused_ptx::emit` of the same `FusedSpec`, byte for byte), and needs no driver, NVRTC or
toolkit, so a build script may enable the core crate's `cuda` feature.
`Artifact::manifest()` and `Artifact::ptx_bytes()` are the two files; a build script can write
them to `OUT_DIR` and embed them with `include_str!`/`include_bytes!`. The `gpu_fusion` example
of `crates/train-station-examples` (`--features cuda`) writes them, parses them back and runs
the chain with runtime emission forbidden.

At run time `Artifact::parse(manifest, ptx)` verifies structure, PTX length, an FNV-1a
128-bit checksum over the manifest and PTX bytes, that every module header repeats the
manifest's ISA and `.target`, and that every module is a legal spec. It rejects unsupported
generator versions, PTX targets/ISAs, numerics and dtypes, then compares **every byte** of
each complete module with the current deterministic emitter's output for the declared
chain, count, block and widths. A checksum-valid body with different arithmetic, argument
wiring, bounds or output initialization is refused before driver loading. The checksum
detects corruption; it is **not** a cryptographic signature or producer authentication.
Safe execution relies on the full-body comparison with the approved emitter.

Import verification uses pure Rust without the driver or toolkit. It regenerates each
module once and retains that verified text, with one temporary module at a time alongside
the caller's file bytes and previously verified modules. Verification work includes
emission and a full byte comparison per module; no timing improvement is claimed.
`CudaFusedProvider::with_artifact(artifact)` then compares the
manifest with each generator request: generator version, PTX ISA and target, strict
numerics, F32, the operation chain (operations, order, operand wiring), the count mode (a
`Count::Runtime` artifact serves the shape variant, `Count::Exact(n)` only that extent) and
the block and width sets of the request's schedules. On a match the stored text goes straight
to `cuModuleLoadDataEx`; this generation path skips the Rust emitter and NVRTC,
but still uses the [driver's PTX JIT](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-driver-api/group__CUDA__MODULE.html).
`FusedProbe::emitted()` stays zero
(`artifact_modules()` counts the modules loaded). Guards, `GeneratorIdentity`,
tuning candidates, graph launches and fallback are those of runtime emission. A mismatch is
counted (`artifact_mismatches()`) and then either falls back to runtime emission or, with
`FusedOptions::with_runtime_emission(false)`, is declined with the specific `Mismatch`
reason so core runs the complete unfused device expression. A stored text the driver's JIT
rejects fails the generation like an emitted one. With no fused provider, or with
generation declined, the ordinary Add, Mul and Matmul kernels are unchanged.

Limits. Only PTX is carried (the driver JITs it for the installed device at module load);
cubin images are not supported. The authored kernels of `kernels.cu` still compile through
NVRTC when `CudaProvider::try_new` constructs the context, so every deployment needs the NVRTC
library. The provider
adds no shared disk cache or compiler service; the driver may use its own JIT cache.

`with_runtime_emission(false)` forbids this provider's Rust PTX emission during generation;
it does not bypass `Artifact::parse` verification, which independently regenerates the
approved text at import. No further emission or body verification occurs during provider
installation, generation from an artifact or application. The option does not forbid
the driver JIT or construction-time NVRTC. If optional generation
declines or module loading fails before execution, core uses the ordinary expression
on the same device, or returns its unsupported-operation error. If CUDA construction
itself cannot load its native libraries or initialize its driver/compiler/context,
there is no installed CUDA path to fall back to. Missing required native libraries
or symbols return `ErrorKind::Device` from construction, with the loader diagnostic
and installation guidance.
Deployments forbidding runtime compilation or executable code loading cannot use
this provider's current PTX paths. This does not imply a native Windows ABI or a
compiler-free CUDA constructor; both remain outside the implemented interface.

## Native requirements and build

On x86-64 Linux GNU, the `cuda` feature loads `libcuda.so.1` and `libnvrtc.so.13`
when the first provider is constructed. Building, linking and starting an enabled
binary need no CUDA libraries, headers, toolkit or GPU. Target cfgs select the
native ABI without a build script or link-search paths. Other targets use the
portable API with `cuda`. Cargo features are additive:
`default-features = false` on one dependency does not remove `cuda` enabled elsewhere
for that same target dependency graph.

| Phase | Requirements and failure boundary |
|---|---|
| Feature-off build and startup | No CUDA libraries, toolkit or GPU; the module is absent |
| Unsupported target with `cuda` | No CUDA native links; provider construction returns `ErrorKind::Device` ("CUDA companion supports Linux 64-bit only") |
| Enabled build, downstream link and process startup | Only the platform Rust/linker/libc toolchain; neither CUDA soname is a required ELF dependency |
| First provider construction | The runtime loader must find both libraries and every required symbol; failure returns `ErrorKind::Device` naming the library or symbol, the loader diagnostic and what to install |
| Base context construction | `cuInit`, driver version at least 13000, NVRTC major version 13, a usable device ordinal, NVRTC compilation of `kernels.cu` and driver loading/JIT of its PTX must succeed |
| Generated or artifact-backed fusion | The installed driver must accept PTX ISA 8.0, `sm_75` and the generated module; shipping PTX does not eliminate driver JIT or construction-time NVRTC |

At run time, install a CUDA 13-capable driver (`libcuda.so.1`) and a complete NVRTC
13.x runtime (`libnvrtc.so.13` plus the exactly matching `libnvrtc-builtins` library).
`nvcc` is unnecessary. NVRTC compiles the finite authored kernels for `compute_75`,
with `--fmad=false --ftz=false --std=c++17`; explicit FMA intrinsics remain FMA.
The target GPU must support the emitted PTX target. Driver version admission alone
does not prove PTX compatibility with the installed NVRTC or device; module loading
can still fail. Unsupported drivers/devices and compiler failures return errors,
never CPU execution.

For each library, the loader first tries the soname through the
[system loader search](https://man7.org/linux/man-pages/man3/dlopen.3.html).
If that open fails, it tries each colon-separated directory in `CUDA_DRIVER_LIB_DIR`
or `CUDA_NVRTC_LIB_DIR`, respectively. These variables are read at run time, once,
and do not set an rpath or change the loader's search for transitive dependencies.
Set them before the first constructor. The complete load result, including failure,
is cached for the process lifetime; restart after correcting a failed deployment.
A successful load retains both library handles until process exit. Every symbol is
validated before any context is created; a partial load closes its handles.
Keep NVRTC's matching builtins discoverable at compilation time, as required by
[NVRTC](https://docs.nvidia.com/cuda/archive/13.2.0/nvrtc/index.html#nvrtc-builtins-library).

Run these checks from the repository root with a writable `TMPDIR`. Build without
CUDA search variables, then start the consumer with its runtime directories (replace
the NVRTC directory with the complete installed runtime):

```bash
env -u CUDA_DRIVER_LIB_DIR -u CUDA_NVRTC_LIB_DIR -u LD_LIBRARY_PATH \
  cargo build -p train-station-examples --features cuda --bin gpu_fusion
readelf -d ./target/debug/gpu_fusion
CUDA_DRIVER_LIB_DIR=/usr/lib/wsl/lib \
CUDA_NVRTC_LIB_DIR=/path/to/complete/nvrtc/lib \
LD_LIBRARY_PATH=/path/to/complete/nvrtc/lib \
timeout 120 ./target/debug/gpu_fusion
```

The dependency list must contain neither `libcuda` nor `libnvrtc`. A successful build or
startup alone does not prove native execution.

The `gpu_fusion` example (its `cuda` feature enables the core crate's `cuda` feature) builds
without CUDA libraries. Its binary catches **every** constructor error,
prints `no CUDA device: ...` and exits successfully, so exit status alone proves
neither device availability nor successful execution. Require `emitted 0`, positive
`artifact modules` and `generated launches` counts, and
`equals the ordinary calls: true` in its output for an enabled execution result.
Artifact parsing also regenerates approved PTX for verification; runtime emission
disabled is neither a ban on all Rust emission nor a ban on runtime compilation.

With the feature off, `train_station::cuda` does not exist. The `cuda_feature` test target
checks the public module's cfg and the feature's empty dependency list; the `layering` target
keeps optional modules on the same public boundary as downstream crates.

With the Windows Rust standard-library target installed, both library
checks must succeed. These are type-checks, not native Windows CUDA link or execution
evidence. Provider construction on a runnable Windows target returns
`ErrorKind::Device` ("CUDA companion supports Linux 64-bit only").

```bash
cargo check -p train-station --no-default-features --lib --target x86_64-pc-windows-msvc
cargo check -p train-station --lib --target x86_64-pc-windows-msvc --features cuda
```

With `cuda` enabled, unit tests cover chain recognition and layout admission
using host metadata. On excluded targets they also cover the portable provider
and probe API. The first example above is compiled by rustdoc without execution:

```bash
cargo test --profile examples-test -p train-station --features cuda --doc
```

The device test targets need a CUDA device and the runtime libraries above, and fail without
them; cases that need two GPUs return early on a single-GPU host. Run them serially:

```bash
cargo test --profile examples-test -p train-station --features cuda \
  --test device --test mul --test fused --test fused_graph --test fused_tails \
  --test fused_training --test aot --test peer -- --test-threads=1
cargo test --profile examples-test -p train-station --features cuda --lib \
  cuda:: -- --test-threads=1
```

The provider uses the [CUDA 13.2 driver interface](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-driver-api/index.html)
and the [NVRTC 13.0 interface](https://docs.nvidia.com/cuda/archive/13.0.0/nvrtc/index.html),
and has been tested with NVRTC 13.0.88. A complete NVRTC installation includes its matching
`libnvrtc-builtins` library; an NVRTC library without it cannot compile the authored kernels.
