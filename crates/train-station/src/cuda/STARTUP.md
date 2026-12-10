# Resident-chain fusion startup

G6 preserves the existing defaults: candidates enabled, graphs and event timing
disabled. Selecting a different default requires B1–B5's paired cold/warm evidence.
No timing or peak-memory result is established by the correctness test below.

The existing strict F32 `(x + y) * z` declaration supports three startup policies:

| Policy | Configuration | Generated module bound per shape entry |
|---|---|---|
| Default only | `FusedOptions::new().with_candidates(false)`; no preparation | One |
| Prepared family | `FusedOptions::new()`; explicit `Runtime::prepare` | Three |
| Application artifact | Matching `Artifact::parse` output; runtime emission disabled; explicit preparation | Three |

These bounds are arithmetic from `src/cuda/fused/schedule.rs::schedules` and
`src/cuda/fused/load.rs::load_schedules`: widths share a module for each distinct block.
Rejected candidate blocks can reduce the retained count. A custom default block
of 1,024 can introduce a fourth block; the family still has at most eight schedules.
Applying a compiled entry loads no additional modules. Preparation is optional,
bounded work at an application-chosen time; it may retain the default or choose
the complete ordinary expression. It does not guarantee a faster neighbour.

`src/cuda/fused/options.rs`, the loader and the existing `tests/aot.rs` graph/artifact
control originated in `8c4952ad`. D2 (`24272601`) added full-body artifact import
verification. `Artifact::parse` regenerates and compares every approved body once;
disabling runtime emission does not remove this import work. No artifact format,
emitter, kernel arithmetic or provider default changes are required for G6.

The regression in `tests/startup/mod.rs` shares one `CudaProvider` native context
across the three catalogs. It uploads equal input bits once per catalog, then
reuses those exact resident handles for generated and specialization-disabled
ordinary execution at 1, 10 and 1,000 calls. Every output is fenced with `eval`;
the final output of each repetition group is checked against the independent
strict-bit rule. Explicit preparation must actually launch a neighbouring
schedule. Loaded/live counts stay fixed through application; the live count reaches
zero at catalog teardown while the shared context remains usable by the next policy.

The card's literal same-buffer comparison across provider configurations is not
available through the current safe API: compiled application requires the same
catalog (`plan/compile/apply.rs::admit` in core), and each `install_device` creates
its own backend wrapper. The controls therefore share the same buffers within a
policy and identical values and native context across policies; they do not
claim shared allocations across catalogs or a timed comparison.

## Deferred measurement contract

B1–B5 owns timing and promotion. Keep the current implementation as both the
task-initial and immediate incumbent. Compare the policies above and the ordinary
resident expression on the same GPU, fixed inputs and output lifetime, with an
odd 4,097-element chain and a 65,537-element control. Keep uploads outside repeated
execution and report them separately. Record GPU/driver/NVRTC versions, compiler,
binary and artifact identities, tuning policy, driver JIT-cache settings and
cache state. Record each phase separately: provider/context construction and
ordinary-kernel NVRTC, artifact import, fused compile/module loading, explicit
preparation, first completed production result, steady completed calls, teardown.

PTX artifacts retain driver JIT and possible lazy first-use work, so compile time
alone is insufficient; see NVIDIA's [Driver module API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MODULE.html).
Count `modules_loaded`, `modules_live`, `emitted`, `artifact_modules`, actual
schedule launches and preparation trials. Keep probes equivalent in compared
arms and disclose their cost. Report live tensor and pool backing, retained PTX,
temporary import/preparation bytes and independently observed driver memory.
The entry's PTX-length plus 4,096-byte-per-module charge
(`src/cuda/fused/provider/mod.rs::RESIDENT_ESTIMATE`) is an estimate, not measured
driver residency or a bound on peak memory; unknown driver bytes stay unknown.

For reuse counts R = 1, 10 and 1,000, retain paired completed latencies and 95%
intervals from independent processes. A transparent alternative is the arithmetic
`setup + preparation + first_completed_call + (R - 1) * steady_completed_call`,
using separately measured terms and identifying which totals are extrapolated.
Include final output retirement and teardown consistently. A warm-only win, an
inconclusive interval or a repeatable incumbent regression does not promote a
default. Artifact import, fewer modules and earlier preparation are candidate
cost changes, not speed claims.

## Runnable verification

Run from the repository root. The native cases require
the supported Linux CUDA runtime libraries and a working device; missing hardware
leaves these cases with the existing U5 hardware-verification owner.

```sh
cargo test \
  -p train-station --features cuda --test aot \
  repeated_resident_chain_bounds_modules_for_each_startup_policy
cargo test \
  -p train-station --features cuda --test aot \
  graph_launches_and_candidate_schedules_work_over_artifact_loaded_modules
cargo test \
  -p train-station --features cuda --lib \
  missing_library_reports_device_error_and_installation_hint
cargo test \
  -p train-station --no-default-features --test cuda_feature
```

The last two controls need no GPU. Y2 (`f712ce48`) replaced link-time CUDA library
requirements with runtime loading. The application-level artifact
control is the `gpu_fusion` example (`cargo run --release -p train-station-examples
--features cuda --bin gpu_fusion`); its deployment step requires `emitted 0` and positive
`artifact modules` counts, so the parsed bytes are the ones launched. Native artifact tests
exercise approved payload execution. G6 does not change that build path.
