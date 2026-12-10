# train-station-validation

Correctness validation and benchmarks for `train-station`, compared against LibTorch (C++) and Python
PyTorch. The crate is not published.

Run every command from the repository root. Outputs go under `target/validation/` by convention; the
commands below use that layout. `train-station-validate help` lists the commands and the flags of
`validate`, `bench-list` and `compare`.

## Reference setup

Correctness compares with LibTorch 2.14.0 (C++); benchmarks also compare with PyTorch 2.14.0
(Python). Neither is committed (`/libtorch/` and `/.venv/` are ignored): each developer downloads
them from pytorch.org, under their own licences (BSD-3, plus NVIDIA's terms for the bundled CUDA
libraries). The native shim links LibTorch only in local builds and is never published.

| Variable | Meaning |
|---|---|
| `TS_LIBTORCH` | LibTorch install prefix (contains `share/cmake/Torch`), for example `libtorch/libtorch` |
| `TRAIN_STATION_REFERENCE_NATIVE_DIR` | Build directory of the native reference shim |
| `TRAIN_STATION_REFERENCE_ARCHIVE` | Archive of the LibTorch install whose hash records reference provenance |
| `LD_LIBRARY_PATH` | Must reach the shim and `$TS_LIBTORCH/lib` |
| `PYTHONPATH` | `crates/train-station-validation/python`, for the PyTorch worker |

The shim needs CMake 3.18 or newer and a C++20 compiler. LibTorch 2.14.0+cu132 is a CUDA build,
and its `TorchConfig.cmake` refuses to configure without a CUDA 13.2 toolkit: put the toolkit's
`bin/` (`nvcc`) on `PATH` and name it in `CUDA_HOME`. Name LibTorch's bundled NVRTC with
`CUDA_NVRTC_LIB` (CMake otherwise links the literal `CUDA_nvrtc_LIBRARY-NOTFOUND`), and set
`CMAKE_CUDA_ARCHITECTURES`: the shim compiles no device code, so any architecture the toolkit
supports, such as `75`, will do.

Build the native shim and the provenance archive once per LibTorch install, then export the
environment:

```sh
export TS_LIBTORCH=libtorch/libtorch
export CUDA_HOME=/path/to/cuda-13.2 PATH=/path/to/cuda-13.2/bin:$PATH
cmake -S crates/train-station-validation/native -B target/validation/native \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/$TS_LIBTORCH" \
  -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME" \
  -DCUDA_NVRTC_LIB="$PWD/$TS_LIBTORCH/lib/libnvrtc.so.13" \
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build target/validation/native -j
tar --sort=name --mtime=@0 --owner=0 --group=0 -cf target/validation/libtorch-installed.tar \
  -C "$(dirname "$TS_LIBTORCH")" "$(basename "$TS_LIBTORCH")"

export TRAIN_STATION_REFERENCE_NATIVE_DIR=$PWD/target/validation/native
export TRAIN_STATION_REFERENCE_ARCHIVE=$PWD/target/validation/libtorch-installed.tar
export LD_LIBRARY_PATH=$TRAIN_STATION_REFERENCE_NATIVE_DIR:$PWD/$TS_LIBTORCH/lib
export PYTHONPATH=$PWD/crates/train-station-validation/python
```

The archive uses sorted, zero-time entries so the same installation always hashes the same.

### Reproduce the Python environment

The Python comparator accepts exactly PyTorch `2.14.0+cu132`, the build that matches the LibTorch
above. Keep the downloaded wheel: benchmarks record its hash.

```sh
python3 -m venv .venv
.venv/bin/python -m pip download --no-deps -d target/validation/wheels \
  --index-url https://download.pytorch.org/whl/cu132 torch==2.14.0+cu132
.venv/bin/python -m pip install --find-links target/validation/wheels \
  -r crates/train-station-validation/python/requirements.txt
```

The pinned packages are in `crates/train-station-validation/python/requirements.txt`. It needs
Python 3.12 with `venv`, network access to `download.pytorch.org` and about 6 GB of disk (the CUDA
runtime libraries come with the wheel; no GPU is required for CPU benchmarks).

`train-station-validate doctor` prints what was resolved and what is missing.

## Vocabulary

| Word | Meaning |
|---|---|
| operation | A function under test: `add`, `matmul`, `softmax`. `add@f64` narrows to a dtype family. `train-station-validate operations` lists them. |
| pass | `forward`, `backward` or `workflow`. In benchmarks: forward scopes, backward scopes, or multi-operation graphs and packaged workloads. |
| scope | One timing scope: `process_cold`, `forward_cold`, `forward_warm`, `forward_backward`, `backward_only`, `retained_backward`. |
| case | One catalog row identified by `case_id`, scope and worker count. |

## Build the workers

The candidate must not link LibTorch (admission refuses a candidate that loaded it), so it is built
apart from the controller and the reference worker. Debug workers are enough for correctness; timed
runs need `--release` (debug timings are diagnostic only).

```sh
cargo build -p train-station-validation --bin train-station-candidate
cargo build -p train-station-validation --features libtorch-reference \
  --bin train-station-validate --bin train-station-reference
```

Add `--features cuda-provider` to both (`libtorch-reference,cuda-provider` for the second) for the
CUDA cases.

## Run one item

```sh
B=target/debug
$B/train-station-validate validate --operation add --profile release-cpu \
  --candidate $B/train-station-candidate --reference $B/train-station-reference \
  --output target/validation/runs/check-add
# one dtype family on every dispatch path; or only the backward gradients (a partial report)
#   --operation add@f64 --all-dispatch-paths
#   --operation add --pass backward

$B/train-station-validate bench-list --cases matmul- --scopes forward_warm   # nothing runs
$B/train-station-validate compare --comparator native \
  --candidate $B/train-station-candidate --reference $B/train-station-reference \
  --python .venv/bin/python --wheel target/validation/wheels/torch-2.14.0+cu132-*.whl \
  --case-id <case_id> --scope forward_warm --workers <workers> \
  --output target/validation/runs/bench-native-<case_id> --check
```

`--check` admits the case untimed. A timed comparison replaces it with
`--validated-run <validate output> --profile release-cpu` from release workers: a speed number is
eligible only when the same code path was validated. Copy `case_id`, `scope` and `requested_workers`
exactly from `bench-list`. `--comparator python` compares with PyTorch eager instead of LibTorch.

## Rust tests

```sh
# without LibTorch (as CI runs it)
cargo test --profile examples-test -p train-station-validation -- --test-threads=1
# with the reference setup
cargo test --profile examples-test -p train-station-validation --features libtorch-reference \
  -- --test-threads=1
```

`--test-threads=1` is required: tests that force a team size need the process-wide worker budget to
themselves. The `examples-test` profile (root `Cargo.toml`) has release optimization without the slow
per-executable LTO link.

Tests that start workers use the `train-station-candidate` and `train-station-reference` built by
the same command and `.venv/bin/python`. That command links LibTorch into its candidate, so the
benchmark preflight and `ml_workloads` tests, whose admission refuses such a candidate, also need one
built without the feature: build it with `cargo build -p train-station-validation --bin
train-station-candidate`, copy it out of `target/`, and name the copy in `TS_CANDIDATE_WORKER`. The preflight tests that replay packaged workloads run only when
`TS_WORKLOAD_FIXTURES` names the workload export described under Release panel.

Each test binary builds its own copy of the shipping ledger on one thread, so a serial run leaves most
CPUs idle; running the binaries from `cargo test --no-run` in parallel (each with `--test-threads=1`)
is much faster. A test that fails under heavy load should be re-run alone before it is reported as
failed.

## Release panel

The timed release panel compares the headline families with both engines on an otherwise idle host,
after one correctness bundle per operation and untimed admission of every panel group. The packaged
workload requests are exported once by the
`export::export_frozen_workload_requests_after_native_only_conditioning` test of the `ml_workloads`
target, which runs only when `TS_WORKLOAD_EXPORT` names the output directory
(`TS_CANDIDATE_WORKER` and `TS_REFERENCE_WORKER` name the workers), and passed with
`--workload-fixtures`.

| Group | Case id prefixes | Scopes |
|---|---|---|
| headline | `contraction-`, `functional-`, `conv2d-resnet`, `workload-package` | all |
| ops-core | elementwise, reduction, softmax, activation, cast and `_f64` families | `forward_warm`, `forward_backward` |
| layers | `training-attention`, `training-cross_entropy`, `training-layer_norm`, `training-rms_norm` | all |
| primitives | `training-primitive` | all |
| index-conv | `conv1d-`, `conv2d-`, `gather-`, `index_select-`, `scatter-`, `scatter_add-`, `masked_select-`, `masked_fill-`, `cumsum-`, `argmax-`, `argmin-` | `forward_warm`, `forward_backward`, `backward_only` |
| pow | `pow-grid`, `pow_scalar-grid` | all |

Panel comparisons use `--repeats 5 --blocks 10`.

## Layout

| Path | Holds |
|---|---|
| `src/correctness/` | Operation cases, the coverage ledger, oracles and the `validate` run |
| `src/benchmark/` | Timing scopes, the catalog census (`preflight/`), comparison and reports |
| `src/worker/` | The candidate and reference workers, the wire protocol and the controller commands |
| `src/contract/`, `src/fixture/` | Typed requests and the fixture format shared by both workers |
| `src/report/` | The JSONL report format, its verifier and `replay` |
| `src/ml_workload/` | Packaged training workloads |
| `src/developer/` | Timed workloads for the public extension and I/O surface (fusion providers, generators, optimizers, persistence, device queues, CUDA) |
| `src/experiment/` | Runtime mechanism variants measured against the incumbent, one module per trial arm |
| `catalog/` | Frozen inputs: `benchmarks.tsv` (every benchmark definition), `promotions.tsv`, `tuning.tsv` |
| `native/`, `python/` | The LibTorch C++ shim and the PyTorch worker the benchmarks compare with |
| `schema/` | The results schema |
| `tests/` | Integration tests, one directory per area |

## Case ids

Catalog and case ids describe what is measured, not where it came from. `workload-*` are packaged
workloads, `trial-*` are experiment trials and `arm-*` are the forced variants inside a trial (each trial
has an `arm-*-control` incumbent). `training-*` are the training-scope families, `family-*` and
`literal-*` the operation families and literal-call rows, `panel-*` the release panel, `promotion-*` the
kernel-promotion rows, `contraction-*` the single-contraction cases and `cuda-*` the device cases.

## Controller commands

`train-station-validate` provides `doctor`, `operations`, `validate`, `benchmark`, `bench-list`,
`compare`, `preflight`, `ledger`, `report --verify` and `replay`. `train-station-validate help`
documents the flags of `validate`, `bench-list` and `compare`.

## Reading results

`validate` writes `report.jsonl` plus the provenance files beside it; the run is accepted only when the
summary says every required supported-domain check passed against the reference. `compare` writes
`comparison.tsv` and a summary; rows state their speed eligibility and the reason when they have none.
