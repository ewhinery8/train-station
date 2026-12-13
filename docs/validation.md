# <img src="assets/icons/scheduler.png" height="44" align="absmiddle" alt=""> Validation

How to check Train Station against LibTorch and PyTorch on your own machine with the
`train-station-validation` crate. Run every command from the repository root.

## What it proves

- **Correctness.** Each operation's forward results and gradients match LibTorch 2.14.0 (C++),
  case by case, on every dispatch path you ask for.
- **Timing.** Benchmarks compare the same work with LibTorch and with PyTorch 2.14.0 eager (Python).
  A speed number counts only when the same code path passed correctness first.
- **Support ledger.** `ledger` generates [`docs/support-ledger/`](support-ledger/README.md): every
  registered operation by dtype, device and forward or gradient support.

The crate is a development tool: it is not published.

## At a glance

| Task | Command |
|---|---|
| Tests without LibTorch (as CI) | `cargo test --profile examples -p train-station-validation -- --test-threads=1` |
| Regenerate the support ledger | `cargo run --profile examples -p train-station-validation --bin train-station-validate -- ledger` |
| Check the ledger is current (as CI) | add `--check` to the command above |
| Check one operation against LibTorch | `train-station-validate validate --operation add ...` ([below](#run-one-operation)) |
| List commands and flags | `train-station-validate help` |

Everything except the first three rows needs the [reference setup](#reference-setup).

## Reference setup

LibTorch and PyTorch are not in the repository (`/libtorch/` and `/.venv/` are ignored). Download
them yourself; see [Licensing](#licensing).

1. **LibTorch.** From [pytorch.org](https://pytorch.org/get-started/locally/) choose LibTorch,
   Linux, C++ and CUDA 13.2, download the shared-with-deps archive for 2.14.0, and unzip it into
   `libtorch/` at the repository root. `libtorch/libtorch/build-version` must read `2.14.0+cu132`.
2. **Native shim and environment**, below.
3. **Python environment** for the PyTorch comparator, below.

| Variable | Meaning |
|---|---|
| `TS_LIBTORCH` | LibTorch install prefix (contains `share/cmake/Torch`), for example `libtorch/libtorch` |
| `TRAIN_STATION_REFERENCE_NATIVE_DIR` | Build directory of the native reference shim |
| `TRAIN_STATION_REFERENCE_ARCHIVE` | Archive of the LibTorch install; its hash records reference provenance |
| `LD_LIBRARY_PATH` | Must reach the shim and `$TS_LIBTORCH/lib` |
| `PYTHONPATH` | `crates/train-station-validation/python`, for the PyTorch worker |

### Native shim

Needs CMake 3.18+, a C++20 compiler and a CUDA 13.2 toolkit: LibTorch 2.14.0+cu132 is a CUDA build
and its `TorchConfig.cmake` refuses to configure without one. `CUDA_NVRTC_LIB` names LibTorch's
bundled NVRTC (otherwise CMake links `CUDA_nvrtc_LIBRARY-NOTFOUND`). The shim compiles no device
code, so any supported `CMAKE_CUDA_ARCHITECTURES` works. Build once per LibTorch install:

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

The archive uses sorted, zero-time entries, so the same install always hashes the same.

### Python environment

The PyTorch worker accepts exactly `torch 2.14.0+cu132`, the build that matches LibTorch. Keep the
downloaded wheel: benchmarks record its hash (it is the `--wheel` argument). Needs Python 3.12 with
`venv`, access to `download.pytorch.org` and about 6 GB of disk; no GPU for CPU benchmarks.

```sh
python3 -m venv .venv
.venv/bin/python -m pip download --no-deps -d target/validation/wheels \
  --index-url https://download.pytorch.org/whl/cu132 torch==2.14.0+cu132
.venv/bin/python -m pip install --find-links target/validation/wheels \
  -r crates/train-station-validation/python/requirements.txt
```

### CUDA

CUDA cases need a CUDA 13 driver and a complete NVRTC 13.x runtime (`libnvrtc.so.13` plus its
matching builtins library). Set `CUDA_NVRTC_LIB_DIR` to the NVRTC directory **and** add the same
directory to `LD_LIBRARY_PATH`: the loader uses `CUDA_NVRTC_LIB_DIR` only for `libnvrtc.so.13`
itself, and NVRTC finds its builtins through the system loader. See [CUDA](cuda.md).

## Build the workers

The candidate (Train Station) must not link LibTorch, so it is built apart from the controller and
the reference worker. Correctness runs use the `examples` profile; timed runs need `--release`.

```sh
cargo build --profile examples -p train-station-validation --bin train-station-candidate
cargo build --profile examples -p train-station-validation --features libtorch-reference \
  --bin train-station-validate --bin train-station-reference
```

For CUDA cases add `--features cuda-provider` to the first command and use
`--features libtorch-reference,cuda-provider` in the second.

Check the setup: `train-station-validate doctor --candidate PATH --reference PATH --output DIR`
writes `doctor-setup.json` with the status of each worker and the reason when one is unusable.

## Run

### Run one operation

```sh
B=target/examples
$B/train-station-validate validate --operation add --profile release-cpu \
  --candidate $B/train-station-candidate --reference $B/train-station-reference \
  --output target/validation/runs/check-add
```

- `--operation add@f64 --all-dispatch-paths`: one dtype family on every dispatch path.
- `--pass backward` (or `forward`): only that pass; a diagnostic, partial report.
- `train-station-validate operations` lists every operation name.

### Run a benchmark case

```sh
$B/train-station-validate bench-list --cases matmul- --scopes forward_warm   # lists, runs nothing
$B/train-station-validate compare --comparator native \
  --candidate $B/train-station-candidate --reference $B/train-station-reference \
  --python .venv/bin/python --wheel target/validation/wheels/torch-2.14.0+cu132-*.whl \
  --case-id <case_id> --scope forward_warm --workers <workers> \
  --output target/validation/runs/bench-native-<case_id> --check
```

- Copy `case_id`, `scope` and `requested_workers` exactly from `bench-list` (`0` is automatic).
- `--check` admits the case without timing. For a timed run, use release workers and replace it
  with `--validated-run <validate output> --profile release-cpu`.
- `--comparator python` compares with PyTorch eager instead of LibTorch.
- A suite: pass case prefixes and scopes instead of one cell (`--cases PREFIX,... --scopes
  SCOPE,...`); `--quick` takes a small diagnostic selection.

### Run the Rust tests

```sh
# without LibTorch (as CI)
cargo test --profile examples -p train-station-validation -- --test-threads=1
# with the reference setup
cargo test --profile examples -p train-station-validation --features libtorch-reference \
  -- --test-threads=1
```

- `--test-threads=1` is required here and for the core crate's tests: tests that force a team size
  need the process-wide worker budget to themselves.
- `examples` (root `Cargo.toml`) is release optimization without the slow per-binary LTO link.
- Tests that start workers use the `train-station-candidate` and `train-station-reference` built by
  the same command, and `.venv/bin/python`.
- The `--features libtorch-reference` run links LibTorch into its candidate. The benchmark
  preflight and `ml_workloads` tests refuse such a candidate, so build one without the feature
  (`cargo build -p train-station-validation --bin train-station-candidate`), copy it out of
  `target/` and name the copy in `TS_CANDIDATE_WORKER`.
- Preflight tests that replay packaged workloads run only when `TS_WORKLOAD_FIXTURES` names the
  [workload export](#release-panel).
- Faster: build with `cargo test --no-run` and run the test binaries in parallel, each with
  `--test-threads=1`. Re-run a test that fails under load alone before reporting it.

### Run the PyTorch worker checks

```sh
PYTHONPATH=crates/train-station-validation/python .venv/bin/python -B -m unittest discover \
  -s crates/train-station-validation/python/tests -p 'test_*.py'
ruff format --check crates/train-station-validation/python
ruff check crates/train-station-validation/python
```

`python/compare.py smoke` runs the candidate, LibTorch and PyTorch on one request and compares all
three; `compare.py replay <output>` re-checks a stored run.

## Release panel

The release panel times the headline families against both engines on an otherwise idle host, after
one correctness run per operation and untimed admission (`--check`) of every group. Panel
comparisons use `--repeats 5 --blocks 10`.

| Group | Case id prefixes | Scopes |
|---|---|---|
| headline | `contraction-`, `functional-`, `conv2d-resnet`, `workload-package` | all |
| ops-core | elementwise, reduction, softmax, activation, cast and `_f64` families | `forward_warm`, `forward_backward` |
| layers | `training-attention`, `training-cross_entropy`, `training-layer_norm`, `training-rms_norm` | all |
| primitives | `training-primitive` | all |
| index-conv | `conv1d-`, `conv2d-`, `gather-`, `index_select-`, `scatter-`, `scatter_add-`, `masked_select-`, `masked_fill-`, `cumsum-`, `argmax-`, `argmin-` | `forward_warm`, `forward_backward`, `backward_only` |
| pow | `pow-grid`, `pow_scalar-grid` | all |

Packaged workload cases need the workload export, passed with `--workload-fixtures DIR`. Produce it
once with the `export_frozen_workload_requests_after_native_only_conditioning` test of the
`ml_workloads` target, which runs only when `TS_WORKLOAD_EXPORT` names the output directory
(`TS_CANDIDATE_WORKER` and `TS_REFERENCE_WORKER` name the workers).

## Reading results

- `validate` writes `report.jsonl` and its provenance files. The run passes only when the summary
  says every required supported-domain check passed against the reference.
- `report --verify DIR` checks a stored run's schema, completeness and artifacts; `replay` re-runs
  one stored case and fails if the verdict does not reproduce.
- `compare` writes `comparison.tsv` and a summary. Each row states whether it is eligible as a speed
  result and, if not, why.
- Scopes: `process_cold`, `forward_cold`, `forward_warm`, `forward_backward`, `backward_only`,
  `retained_backward`.
- Case id prefixes: `family-*` operation families, `training-*` training scopes, `contraction-*`
  single contractions, `workload-*` packaged workloads, `panel-*` release panel, `cuda-*` device
  cases, `trial-*` and `arm-*` experiment trials and their variants.

## Controller commands

`train-station-validate COMMAND`; `help` prints the flags of `validate`, `bench-list` and `compare`.

| Command | Does |
|---|---|
| `doctor --candidate P [--reference P] --output DIR` | Inspects the workers and writes `doctor-setup.json` |
| `operations` | Lists the operations `validate` accepts |
| `validate --operation OP --profile release-cpu ...` | Correctness against LibTorch |
| `bench-list [--cases ...] [--scopes ...]` | Lists benchmark cases as TSV; runs nothing |
| `compare --comparator native\|python ...` | Admits (`--check`) or times cases against a reference |
| `benchmark --validated-run DIR --profile P --scopes S --output DIR` | Timed benchmark of a validated run |
| `preflight ...` | Benchmark catalog census and admission |
| `ledger [--check] [--require-complete] [--output DIR]` | Writes or checks `docs/support-ledger/` |
| `report --verify DIR` | Verifies a stored report |
| `replay --run DIR --case ID --check C --candidate P --reference P --output DIR` | Replays one case; `--minimize` shrinks it |

## Licensing

LibTorch (BSD-3, plus NVIDIA's terms for the bundled CUDA libraries) and PyTorch are downloaded by
each developer from pytorch.org under their own licences. They are never committed or
redistributed, and the native shim links LibTorch only in local builds.
