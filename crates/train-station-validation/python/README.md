# Python PyTorch comparator

The Python worker runs one immutable worker request through PyTorch eager and returns the outputs and
gradients in the same frame format as the candidate and the LibTorch C++ shim. `compare.py` launches the
candidate, the native reference and this worker on one request and compares the three. Receipts contain no
clocks; the timed benchmark path adds them through the lifecycle ticket described below.

## Environment

The worker accepts exactly PyTorch `2.14.0+cu132`, the build that matches the reference LibTorch.
Create `.venv/` and keep the wheel in `target/validation/wheels/` as described in
[Reproduce the Python environment](../README.md#reproduce-the-python-environment);
`train-station-validate doctor` prints what was resolved.

`requirements.txt` pins the packages. The wheel's own dependencies include the CUDA runtime libraries, so
the install is about 6 GB; no GPU is needed for CPU runs. Benchmarks record the wheel's hash, so keep the
wheel file that the environment was installed from (the `--wheel` argument).

## Run

```sh
# the worker's own unit tests (no builds needed)
PYTHONPATH=crates/train-station-validation/python .venv/bin/python -B -m unittest discover \
  -s crates/train-station-validation/python/tests -p 'test_*.py'

# the three engines on one request
# (build the workers as in ../README.md, "Build the workers")
.venv/bin/python -B crates/train-station-validation/python/compare.py smoke \
  --python .venv/bin/python --candidate target/debug/train-station-candidate \
  --reference target/debug/train-station-reference \
  --wheel "$(ls target/validation/wheels/torch-*.whl)" --output target/validation/runs/python-smoke
.venv/bin/python -B crates/train-station-validation/python/compare.py replay target/validation/runs/python-smoke

# lint, as for all Python in the repository
ruff format --check crates/train-station-validation/python && ruff check crates/train-station-validation/python
```

Benchmarks use this worker through `train-station-validate compare --comparator python`; see
`crates/train-station-validation/README.md`.

## Files

| Files | Role |
|---|---|
| `reference.py`, `stdio.py`, `wire.py`, `protocol.py` | The worker entry point (`--stdio`), frame codec and request validation |
| `compare.py`, `verify_stdio.py`, `provenance.py` | Three-engine launcher and replay, stdio proof checks, Python and torch provenance |
| `recipes.py`, `operations.py`, `views.py` | Import of typed fixtures, public views and the operation counterparts |
| `graph_probe.py`, `historical_graph.py`, `functional_item.py`, `practical.py`, `iteration.py`, `construction.py` | Graph probes and multi-step recipes |
| `handoff_probe.py`, `memory_probe.py` | Ownership handoff and memory lifecycle probes |
| `workloads.py`, `workload_*.py`, `prepared_mlp.py`, `adamw.py`, `packet_oracle.py` | Packaged training workloads and their update packets |
| `lifecycle.py`, `timed_lifecycle.py`, `timed_literal.py`, `timed_wire.py`, `proof_wire.py` | The timing ticket: scopes, warm-up, owners and completion proofs |
| `admission.py`, `admission_graph.py`, `admission_recipes.py` | Untimed admission of benchmark cells |
| `tests/` | Unit tests for the files above |

## Behavior to know

- File-based correctness requests refuse timing tickets. The `--stdio` frontend accepts a lifecycle ticket
  with a TSPF stage envelope (ordered attributes, typed input fixtures, explicit cotangents); the outer
  request cannot supply a second seed.
- Scopes implemented: forward-cold, forward-warm, forward-backward, backward-only and retained-backward.
  Warm inputs are imported once; cold calls prepare fresh owners; every call resets leaf gradients,
  completes its work, synchronizes CUDA when used, and drops its owners before it counts.
- Two-stage alternation is admitted only for forward-warm with identical attributes. Process-cold needs
  controller-owned launch and exit evidence.
- Receipts bind request, fixture and outcome digests and re-import outputs and gradients strictly,
  including absent versus zero gradients. Ordinary requests compare exact bytes; the in-place AdamW
  trajectory uses the `f32-strict` budget for its parameter and moment payloads and an independent
  scalar F64 oracle.
- Provenance records the Python executable, torch build, installed wheel `RECORD`, mapped library hashes
  and the effective intra- and inter-op thread counts. File correctness uses one of each.
- The launcher runs `python -E -s -B` and keeps the interpreter path while hashing its resolved executable.
- Reverse-stride iteration is an explicit gap: a materialized flip cannot stand in for a live view.
