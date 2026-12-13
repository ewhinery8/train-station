"""Real Python eager worker with distinct correctness, proof and opt-in timing modes."""

import argparse
import json
import struct
import sys
from importlib import metadata
from pathlib import Path

from protocol import parse_request
from provenance import (
    ENGINE_ID,
    SCHEMA,
    TARGET_VERSION,
    digest,
    file_identity,
    initialize,
    require_version,
    runtime_identity,
)
from recipes import LIFECYCLE, execute
from wire import encode_checked, encode_output

__all__ = [
    "ENGINE_ID",
    "SCHEMA",
    "TARGET_VERSION",
    "digest",
    "file_identity",
    "require_version",
    "run",
]


def run(request_bytes: bytes, expected_version: str) -> dict[str, object]:
    request = parse_request(request_bytes)
    if request.run_kind == 3 or request.ticket is not None:
        raise ValueError("lifecycle tickets use the explicitly identified --stdio frontend")
    torch = initialize(expected_version)
    if request.device == "cuda:0" and not torch.cuda.is_available():
        raise ValueError("requested CUDA Python device is unavailable")
    observations = execute(request, torch)
    outputs, gradients = observations["outputs"], observations["gradients"]
    outcome = (
        encode_output(request.case_id, outputs[0])
        if request.legacy
        else encode_checked(request.case_id, (outputs, gradients))
    )
    return {
        "schema": SCHEMA,
        "engine_id": ENGINE_ID,
        "mode": "eager",
        "scope": "correctness-protocol-only",
        "case_id": request.case_id,
        "request_sha256": digest(request_bytes),
        "fixture_sha256": digest(request.fixture),
        "outcome_frame_hex": outcome.hex(),
        "outcome_sha256": digest(outcome),
        "completed_calls": 1,
        "completed_elements": observations["completed_elements"],
        "operation": request.operation,
        "semantic_version": request.semantic_version,
        "run_kind": request.run_kind,
        "lifecycle": LIFECYCLE,
        "output_metadata": [
            {"shape": list(output.shape), "dtype": dtype}
            for output, dtype in zip(outputs, observations["output_dtypes"])
        ],
        "gradient_metadata": [
            None if gradient is None else {"shape": list(gradient.shape), "dtype": dtype}
            for gradient, dtype in zip(gradients, observations["gradient_dtypes"])
        ],
        "completion": "synchronous-cpu-logical-byte-export"
        if request.device == "cpu"
        else "cuda-synchronize-before-and-after-operation-and-host-export",
        "synchronization_count": 0 if request.device == "cpu" else 2,
        "output_dtype": observations["output_dtypes"][0],
        "output_device": request.device,
        **runtime_identity(torch, request.device),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--request", type=Path)
    mode.add_argument("--stdio", action="store_true")
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--resolved-workers", type=int, default=1)
    parser.add_argument("--expected-version", default=TARGET_VERSION)
    arguments = parser.parse_args()
    try:
        if arguments.stdio:
            from stdio import serve

            if arguments.provenance is None:
                raise ValueError("--stdio requires a provenance sidecar path")
            serve(arguments, initialize(arguments.expected_version))
        else:
            if arguments.provenance is not None:
                raise ValueError("file correctness receipt does not use --provenance")
            receipt = run(arguments.request.read_bytes(), arguments.expected_version)
            print(json.dumps(receipt, sort_keys=True, allow_nan=False))
    except (
        ImportError,
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        struct.error,
        OverflowError,
        IndexError,
        KeyError,
        metadata.PackageNotFoundError,
    ) as error:
        print(f"Python comparator setup/execution failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
