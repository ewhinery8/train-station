"""Strict re-import of a Python stdio sidecar and its actual request/outcome artifacts."""

import argparse
import json
import sys
from pathlib import Path

from compare import verify_identity
from proof_wire import decode, verify_request
from protocol import parse_request
from provenance import ENGINE_ID, TARGET_VERSION, digest, require_version
from recipes import SOURCE_FILES
from stdio import SCHEMA, TERMINAL
from timed_wire import decode as decode_timed
from timed_wire import verify as verify_timed
from wire import decode_checked

DIRECTORY = Path(__file__).resolve().parent
KEYS = {
    "schema",
    "engine_id",
    "mode",
    "timing_eligible",
    "terminal",
    "resolved_worker_budget",
    "python",
    "adapter",
    "protocol",
    "recipe_sources",
    "torch",
    "requests",
    "admissions",
}
REQUEST_KEYS = {
    "case_id",
    "request_sha256",
    "fixture_sha256",
    "outcome_sha256",
    "run_kind",
    "completed_calls",
    "effective_workers",
}


def verify(path: Path, python: Path, artifacts: tuple[tuple[Path, Path], ...]) -> dict[str, object]:
    record = json.loads(path.read_bytes())
    if (
        set(record) != KEYS
        or record["schema"] != SCHEMA
        or record["engine_id"] != ENGINE_ID
        or record["mode"] != "eager"
        or type(record["timing_eligible"]) is not bool
        or record["terminal"] != TERMINAL
        or record["admissions"] != []
    ):
        raise ValueError("Python stdio engine/schema/terminal identity mismatch")
    budget = record["resolved_worker_budget"]
    if type(budget) is not int or budget <= 0:
        raise ValueError("missing resolved stdio worker budget")
    verify_identity(record["python"]["executable"], python)
    for name in ("version", "implementation", "platform"):
        if not isinstance(record["python"][name], str) or not record["python"][name]:
            raise ValueError("missing actual Python runtime identity")
    verify_identity(record["adapter"], DIRECTORY / "reference.py")
    verify_identity(record["protocol"], DIRECTORY / "protocol.py")
    sources = record["recipe_sources"]
    if not isinstance(sources, list) or len(sources) != len(SOURCE_FILES):
        raise ValueError("Python stdio recipe source set differs")
    for source, name in zip(sources, SOURCE_FILES):
        verify_identity(source, DIRECTORY / name)
    torch = record["torch"]
    require_version(torch["version"], TARGET_VERSION)
    require_version(torch["distribution_version"], TARGET_VERSION)
    revision = torch["source_revision"]
    if len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision):
        raise ValueError("missing installed Torch build revision")
    for name in ("intraop_threads", "interop_threads"):
        if type(torch[name]) is not int or torch[name] <= 0:
            raise ValueError("missing effective Torch thread count")
    if torch["interop_threads"] != 1 or not torch["build_config"]:
        raise ValueError("unexpected Torch interop budget or missing build configuration")
    for name in ("installed_record", "module", "extension"):
        verify_identity(torch[name])
    if torch["loaded_libraries_method"] == "proc-self-maps":
        if not torch["loaded_libraries"]:
            raise ValueError("missing actual Python loaded Torch libraries")
        for library in torch["loaded_libraries"]:
            verify_identity(library)
    elif sys.platform.startswith("linux") or torch["loaded_libraries_method"] != "unavailable":
        raise ValueError("missing Python library mapping observation")
    requests = record["requests"]
    if not isinstance(requests, list) or len(requests) != len(artifacts):
        raise ValueError("Python sidecar request coverage differs from supplied artifacts")
    has_timed = False
    for observed, (request_path, outcome_path) in zip(requests, artifacts):
        raw, outcome = request_path.read_bytes(), outcome_path.read_bytes()
        request = parse_request(raw)
        expected = {
            "case_id": request.case_id,
            "request_sha256": digest(raw),
            "fixture_sha256": digest(request.fixture),
            "outcome_sha256": digest(outcome),
            "run_kind": request.run_kind,
        }
        if (
            type(observed.get("run_kind")) is not int
            or type(observed.get("effective_workers")) is not int
            or not isinstance(observed.get("completed_calls"), list)
            or any(type(value) is not int or value <= 0 for value in observed["completed_calls"])
        ):
            raise ValueError("Python sidecar completion facts must be positive integer counts")
        if set(observed) != REQUEST_KEYS or any(
            observed[name] != value for name, value in expected.items()
        ):
            raise ValueError("Python stdio canonical request/outcome identity mismatch")
        if request.run_kind in (0, 1) and request.ticket is not None:
            completed = decode_timed(outcome, request.case_id)
            verify_timed(request, completed, budget)
            calls, workers = [completed.iterations] * len(completed.owner_walls), completed.workers
            has_timed = True
        elif request.run_kind == 3:
            completed = decode(outcome, request.case_id)
            verify_request(request, completed, budget)
            calls, workers = list(completed.calls), completed.workers
        else:
            decode_checked(outcome, request.case_id)
            calls, workers = [1], budget
        if observed["completed_calls"] != calls or observed["effective_workers"] != workers:
            raise ValueError("Python sidecar/wire completion counts or budget differ")
    if record["timing_eligible"] != has_timed:
        raise ValueError("Python sidecar timing eligibility differs from actual outcomes")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sidecar", type=Path)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--request", action="append", type=Path, default=[])
    parser.add_argument("--outcome", action="append", type=Path, default=[])
    arguments = parser.parse_args()
    try:
        if len(arguments.request) != len(arguments.outcome):
            raise ValueError("each canonical request requires one actual outcome artifact")
        record = verify(
            arguments.sidecar, arguments.python, tuple(zip(arguments.request, arguments.outcome))
        )
        print(
            json.dumps(
                {
                    "status": "pass",
                    "engine_id": ENGINE_ID,
                    "requests": len(record["requests"]),
                    "terminal": TERMINAL,
                    "timing_eligible": record["timing_eligible"],
                }
            )
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"Python stdio replay rejected: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
