"""Launch or replay real three-engine correctness requests. No clocks are collected."""

import argparse
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

from packet_oracle import POLICY as ADAMW_POLICY
from packet_oracle import applicable as adamw_applicable
from packet_oracle import check as check_adamw
from protocol import (
    OperationRequest,
    parse_request,
    smoke_request,
)
from recipes import LIFECYCLE, SOURCE_FILES
from reference import ENGINE_ID, SCHEMA, TARGET_VERSION, digest, file_identity, require_version
from wire import (
    MAX_FRAME,
    Operand,
    Reader,
    decode_checked,
    decode_output,
    frame,
    take_frame,
    validate_tensor,
)

DIRECTORY = Path(__file__).resolve().parent


def verify_identity(record: dict[str, object], expected: Path | None = None) -> None:
    path = Path(record["path"])
    if expected is not None and path != expected.resolve(strict=True):
        raise ValueError("executable/adapter identity path mismatch")
    if record != file_identity(path):
        raise ValueError(f"file identity changed: {path}")


def verify_outcome(
    encoded: bytes, request: OperationRequest, receipt: dict[str, object]
) -> tuple[tuple[Operand, ...], tuple[Operand | None, ...]]:
    outputs, gradients, _ = decode_checked(encoded, request.case_id)
    if "output_metadata" not in receipt:
        if not request.legacy:
            raise ValueError("missing typed output/lifecycle proof")
        output = decode_output(encoded, request.case_id)
        if output.shape != request.output_shape:
            raise ValueError("Python outcome digest/metadata mismatch")
        return (output,), ()
    metadata = receipt["output_metadata"]
    if (
        not isinstance(metadata, list)
        or len(outputs) != len(request.inputs.output_ordinals)
        or len(metadata) != len(outputs)
    ):
        raise ValueError("output count/ordinal mismatch")
    for output, description in zip(outputs, metadata):
        if not isinstance(description, dict) or set(description) != {"shape", "dtype"}:
            raise ValueError("invalid output metadata")
        if list(output.shape) != description["shape"]:
            raise ValueError("output shape differs from declared metadata")
        validate_tensor(output, description["dtype"])
    if request.output_shape is not None and outputs[0].shape != request.output_shape:
        raise ValueError("Python outcome digest/metadata mismatch")
    if request.output_dtype is not None and metadata[0]["dtype"] != request.output_dtype:
        raise ValueError("output dtype differs from declared recipe")
    if receipt["output_dtype"] != metadata[0]["dtype"]:
        raise ValueError("output dtype identity mismatch")
    expected_count = len(request.inputs.views) if request.run_kind == 1 else 0
    descriptions = receipt.get("gradient_metadata")
    if (
        len(gradients) != expected_count
        or not isinstance(descriptions, list)
        or len(descriptions) != expected_count
    ):
        raise ValueError("gradient demand/count mismatch")
    bases = {base.name: base for base in request.inputs.bases}
    for gradient, description, view in zip(gradients, descriptions, request.inputs.views):
        if gradient is None:
            if view.leaf_id is not None and request.operation in (
                "add",
                "mul",
                "add_f64",
                "mul_f64",
            ):
                raise ValueError("missing demanded Add/Mul gradient")
            if description is not None:
                raise ValueError("gradient presence differs from receipt")
            continue
        if view.leaf_id is None or description is None:
            raise ValueError("unexpected gradient for an undemanded input")
        base = bases[view.base_id]
        if (
            description != {"shape": list(base.tensor.shape), "dtype": base.dtype}
            or gradient.shape != base.tensor.shape
        ):
            raise ValueError("gradient leaf metadata mismatch")
        validate_tensor(gradient, base.dtype)
    return outputs, gradients


def verify_receipt(
    receipt: dict[str, object], request_bytes: bytes, installation: tuple[Path, str]
) -> None:
    request = parse_request(request_bytes)
    executable, version = installation
    expected = {
        "schema": SCHEMA,
        "engine_id": ENGINE_ID,
        "mode": "eager",
        "scope": "correctness-protocol-only",
        "case_id": request.case_id,
        "request_sha256": digest(request_bytes),
        "fixture_sha256": digest(request.fixture),
        "completion": "synchronous-cpu-logical-byte-export"
        if request.device == "cpu"
        else "cuda-synchronize-before-and-after-operation-and-host-export",
        "output_device": request.device,
    }
    if request.output_dtype is not None:
        expected["output_dtype"] = request.output_dtype
    if not request.legacy or "lifecycle" in receipt:
        expected.update(
            operation=request.operation,
            semantic_version=request.semantic_version,
            run_kind=request.run_kind,
            lifecycle=LIFECYCLE,
        )
    if any(receipt.get(name) != value for name, value in expected.items()):
        raise ValueError("Python engine, request, fixture or completion identity mismatch")
    if type(receipt.get("completed_calls")) is not int or receipt["completed_calls"] != 1:
        raise ValueError("missing completed work")
    fences = 0 if request.device == "cpu" else 2
    if (
        type(receipt.get("synchronization_count")) is not int
        or receipt["synchronization_count"] != fences
    ):
        raise ValueError("missing required device synchronization")
    outcome = bytes.fromhex(receipt["outcome_frame_hex"])
    outputs, _ = verify_outcome(outcome, request, receipt)
    elements = sum(math.prod(output.shape) for output in outputs)
    if (
        type(receipt.get("completed_elements")) is not int
        or receipt["completed_elements"] != elements
    ):
        raise ValueError("missing completed work")
    if digest(outcome) != receipt["outcome_sha256"]:
        raise ValueError("Python outcome digest/metadata mismatch")
    verify_identity(receipt["python"]["executable"], executable)
    verify_identity(receipt["adapter"], DIRECTORY / "reference.py")
    verify_identity(receipt["protocol"], DIRECTORY / "protocol.py")
    if not request.legacy or "recipe_sources" in receipt:
        sources = receipt.get("recipe_sources")
        expected_sources = SOURCE_FILES
        if not isinstance(sources, list) or len(sources) != len(expected_sources):
            raise ValueError("missing recipe source identities")
        for source, filename in zip(sources, expected_sources):
            verify_identity(source, DIRECTORY / filename)
    for name in ("version", "implementation", "platform"):
        if not receipt["python"][name]:
            raise ValueError("missing Python runtime identity")
    torch = receipt["torch"]
    require_version(torch["version"], version)
    require_version(torch["distribution_version"], version)
    if request.device == "cuda:0" and torch["cuda_available"] is not True:
        raise ValueError("missing actual Python CUDA capability")
    for name in ("intraop_threads", "interop_threads"):
        if type(torch[name]) is not int or torch[name] != 1:
            raise ValueError("Python effective thread count mismatch")
    if torch["executed_device"] != request.device or not torch["build_config"]:
        raise ValueError("missing effective Python build/device identity")
    revision = torch["source_revision"]
    if len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision):
        raise ValueError("invalid installed torch build identity")
    for field in ("installed_record", "module", "extension"):
        verify_identity(torch[field])
    method = torch["loaded_libraries_method"]
    if method == "proc-self-maps":
        if not torch["loaded_libraries"]:
            raise ValueError("missing Python loaded library identities")
        for library in torch["loaded_libraries"]:
            verify_identity(library)
    elif method != "unavailable" or sys.platform.startswith("linux"):
        raise ValueError("missing Python loaded library observation")


def invoke(command: list[str], payload: bytes | None, timeout: float) -> bytes:
    completed = subprocess.run(
        command,
        input=payload if payload is not None else b"",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr[:4096].decode(errors="replace")
        raise ValueError(f"comparator process failed ({completed.returncode}): {detail}")
    if len(completed.stdout) > 2 * MAX_FRAME + 1024 * 1024:
        raise ValueError("comparator output exceeds protocol limit")
    return completed.stdout


def run_worker(executable: Path, request: bytes, role: int, timeout: float) -> bytes:
    handshake = b"TSWP\x01" + bytes([role]) + struct.pack("<I", MAX_FRAME)
    result = invoke([str(executable)], frame(1, handshake) + request, timeout)
    reader = Reader(result)
    reply = take_frame(reader, 1)
    if reply != handshake:
        raise ValueError("candidate/native worker handshake role/limit mismatch")
    outcome = reader.take(len(reader.data) - reader.offset)
    decode_checked(outcome, parse_request(request).case_id)
    return outcome


def verify_comparison(directory: Path) -> dict[str, object]:
    record = json.loads((directory / "comparison.json").read_bytes())
    if record["schema"] not in ("train-station-b2-comparison-v1", "train-station-b3-comparison-v1"):
        raise ValueError("comparison schema mismatch")
    request_bytes = (directory / "request.bin").read_bytes()
    request = parse_request(request_bytes)
    if record["request_sha256"] != digest(request_bytes):
        raise ValueError("comparison request digest mismatch")
    if record["scope"] != "correctness-protocol-only" or record["timing_eligible"] is not False:
        raise ValueError("correctness receipt cannot be timing evidence")
    receipt = json.loads((directory / "python.json").read_bytes())
    python = Path(record["python_executable"])
    verify_receipt(receipt, request_bytes, (python, record["expected_torch_version"]))
    verify_identity(record["launcher"], DIRECTORY / "compare.py")
    if record["wheel"] is not None:
        verify_identity(record["wheel"])
    if not request.legacy and record.get("lifecycle") != LIFECYCLE:
        raise ValueError("comparison lifecycle identity mismatch")
    observed = []
    for engine, filename in (("candidate", "candidate.bin"), ("libtorch", "libtorch.bin")):
        engine_record = record[engine]
        if engine_record["engine_id"] != engine:
            raise ValueError("substituted candidate/native engine label")
        verify_identity(engine_record["executable"])
        if engine_record["executable"]["sha256"] == receipt["python"]["executable"]["sha256"]:
            raise ValueError("Python executable substituted for a native worker")
        encoded = (directory / filename).read_bytes()
        if digest(encoded) != engine_record["outcome_sha256"]:
            raise ValueError("candidate/native outcome digest mismatch")
        observed.append(verify_outcome(encoded, request, receipt))
    observed.append(verify_outcome(bytes.fromhex(receipt["outcome_frame_hex"]), request, receipt))
    if adamw_applicable(request):
        if record.get("comparison_policy") != ADAMW_POLICY:
            raise ValueError("AdamW comparison policy identity mismatch")
        verify_identity(record["comparison_oracle"], DIRECTORY / "packet_oracle.py")
        record["checked_comparison"] = compare_outcomes(request, observed)
    else:
        compare_outcomes(request, observed)
    outputs = observed[0][0]
    if request_bytes in (smoke_request(), smoke_request("cuda:0")):
        expected = struct.pack("<6f", 4, 5, 6, 5, 6, 7)
        if outputs[0].data != expected:
            raise ValueError("fixed broadcast Add values are wrong")
    return record


def compare_outcomes(
    request: OperationRequest,
    observed: list[tuple[tuple[Operand, ...], tuple[Operand | None, ...]]],
) -> dict[str, int | float | str]:
    if not adamw_applicable(request):
        if any(outcome != observed[0] for outcome in observed):
            raise ValueError("candidate, native and Python output/gradient metadata/values differ")
        return {"policy": "bit-exact"}
    if len(observed) != 3 or any(len(outputs) != 1 for outputs, _ in observed):
        raise ValueError("AdamW needs exactly one packet from each role")
    if any(gradients != observed[0][1] for _, gradients in observed):
        raise ValueError("AdamW external gradient metadata/values differ")
    return check_adamw(request, tuple(outputs[0] for outputs, _ in observed))


def smoke(arguments: argparse.Namespace) -> None:
    if arguments.timeout <= 0 or not math.isfinite(arguments.timeout):
        raise ValueError("timeout must be finite and positive")
    executable = arguments.python.absolute()
    if not executable.is_file():
        raise ValueError("Python executable is unavailable")
    candidate = arguments.candidate.resolve(strict=True)
    native = arguments.reference.resolve(strict=True)
    if arguments.cuda and arguments.request:
        raise ValueError(
            "--cuda selects the fixed GPU smoke; use the force identity inside --request"
        )
    request = (
        arguments.request.read_bytes()
        if arguments.request
        else smoke_request("cuda:0" if arguments.cuda else "cpu")
    )
    parse_request(request)
    directory = arguments.output.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    request_path = directory / "request.bin"
    request_path.write_bytes(request)
    command = [
        str(executable),
        "-E",
        "-s",
        "-B",
        str(DIRECTORY / "reference.py"),
        "--request",
        str(request_path),
        "--expected-version",
        arguments.expected_version,
    ]
    raw_receipt = invoke(command, None, arguments.timeout)
    receipt = json.loads(raw_receipt)
    verify_receipt(receipt, request, (executable, arguments.expected_version))
    (directory / "python.json").write_bytes(raw_receipt)
    candidate_result = run_worker(candidate, request, 1, arguments.timeout)
    native_result = run_worker(native, request, 2, arguments.timeout)
    (directory / "candidate.bin").write_bytes(candidate_result)
    (directory / "libtorch.bin").write_bytes(native_result)
    record = {
        "schema": "train-station-b2-comparison-v1"
        if parse_request(request).legacy
        else "train-station-b3-comparison-v1",
        "lifecycle": LIFECYCLE,
        "comparison_policy": ADAMW_POLICY
        if adamw_applicable(parse_request(request))
        else "bit-exact",
        "comparison_oracle": file_identity(DIRECTORY / "packet_oracle.py")
        if adamw_applicable(parse_request(request))
        else None,
        "scope": "correctness-protocol-only",
        "timing_eligible": False,
        "request_sha256": digest(request),
        "python_executable": str(executable),
        "expected_torch_version": arguments.expected_version,
        "python_command": command,
        "launcher": file_identity(Path(__file__)),
        "wheel": file_identity(arguments.wheel) if arguments.wheel else None,
        "wheel_reason": None
        if arguments.wheel
        else "original wheel archive not supplied; installed RECORD and loaded files captured",
        "candidate": {
            "engine_id": "candidate",
            "executable": file_identity(candidate),
            "outcome_sha256": digest(candidate_result),
        },
        "libtorch": {
            "engine_id": "libtorch",
            "executable": file_identity(native),
            "outcome_sha256": digest(native_result),
            "thread_count": 1,
            "thread_count_source": "native_device::configuration(request,None); reference_context_create sets at::set_num_threads(1); actual team unobserved",
        },
    }
    (directory / "comparison.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    checked = verify_comparison(directory)
    print(
        json.dumps(
            {
                "status": "pass",
                "engines": ["candidate", "libtorch", ENGINE_ID],
                "completed_calls_per_engine": 1,
                "completed_elements_per_engine": receipt["completed_elements"],
                "output": str(directory),
                "timing_eligible": False,
                "checked_comparison": checked.get("checked_comparison", {"policy": "bit-exact"}),
            },
            sort_keys=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("smoke")
    launch.add_argument("--python", required=True, type=Path)
    launch.add_argument("--candidate", required=True, type=Path)
    launch.add_argument("--reference", required=True, type=Path)
    launch.add_argument("--output", required=True, type=Path)
    launch.add_argument("--request", type=Path)
    launch.add_argument("--cuda", action="store_true")
    launch.add_argument("--wheel", type=Path)
    launch.add_argument("--expected-version", default=TARGET_VERSION)
    launch.add_argument("--timeout", type=float, default=120)
    replay = commands.add_parser("replay")
    replay.add_argument("directory", type=Path)
    arguments = parser.parse_args()
    try:
        if arguments.command == "smoke":
            smoke(arguments)
        else:
            verify_comparison(arguments.directory)
            print(json.dumps({"status": "pass", "replayed": str(arguments.directory)}))
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
        print(f"Python comparator rejected: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
