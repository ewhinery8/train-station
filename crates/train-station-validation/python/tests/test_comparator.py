"""Fault injection for correctness intake; synthetic receipts are never run evidence."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from compare import invoke, run_worker, verify_comparison, verify_receipt
from protocol import (
    Operand,
    decode_output,
    encode_output,
    frame,
    parse_request,
    smoke_request,
)
from reference import ENGINE_ID, SCHEMA, TARGET_VERSION, digest, file_identity, require_version

DIRECTORY = Path(__file__).resolve().parents[1]


def synthetic_receipt() -> dict[str, object]:
    request_bytes = smoke_request()
    request = parse_request(request_bytes)
    outcome = encode_output(request.case_id, Operand((2, 3), struct.pack("<6f", 4, 5, 6, 5, 6, 7)))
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
        "completed_elements": 6,
        "completion": "synchronous-cpu-logical-byte-export",
        "synchronization_count": 0,
        "output_dtype": "f32",
        "output_device": "cpu",
        "python": {
            "executable": file_identity(Path(sys.executable)),
            "version": sys.version,
            "implementation": "CPython",
            "platform": sys.platform,
        },
        "adapter": file_identity(DIRECTORY / "reference.py"),
        "protocol": file_identity(DIRECTORY / "protocol.py"),
        "torch": {
            "version": TARGET_VERSION,
            "distribution_version": TARGET_VERSION,
            "source_revision": "a" * 40,
            "installed_record": file_identity(DIRECTORY / "reference.py"),
            "build_config": "synthetic unit fixture, not a torch execution",
            "module": file_identity(DIRECTORY / "reference.py"),
            "extension": file_identity(Path(sys.executable)),
            "loaded_libraries": [file_identity(Path(sys.executable))],
            "loaded_libraries_method": "proc-self-maps",
            "executed_device": "cpu",
            "intraop_threads": 1,
            "interop_threads": 1,
        },
    }


class ComparatorIntakeTests(unittest.TestCase):
    def test_fixed_fixture_and_output_round_trip(self) -> None:
        request = parse_request(smoke_request())
        self.assertEqual(tuple(operand.shape for operand in request.operands), ((2, 1), (1, 3)))
        self.assertEqual(request.operands[0].data, struct.pack("<2f", 1, 2))
        self.assertEqual(request.operands[1].data, struct.pack("<3f", 3, 4, 5))
        self.assertEqual(request.output_shape, (2, 3))
        receipt = synthetic_receipt()
        verify_receipt(receipt, smoke_request(), (Path(sys.executable), TARGET_VERSION))
        output = decode_output(bytes.fromhex(receipt["outcome_frame_hex"]), request.case_id)
        self.assertEqual(struct.unpack("<6f", output.data), (4, 5, 6, 5, 6, 7))

    def test_rejects_substituted_engine_and_compiled_mode(self) -> None:
        for name, value in (
            ("engine_id", "libtorch"),
            ("engine_id", "candidate"),
            ("mode", "compile"),
            ("scope", "forward_warm"),
        ):
            with self.subTest(name=name, value=value):
                receipt = synthetic_receipt()
                receipt[name] = value
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    verify_receipt(receipt, smoke_request(), (Path(sys.executable), TARGET_VERSION))

    def test_rejects_wrong_request_and_fixture_digests(self) -> None:
        for name in ("request_sha256", "fixture_sha256"):
            with self.subTest(name=name):
                receipt = synthetic_receipt()
                receipt[name] = "0" * 64
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    verify_receipt(receipt, smoke_request(), (Path(sys.executable), TARGET_VERSION))

    def test_rejects_failed_or_zero_completion(self) -> None:
        for name, value in (
            ("completed_calls", 0),
            ("completed_calls", True),
            ("completed_elements", 0),
            ("completion", "submitted"),
        ):
            with self.subTest(name=name, value=value):
                receipt = synthetic_receipt()
                receipt[name] = value
                with self.assertRaises(ValueError):
                    verify_receipt(receipt, smoke_request(), (Path(sys.executable), TARGET_VERSION))
        with self.assertRaisesRegex(ValueError, "failed completion"):
            decode_output(frame(4, b"failed"), "case")

    def test_rejects_wrong_outcome_metadata_and_digest(self) -> None:
        original = synthetic_receipt()
        for change in ("shape", "digest", "case"):
            with self.subTest(change=change):
                receipt = deepcopy(original)
                if change == "digest":
                    receipt["outcome_sha256"] = "0" * 64
                else:
                    shape = (3, 2) if change == "shape" else (2, 3)
                    case = "other-case" if change == "case" else receipt["case_id"]
                    outcome = encode_output(
                        case, Operand(shape, struct.pack("<6f", 4, 5, 6, 5, 6, 7))
                    )
                    receipt.update(outcome_frame_hex=outcome.hex(), outcome_sha256=digest(outcome))
                with self.assertRaises(ValueError):
                    verify_receipt(receipt, smoke_request(), (Path(sys.executable), TARGET_VERSION))

    def test_rejects_wrong_python_build_or_effective_threads(self) -> None:
        for name, value in (
            ("version", "2.13.0"),
            ("intraop_threads", 2),
            ("interop_threads", 0),
            ("source_revision", ""),
        ):
            with self.subTest(name=name):
                receipt = synthetic_receipt()
                receipt["torch"][name] = value
                with self.assertRaises(ValueError):
                    verify_receipt(receipt, smoke_request(), (Path(sys.executable), TARGET_VERSION))
        with self.assertRaises(ValueError):
            require_version("2.13.0", "2.13.0")

    def test_rejects_changed_executable_and_library_identities(self) -> None:
        for target in ("python", "library"):
            with self.subTest(target=target):
                receipt = synthetic_receipt()
                identity = (
                    receipt["python"]["executable"]
                    if target == "python"
                    else receipt["torch"]["loaded_libraries"][0]
                )
                identity["sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "identity changed"):
                    verify_receipt(receipt, smoke_request(), (Path(sys.executable), TARGET_VERSION))

    def test_rejects_truncated_and_extended_requests(self) -> None:
        request = smoke_request()
        for broken in (request[:-1], request + b"\0", frame(2, request[6:] + b"\1\0\0")):
            with self.subTest(length=len(broken)):
                with self.assertRaises(ValueError):
                    parse_request(broken)

    def test_rejects_missing_python_executable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileNotFoundError):
                invoke([str(Path(temporary) / "missing-python")], None, 5)

    def test_rejects_process_failure_and_timeout(self) -> None:
        with self.assertRaisesRegex(ValueError, "process failed"):
            invoke([sys.executable, "-c", "raise SystemExit(9)"], None, 5)
        with self.assertRaises(subprocess.TimeoutExpired):
            invoke([sys.executable, "-c", "import time; time.sleep(60)"], None, 0.05)

    def test_rejects_python_without_torch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            request = Path(temporary) / "request.bin"
            request.write_bytes(smoke_request())
            command = [
                sys.executable,
                "-S",
                "-E",
                "-s",
                "-B",
                str(DIRECTORY / "reference.py"),
                "--request",
                str(request),
            ]
            # -S excludes installed site packages: this must fail instead of relabeling native work.
            with self.assertRaisesRegex(ValueError, "Python comparator setup/execution failed"):
                invoke(command, None, 10)

    def test_rejects_swapped_worker_handshake(self) -> None:
        receipt = synthetic_receipt()
        reply = frame(1, b"TSWP\x01\x01" + struct.pack("<I", 16 * 1024 * 1024))
        reply += bytes.fromhex(receipt["outcome_frame_hex"])
        with patch("compare.invoke", return_value=reply):
            with self.assertRaisesRegex(ValueError, "handshake role"):
                run_worker(Path("synthetic-native"), smoke_request(), 2, 5)

    def test_replay_rejects_swapped_engine_and_incorrect_values(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            receipt = synthetic_receipt()
            outcome = bytes.fromhex(receipt["outcome_frame_hex"])
            (directory / "request.bin").write_bytes(smoke_request())
            (directory / "python.json").write_text(json.dumps(receipt))
            record = {
                "schema": "train-station-b2-comparison-v1",
                "scope": "correctness-protocol-only",
                "timing_eligible": False,
                "request_sha256": digest(smoke_request()),
                "python_executable": sys.executable,
                "expected_torch_version": TARGET_VERSION,
                "launcher": file_identity(DIRECTORY / "compare.py"),
                "wheel": None,
            }
            # File identities are synthetic fixtures, not executable or run evidence.
            for engine, script in (("candidate", "compare.py"), ("libtorch", "protocol.py")):
                record[engine] = {
                    "engine_id": engine,
                    "executable": file_identity(DIRECTORY / script),
                    "outcome_sha256": digest(outcome),
                }
                (directory / f"{engine}.bin").write_bytes(outcome)
            record_path = directory / "comparison.json"
            record_path.write_text(json.dumps(record))
            verify_comparison(directory)

            record["libtorch"]["engine_id"] = ENGINE_ID
            record_path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "substituted"):
                verify_comparison(directory)
            record["libtorch"]["engine_id"] = "libtorch"
            wrong = encode_output(
                receipt["case_id"], Operand((2, 3), struct.pack("<6f", 0, 0, 0, 0, 0, 0))
            )
            for engine in ("candidate", "libtorch"):
                (directory / f"{engine}.bin").write_bytes(wrong)
                record[engine]["outcome_sha256"] = digest(wrong)
            receipt.update(outcome_frame_hex=wrong.hex(), outcome_sha256=digest(wrong))
            (directory / "python.json").write_text(json.dumps(receipt))
            record_path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "fixed broadcast Add values"):
                verify_comparison(directory)

    def test_cuda_request_requires_explicit_fences(self) -> None:
        request_bytes = smoke_request("cuda:0")
        request = parse_request(request_bytes)
        self.assertEqual(request.device, "cuda:0")
        self.assertEqual(tuple(operand.shape for operand in request.operands), ((2, 3), (2, 3)))
        self.assertEqual(request.operands[0].data, struct.pack("<6f", 1, 1, 1, 2, 2, 2))
        self.assertEqual(request.operands[1].data, struct.pack("<6f", 3, 4, 5, 3, 4, 5))
        receipt = synthetic_receipt()
        outcome = encode_output(
            request.case_id, Operand((2, 3), struct.pack("<6f", 4, 5, 6, 5, 6, 7))
        )
        receipt.update(
            case_id=request.case_id,
            outcome_frame_hex=outcome.hex(),
            outcome_sha256=digest(outcome),
            request_sha256=digest(request_bytes),
            fixture_sha256=digest(request.fixture),
            output_device="cuda:0",
            completion="cuda-synchronize-before-and-after-operation-and-host-export",
        )
        receipt["torch"]["executed_device"] = "cuda:0"
        receipt["torch"]["cuda_available"] = True
        with self.assertRaisesRegex(ValueError, "synchronization"):
            verify_receipt(receipt, request_bytes, (Path(sys.executable), TARGET_VERSION))
        receipt["synchronization_count"] = 2
        verify_receipt(receipt, request_bytes, (Path(sys.executable), TARGET_VERSION))


if __name__ == "__main__":
    unittest.main()
