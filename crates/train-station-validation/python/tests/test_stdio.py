"""Stdio identity/replay fault controls; synthetic sidecars are not engine-run evidence."""

import json
import sys
import tempfile
import unittest
from copy import deepcopy
from io import BytesIO
from pathlib import Path

from proof_wire import encode
from protocol import parse_request
from recipes import SOURCE_FILES
from reference import ENGINE_ID, file_identity
from stdio import SCHEMA, TERMINAL, read_frame
from test_comparator import synthetic_receipt
from test_lifecycle import staged_request, synthetic_completed
from verify_stdio import verify

DIRECTORY = Path(__file__).resolve().parents[1]


def sidecar() -> dict[str, object]:
    old = synthetic_receipt()
    return {
        "schema": SCHEMA,
        "engine_id": ENGINE_ID,
        "mode": "eager",
        "timing_eligible": False,
        "terminal": TERMINAL,
        "resolved_worker_budget": 4,
        "python": old["python"],
        "adapter": old["adapter"],
        "protocol": old["protocol"],
        "recipe_sources": [file_identity(DIRECTORY / name) for name in SOURCE_FILES],
        "torch": old["torch"],
        "requests": [],
        "admissions": [],
    }


class StdioReplayTests(unittest.TestCase):
    def test_real_frame_boundaries_reject_partial_oversized_and_extended_handshakes(self) -> None:
        self.assertIsNone(read_frame(BytesIO(), 32))
        for raw in (b"\0", b"\2\0\0\0\1", b"\xff\xff\xff\xff"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    read_frame(BytesIO(raw), 32)

    def test_empty_handshake_census_requires_actual_closed_identity_record(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sidecar.json"
            record = sidecar()
            path.write_text(json.dumps(record))
            verify(path, Path(sys.executable), ())
            for key, value in (
                ("engine_id", "libtorch"),
                ("terminal", "failed"),
                ("timing_eligible", True),
                ("resolved_worker_budget", 0),
            ):
                changed = deepcopy(record)
                changed[key] = value
                path.write_text(json.dumps(changed))
                with self.subTest(key=key):
                    with self.assertRaises(ValueError):
                        verify(path, Path(sys.executable), ())

    def test_sidecar_rejects_wrong_request_outcome_counts_and_engine_substitution(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            raw = staged_request(4)
            request = parse_request(raw)
            outcome = encode(request.case_id, synthetic_completed(request))
            request_path, outcome_path = directory / "request.bin", directory / "outcome.bin"
            request_path.write_bytes(raw)
            outcome_path.write_bytes(outcome)
            from provenance import digest

            record = sidecar()
            record["requests"] = [
                {
                    "case_id": request.case_id,
                    "request_sha256": digest(raw),
                    "fixture_sha256": digest(request.fixture),
                    "outcome_sha256": digest(outcome),
                    "run_kind": 3,
                    "completed_calls": [2],
                    "effective_workers": 1,
                }
            ]
            path = directory / "sidecar.json"
            path.write_text(json.dumps(record))
            verify(path, Path(sys.executable), ((request_path, outcome_path),))
            for key, value in (
                ("request_sha256", "0" * 64),
                ("outcome_sha256", "0" * 64),
                ("completed_calls", [1]),
                ("effective_workers", 4),
            ):
                changed = deepcopy(record)
                changed["requests"][0][key] = value
                path.write_text(json.dumps(changed))
                with self.subTest(key=key):
                    with self.assertRaises(ValueError):
                        verify(path, Path(sys.executable), ((request_path, outcome_path),))


if __name__ == "__main__":
    unittest.main()
