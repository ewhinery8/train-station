"""Typed/view/seed protocol controls; synthetic receipts do not certify execution."""

import math
import struct
import sys
import unittest
from copy import deepcopy
from pathlib import Path

from compare import verify_outcome, verify_receipt
from protocol import blob, frame, parse_request, smoke_request
from recipes import LIFECYCLE, SOURCE_FILES
from reference import TARGET_VERSION, digest, file_identity
from test_comparator import synthetic_receipt
from wire import Operand, Reader, encode_checked, take_frame, tensor_bytes

DIRECTORY = Path(__file__).resolve().parents[1]


def typed_mul_request() -> bytes:
    fixture = b"TSFX\x01\x00" + blob(b"1.0.0") + struct.pack("<I", 2)
    for name in (b"left", b"right"):
        shape = (2, 3) if name == b"left" else (3, 2)
        fixture += blob(name) + blob(b"f64") + blob(b"cpu")
        values = (1, 2, 3, 4, 5, 6) if name == b"left" else (2, 3, 4, 5, 6, 7)
        fixture += tensor_bytes(Operand(shape, struct.pack("<6d", *values)))
    fixture += struct.pack("<I", 2)
    for name in (b"left", b"right"):
        strides = (8, 24) if name == b"left" else (16, 8)
        fixture += blob(name) + struct.pack("<IQQqqQ", 2, 3, 2, *strides, 0)
        fixture += blob(name) + b"\1" + blob(name)
        fixture += blob(b"transpose:0:1" if name == b"left" else b"identity")
    fixture += struct.pack("<II", 1, 0) + b"\0"
    payload = blob(b"b3-mul-f64-transpose-seeded-v1", "H")
    payload += blob(b"mul_f64", "H") + blob(b"1.0.0", "H") + blob(b"") + blob(fixture)
    seed = Operand((3, 2), struct.pack("<6d", 1, -1, 0.5, 2, -2, 3))
    return frame(2, payload + b"\1\0\1" + tensor_bytes(seed))


def typed_receipt() -> dict[str, object]:
    encoded = typed_mul_request()
    request = parse_request(encoded)
    output = Operand((3, 2), struct.pack("<6d", 2, 12, 8, 25, 18, 42))
    gradients = (
        Operand((2, 3), struct.pack("<6d", 2, 2, -12, -3, 10, 21)),
        Operand((3, 2), struct.pack("<6d", 1, -4, 1, 10, -6, 18)),
    )
    outcome = encode_checked(request.case_id, ((output,), gradients))
    receipt = synthetic_receipt()
    receipt.update(
        case_id=request.case_id,
        request_sha256=digest(encoded),
        fixture_sha256=digest(request.fixture),
        outcome_frame_hex=outcome.hex(),
        outcome_sha256=digest(outcome),
        output_dtype="f64",
        operation=request.operation,
        semantic_version=request.semantic_version,
        run_kind=1,
        lifecycle=LIFECYCLE,
        output_metadata=[{"shape": [3, 2], "dtype": "f64"}],
        gradient_metadata=[{"shape": [2, 3], "dtype": "f64"}, {"shape": [3, 2], "dtype": "f64"}],
        recipe_sources=[file_identity(DIRECTORY / name) for name in SOURCE_FILES],
    )
    return receipt


class TypedRequestTests(unittest.TestCase):
    def test_f64_transpose_and_nonunit_seed_roundtrip(self) -> None:
        request = parse_request(typed_mul_request())
        self.assertEqual(request.operation, "mul_f64")
        self.assertEqual(request.inputs.views[0].recipe, "transpose:0:1")
        self.assertEqual(request.inputs.views[0].strides, (8, 24))
        self.assertEqual(request.inputs.bases[0].tensor.shape, (2, 3))
        self.assertEqual(struct.unpack("<6d", request.seed.data), (1, -1, 0.5, 2, -2, 3))
        receipt = typed_receipt()
        verify_receipt(receipt, typed_mul_request(), (Path(sys.executable), TARGET_VERSION))
        outputs, gradients = verify_outcome(
            bytes.fromhex(receipt["outcome_frame_hex"]), request, receipt
        )
        self.assertEqual(struct.unpack("<6d", outputs[0].data), (2, 12, 8, 25, 18, 42))
        self.assertEqual(tuple(gradient.shape for gradient in gradients), ((2, 3), (3, 2)))

    def test_rejects_lifecycle_substitution(self) -> None:
        receipt = typed_receipt()
        receipt["lifecycle"] = "outputs-retained-over-next-invocation"
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            verify_receipt(receipt, typed_mul_request(), (Path(sys.executable), TARGET_VERSION))

    def test_rejects_missing_or_mistyped_requested_gradients(self) -> None:
        request = parse_request(typed_mul_request())
        for change in ("missing", "dtype"):
            receipt = deepcopy(typed_receipt())
            if change == "dtype":
                receipt["gradient_metadata"][0]["dtype"] = "f32"
                outcome = bytes.fromhex(receipt["outcome_frame_hex"])
            else:
                output = Operand((3, 2), struct.pack("<6d", 2, 12, 8, 25, 18, 42))
                outcome = encode_checked(request.case_id, ((output,), (None, None)))
                receipt["gradient_metadata"] = [None, None]
            with self.assertRaisesRegex(ValueError, "gradient"):
                verify_outcome(outcome, request, receipt)

    def test_valid_cpu_mul_no_longer_requires_add(self) -> None:
        reader = Reader(take_frame(Reader(smoke_request()), 2))
        case_id = reader.text("H")
        reader.text("H")
        tail = reader.take(len(reader.data) - reader.offset)
        request = parse_request(frame(2, blob(case_id.encode(), "H") + blob(b"mul", "H") + tail))
        self.assertEqual(request.operation, "mul")
        self.assertEqual(request.output_shape, (2, 3))
        self.assertEqual(math.prod(request.output_shape), 6)

    def test_timed_tickets_are_never_relabelled_as_untimed_work(self) -> None:
        stream = Reader(typed_mul_request())
        payload = take_frame(stream, 2)
        with self.assertRaisesRegex(ValueError, "^missing lifecycle ticket$"):
            parse_request(frame(2, payload + b"timing-ticket"))

    def test_fixture_geometry_cannot_substitute_another_view(self) -> None:
        request = parse_request(typed_mul_request())
        fixture = request.fixture.replace(blob(b"transpose:0:1"), blob(b"reverse:0"))
        payload = blob(request.case_id.encode(), "H") + blob(b"mul_f64", "H") + blob(b"1.0.0", "H")
        payload += blob(b"") + blob(fixture) + b"\1\0\1" + tensor_bytes(request.seed)
        with self.assertRaisesRegex(ValueError, "negative-stride"):
            parse_request(frame(2, payload))


if __name__ == "__main__":
    unittest.main()
