"""Typed fixture, output-demand and lifecycle admission controls for promotion cases."""

import struct
import unittest
from dataclasses import replace
from types import SimpleNamespace

from operations import apply_operation, training_primitive
from protocol import parse_request, smoke_request
from timed_lifecycle import admit
from wire import (
    Operand,
    Reader,
    Ticket,
    blob,
    decode_checked,
    encode_checked,
    frame,
    take_frame,
    tensor_bytes,
)


def request_bytes(
    operation: str,
    inputs: tuple[tuple[str, tuple[int, ...], bytes, str | None], ...],
    options: tuple[bytes, tuple[int, ...], Operand | None] = (b"", (0,), None),
) -> bytes:
    attributes, ordinals, seed = options
    fixture = b"TSFX\1\0" + blob(b"1.0.0") + struct.pack("<I", len(inputs))
    widths = {"i8": 1, "i32": 4, "i64": 8, "f64": 8, "c64": 8}
    for index, (dtype, shape, data, _) in enumerate(inputs):
        fixture += blob(str(index).encode()) + blob(dtype.encode()) + blob(b"cpu")
        fixture += tensor_bytes(Operand(shape, data))
    fixture += struct.pack("<I", len(inputs))
    for index, (dtype, shape, _, leaf) in enumerate(inputs):
        width, strides = widths[dtype], []
        for extent in reversed(shape):
            strides.append(width)
            width *= extent
        name = str(index).encode()
        fixture += blob(name) + struct.pack("<I", len(shape))
        fixture += b"".join(struct.pack("<Q", extent) for extent in shape)
        fixture += b"".join(struct.pack("<q", stride) for stride in reversed(strides))
        fixture += struct.pack("<Q", 0) + blob(name)
        fixture += b"\0" if leaf is None else b"\1" + blob(leaf.encode())
        fixture += blob(b"identity")
    fixture += struct.pack("<I", len(ordinals))
    fixture += b"".join(struct.pack("<I", ordinal) for ordinal in ordinals) + b"\0"
    payload = blob(b"promotion-case", "H") + blob(operation.encode(), "H") + blob(b"1.0.0", "H")
    payload += blob(attributes) + blob(fixture)
    if seed is not None:
        payload += b"\1\0\1" + tensor_bytes(seed)
    return frame(2, payload)


class PromotionRecipeTests(unittest.TestCase):
    def test_integer_and_complex_bytes_keep_their_declared_dtype(self) -> None:
        for dtype, raw in (
            ("i32", struct.pack("<2i", -(2**31), 2**31 - 1)),
            ("c64", struct.pack("<4f", 1, -2, 3, 4)),
        ):
            with self.subTest(dtype=dtype):
                request = parse_request(
                    request_bytes(
                        "abs_int" if dtype == "i32" else "matmul", ((dtype, (2,), raw, None),)
                    )
                )
                self.assertEqual(request.inputs.bases[0].dtype, dtype)
                self.assertEqual(request.inputs.bases[0].tensor.data, raw)
                self.assertFalse(request.legacy)

    def test_seed_and_requested_pair_outputs_survive_wire_roundtrip(self) -> None:
        seed = Operand((2,), struct.pack("<2d", 0.25, -0.5))
        request = parse_request(
            request_bytes(
                "layer_norm_f64",
                (("f64", (2,), struct.pack("<2d", -1, 1), "input-leaf"),),
                (struct.pack("<QQd", 1, 0, 1e-5), (0,), seed),
            )
        )
        self.assertEqual(request.seed, seed)
        self.assertEqual(request.inputs.views[0].leaf_id, "input-leaf")
        pair = parse_request(
            request_bytes(
                "min_dim",
                (("i32", (2,), struct.pack("<2i", 2, 1), None),),
                (struct.pack("<BIq", 0, 1, 0), (0, 1), None),
            )
        )
        self.assertEqual(pair.inputs.output_ordinals, (0, 1))
        outputs = (Operand((), struct.pack("<i", 1)), Operand((), struct.pack("<q", 1)))
        encoded = encode_checked(pair.case_id, (outputs, ()))
        self.assertEqual(decode_checked(encoded, pair.case_id), (outputs, (), ()))

    def test_malformed_dtype_bytes_and_duplicate_output_ordinals_are_rejected(self) -> None:
        malformed = request_bytes("abs_int", (("i32", (2,), b"\0" * 7, None),))
        with self.assertRaisesRegex(ValueError, "dtype/byte"):
            parse_request(malformed)
        duplicated = request_bytes(
            "min_dim", (("i32", (2,), b"\0" * 8, None),), (b"", (0, 0), None)
        )
        with self.assertRaisesRegex(ValueError, "duplicate output"):
            parse_request(duplicated)

    def test_timed_vjp_requires_matching_tracking_and_seed(self) -> None:
        seed = Operand((2,), struct.pack("<2d", 0.25, -0.5))
        request = parse_request(
            request_bytes(
                "layer_norm_f64",
                (("f64", (2,), struct.pack("<2d", -1, 1), "x"),),
                (struct.pack("<QQd", 1, 0, 1e-5), (0,), seed),
            )
        )
        ticket = Ticket(b"", 4, 0, 0, 1, 1, 0, 1, 0, ((2,),))
        self.assertEqual(admit(replace(request, ticket=ticket), 1), 1)
        for broken in (
            replace(request, seed=None),
            replace(request, run_kind=0),
            replace(request, ticket=replace(ticket, tracking=0)),
        ):
            with (
                self.subTest(request=broken),
                self.assertRaisesRegex(ValueError, "VJP/seed|tracking"),
            ):
                admit(replace(broken, ticket=broken.ticket or ticket), 1)

    def test_unknown_lifecycle_cannot_run_as_an_ordinary_warm_call(self) -> None:
        request = parse_request(smoke_request())
        ticket = Ticket(b"", 3, 0, 0, 1, 1, 0, 0, 0, ((2, 1), (1, 3)))
        self.assertEqual(admit(replace(request, ticket=ticket), 1), 1)
        for broken in (
            replace(ticket, scope=1),
            replace(ticket, pattern=1),
            replace(ticket, owners=2),
            replace(ticket, mutant=1),
            replace(ticket, input_shapes=((3, 2), (3, 2))),
        ):
            with self.subTest(ticket=broken), self.assertRaises(ValueError):
                admit(replace(request, ticket=broken), 1)

    def test_paired_min_uses_index_returning_overload_and_rejects_extra_axes(self) -> None:
        calls = []
        tensor = object()
        torch = SimpleNamespace(
            min=lambda value, **options: calls.append((value, options)) or ("value", "index")
        )
        result = apply_operation(("min_dim", struct.pack("<BIq", 1, 1, -1)), [tensor], torch)
        self.assertEqual(result, ("value", "index"))
        self.assertEqual(calls, [(tensor, {"dim": -1, "keepdim": True})])
        with self.assertRaisesRegex(ValueError, "one axis"):
            apply_operation(("min_dim", struct.pack("<BIqq", 0, 2, 0, 1)), [tensor], torch)

    def test_loss_options_keep_exact_target_weight_smoothing_and_reduction(self) -> None:
        calls = []
        inputs = [object(), object(), object()]
        torch = SimpleNamespace(
            nn=SimpleNamespace(
                functional=SimpleNamespace(
                    cross_entropy=lambda *args, **options: calls.append((args, options)) or "loss"
                )
            )
        )
        attributes = struct.pack("<Qqd", 2, -7, 0.125)
        self.assertEqual(training_primitive(("cross_entropy", attributes), inputs, torch), "loss")
        self.assertEqual(
            calls,
            [
                (
                    (inputs[0], inputs[1]),
                    {
                        "weight": inputs[2],
                        "reduction": "sum",
                        "ignore_index": -7,
                        "label_smoothing": 0.125,
                    },
                )
            ],
        )

    def test_timing_extension_is_explicit_and_never_trailing_untyped_data(self) -> None:
        reader = Reader(take_frame(Reader(smoke_request()), 2))
        payload = reader.take(len(reader.data)) + b"\0\0\0"
        ticket = b"TSTM" + struct.pack("<BBHII2B6IIBB", 3, 0, 0, 1, 1, 0, 0, *([1] * 6), 0, 0, 0)
        request = parse_request(frame(2, payload + ticket))
        self.assertEqual(request.ticket.scope, 3)
        with self.assertRaises(ValueError):
            parse_request(frame(2, payload + b"not-a-ticket"))


if __name__ == "__main__":
    unittest.main()
