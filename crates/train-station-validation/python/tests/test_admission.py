"""Admission resolves real recipes without constructing inputs, executing work or reading clocks."""

import hashlib
import struct
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from admission import (
    Admission,
    FixtureMetadata,
    Header,
    StageMetadata,
    TensorMetadata,
    parse,
    receipt,
    validate,
)
from wire import Reader, Ticket, blob, frame, take_frame


def ticket(scope: int = 3, tracking: int = 0) -> Ticket:
    return Ticket(b"", scope, 0, 0, 1, 1, 0, tracking, 0, ((512, 512), ()))


def parent() -> TensorMetadata:
    return TensorMetadata(
        "f32",
        "cpu",
        "parent",
        (512, 512),
        1048576,
        hashlib.sha256(bytes(1048576)).digest(),
        (512, 512),
        (2048, 4),
        0,
        "",
        "identity",
    )


def functional(kind: int, count: int) -> Admission:
    attributes = struct.pack("<4I", 36, 1, kind, count)
    header = Header(
        f"functional-{kind}-{count}", "graph_probe", "1.0.0", attributes, 3, None, ticket()
    )
    return Admission(
        header,
        bytes.fromhex("11" * 32),
        bytes.fromhex("22" * 32),
        None,
        1,
        (StageMetadata(attributes, FixtureMetadata((parent(),), (0,)), None),),
    )


class AdmissionRecipes(unittest.TestCase):
    def test_missing_or_noncallable_graph_and_reduction_owners_are_rejected(self) -> None:
        original = functional(0, 1)
        stage = original.stages[0]
        physical = struct.pack("<3I", 8, 1, 1)
        cases = (
            (original, torch.autograd, "grad"),
            (
                replace(
                    original,
                    header=replace(original.header, attributes=physical),
                    stages=(
                        replace(
                            stage,
                            attributes=physical,
                            inputs=FixtureMetadata((parent(), parent()), (0,)),
                        ),
                    ),
                ),
                torch,
                "matmul",
            ),
            (
                replace(
                    original,
                    header=replace(original.header, operation="sum", attributes=b""),
                    stages=(replace(stage, attributes=b""),),
                ),
                torch,
                "sum",
            ),
        )
        for admission, owner, name in cases:
            with self.subTest(name=name):
                self.assertEqual(validate(admission, torch, 1), (1, "cpu"))
                with patch.object(owner, name, None):
                    with self.assertRaisesRegex(ValueError, "public Python recipe unavailable"):
                        validate(admission, torch, 1)
                with patch.object(owner, name):
                    delattr(owner, name)
                    with self.assertRaisesRegex(ValueError, "public Python recipe unavailable"):
                        validate(admission, torch, 1)

    def test_noncallable_unary_and_binary_owners_are_rejected_without_execution(self) -> None:
        original = functional(0, 1)
        for operation, tensors in (("square", (parent(),)), ("add", (parent(), parent()))):
            admission = replace(
                original,
                header=replace(original.header, operation=operation, attributes=b""),
                stages=(StageMetadata(b"", FixtureMetadata(tensors, (0,)), None),),
            )
            with self.subTest(operation=operation):
                with patch.object(torch, operation, side_effect=AssertionError("execution")):
                    self.assertEqual(validate(admission, torch, 1), (1, "cpu"))
                with patch.object(torch, operation, None):
                    with self.assertRaisesRegex(ValueError, "public Python recipe unavailable"):
                        validate(admission, torch, 1)

    def test_six_functional_recipes_admit_without_tensors_autograd_or_clocks(self) -> None:
        with (
            patch.object(torch, "zeros", side_effect=AssertionError("Tensor allocation")),
            patch.object(torch.autograd, "grad", side_effect=AssertionError("VJP execution")),
            patch("time.perf_counter_ns", side_effect=AssertionError("clock access")),
        ):
            for kind in (0, 1):
                for count in (1, 8, 64):
                    self.assertEqual(validate(functional(kind, count), torch, 1), (1, "cpu"))

    def test_functional_metadata_rejects_changed_content_geometry_and_lifecycle(self) -> None:
        original = functional(0, 1)
        stage = original.stages[0]
        changes = [
            replace(original, header=replace(original.header, ticket=ticket(2))),
            replace(original, permission=2),
            replace(original, header=replace(original.header, force=("changed", "1", "", 0))),
        ]
        for tensor in (
            replace(parent(), content_sha256=bytes(32)),
            replace(parent(), shape=(512, 511)),
            replace(parent(), strides=(4, 2048)),
            replace(parent(), leaf_id="tracked"),
        ):
            changes.append(
                replace(original, stages=(replace(stage, inputs=FixtureMetadata((tensor,), (0,))),))
            )
        for changed in changes:
            with self.assertRaises(ValueError):
                validate(changed, torch, 1)

    def test_unknown_graph_recipe_and_unimplemented_public_recipe_are_rejected(self) -> None:
        original = functional(0, 1)
        for operation, attributes in (("graph_probe", struct.pack("<2I", 11, 0)), ("zeros", b"")):
            changed = replace(
                original,
                header=replace(original.header, operation=operation, attributes=attributes),
                stages=(replace(original.stages[0], attributes=attributes),),
            )
            with self.assertRaises(ValueError):
                validate(changed, torch, 1)

    def test_seeded_add_rejects_incompatible_cotangent_without_calling_add(self) -> None:
        input = replace(
            parent(),
            base_shape=(16,),
            shape=(16,),
            strides=(4,),
            byte_count=64,
            content_sha256=bytes(32),
            leaf_id="input0",
        )
        other = replace(input, base_id="other", leaf_id="")
        seed = replace(input, base_id="seed", leaf_id="")
        header = Header("add-seeded", "add", "1.0.0", b"", 3, None, ticket(4, 1))
        stage = StageMetadata(
            b"", FixtureMetadata((input, other), (0,)), FixtureMetadata((seed,), (0,))
        )
        admission = Admission(header, bytes(32), bytes(32), None, 1, (stage,))
        with patch.object(torch, "add", side_effect=AssertionError("numerical execution")):
            self.assertEqual(validate(admission, torch, 1), (1, "cpu"))
            changed_seed = replace(seed, base_shape=(15,), shape=(15,), byte_count=60)
            changed = replace(
                admission, stages=(replace(stage, seed=FixtureMetadata((changed_seed,), (0,))),)
            )
            with self.assertRaisesRegex(ValueError, "cotangent"):
                validate(changed, torch, 1)

    def test_receipt_is_separate_and_binds_engine_request_fixture_capsule_and_budget(self) -> None:
        original = functional(0, 1)
        encoded = frame(5, b"source-capsule")
        output = receipt(original, encoded, 1)
        reader = Reader(output)
        payload = Reader(take_frame(reader, 5))
        reader.finish()
        self.assertEqual(payload.take(8), b"TSAR0001")
        self.assertEqual(payload.text(), "pytorch-python-eager")
        self.assertEqual(payload.take(32), original.request_sha256)
        self.assertEqual(payload.take(32), original.fixture_sha256)
        self.assertEqual(payload.take(32), hashlib.sha256(encoded).digest())
        self.assertEqual(payload.integer("I"), 1)
        payload.finish()
        self.assertNotEqual(
            output, receipt(replace(original, request_sha256=bytes(32)), encoded, 1)
        )
        self.assertNotEqual(output, receipt(original, encoded, 2))

    def test_capsule_parser_rejects_wrong_schema_trailing_or_truncated_data(self) -> None:
        for encoded in (frame(5, b"TSAD0002"), frame(5, b"TSAD0001"), frame(2, b"TSAD0001")):
            with self.assertRaises(ValueError):
                parse(encoded)
        self.assertNotEqual(blob(b"admission"), frame(5, b"admission"))


if __name__ == "__main__":
    unittest.main()
