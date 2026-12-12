"""Immutable-stage recipe builders and strict completion-publication controls."""

import math
import struct
import unittest
from dataclasses import replace

from lifecycle import admit, prepared_literal
from proof_wire import Completed, Slot, decode, encode, verify_request
from protocol import Fixture, OperationRequest, parse_request
from protocol_cases import make_request, values
from test_typed_requests import typed_mul_request
from wire import Operand, blob, frame, tensor_bytes


def fixture_bytes(fixture: Fixture) -> bytes:
    encoded = b"TSFX\1\0" + blob(b"1.0.0") + struct.pack("<I", len(fixture.bases))
    for base in fixture.bases:
        encoded += (
            blob(base.name.encode())
            + blob(base.dtype.encode())
            + blob(b"cpu")
            + tensor_bytes(base.tensor)
        )
    encoded += struct.pack("<I", len(fixture.views))
    for view in fixture.views:
        encoded += blob(view.name.encode()) + struct.pack("<I", len(view.shape))
        encoded += b"".join(struct.pack("<Q", dimension) for dimension in view.shape)
        encoded += b"".join(struct.pack("<q", stride) for stride in view.strides)
        encoded += struct.pack("<Q", view.offset) + blob(view.base_id.encode())
        encoded += b"\0" if view.leaf_id is None else b"\1" + blob(view.leaf_id.encode())
        encoded += blob(view.recipe.encode())
    encoded += struct.pack("<I", len(fixture.output_ordinals))
    encoded += b"".join(struct.pack("<I", ordinal) for ordinal in fixture.output_ordinals)
    return encoded + b"\0"


def staged_request(scope: int, alternating: bool = False, owners: int = 1) -> bytes:
    original = parse_request(typed_mul_request())
    tracked = scope in (4, 5, 6)
    first = replace(
        original.inputs,
        views=tuple(
            replace(view, leaf_id=view.leaf_id if tracked else None)
            for view in original.inputs.views
        ),
    )
    seed = (
        parse_request(
            make_request(
                ("stage-seed", "copy_f64", b""), (values("f64", (3, 2), (1, -1, 0.5, 2, -2, 3)),)
            )
        ).fixture
        if tracked
        else b""
    )
    stages = [(fixture_bytes(first), seed)]
    if alternating:
        inputs = tuple(
            (*values("f64", (2, 3), content)[:3], name if tracked else None)
            for content, name in (((1, 2, 3, 4, 5, 6), "left"), ((2, 3, 4, 5, 6, 7), "right"))
        )
        second = parse_request(make_request(("stage-second", "mul_f64", b""), inputs)).fixture
        seed = (
            parse_request(
                make_request(
                    ("stage-seed-second", "copy_f64", b""),
                    (values("f64", (2, 3), (1, -1, 0.5, 2, -2, 3)),),
                )
            ).fixture
            if tracked
            else b""
        )
        stages.append((second, seed))
    envelope = b"TSPF" + struct.pack("<III", 1, 1, len(stages))
    for ordinal, (fixture, seed) in enumerate(stages):
        envelope += struct.pack("<I", ordinal) + blob(b"") + blob(fixture) + blob(seed)
    ticket = b"TSTM" + struct.pack("<BBHII", scope, 0, 1, 2, 4) + b"\2\2"
    ticket += struct.pack("<6I", 3, 2, 1, 3, 2, 1) + struct.pack(
        "<IBB", owners, 3 if tracked else 0, 2 if alternating else 0
    )
    case_id = f"b3-stage-f64-scope{scope}-alt{int(alternating)}-owners{owners}"
    payload = blob(case_id.encode(), "H") + blob(b"mul_f64", "H") + blob(b"1.0.0", "H")
    return frame(2, payload + blob(b"") + blob(envelope) + b"\3\0\0" + ticket)


def staged_cases() -> list[tuple[str, bytes]]:
    requests = [staged_request(scope) for scope in (2, 3, 4, 5, 6)]
    requests += [staged_request(3, True), staged_request(4, owners=2)]
    return [(parse_request(request).case_id, request) for request in requests]


def synthetic_completed(request: OperationRequest) -> Completed:
    shapes = ((3, 2), (2, 3), (3, 2))
    tensors = tuple(Operand(shape, bytes(48)) for shape in shapes)
    slots = (
        Slot(0, 0, 0, 4, "cpu", shapes[0], 0),
        Slot(0, 1, 0, 4, "cpu", shapes[1], 1),
        Slot(0, 1, 1, 4, "cpu", shapes[2], 2),
    )
    return Completed(request.ticket, (2,), 144, 1, 0, 132, slots, tensors)


class LifecycleProtocolTests(unittest.TestCase):
    def test_timed_leaf_demand_follows_scope_and_accepts_vjp_requests(self) -> None:
        for scope in (2, 3, 4, 5, 6):
            backward = scope in (4, 5, 6)
            original = parse_request(staged_request(scope))
            request = replace(
                original,
                run_kind=1 if backward else 0,
                ticket=replace(original.ticket, tracking=3),
            )
            with self.subTest(scope=scope):
                self.assertEqual(admit(request, 1), 1)
                stage = request.stages[0]
                views = stage.inputs.views
                invalid = replace(views[0], leaf_id=None if backward else "unexpected")
                inputs = replace(stage.inputs, views=(invalid, *views[1:]))
                changed = replace(request, stages=(replace(stage, inputs=inputs),))
                with self.assertRaisesRegex(ValueError, "leaf identity"):
                    admit(changed, 1)

    def test_raw_warm_workload_normalizes_only_the_literal_workload_controls(self) -> None:
        original = parse_request(staged_request(3))
        words = (19, 15, 1, 4, 0, 2, 0, 2, 3, 1, 0, 2, 0)
        words += struct.unpack("<5I", struct.pack("<5f", 0.01, 0.9, 0.99, 1e-5, 0.0))
        attributes = struct.pack("<18I", *words)
        shapes = ((3, 2), (3,), (1, 3), (1,)) + ((2, 2), (2, 1)) * 4
        operands = tuple(values("f32", shape, (0.25,) * math.prod(shape)) for shape in shapes)
        raw = parse_request(
            make_request(("raw-literal-workload", "graph_probe", attributes), operands)
        )
        request = replace(raw, ticket=replace(original.ticket, tracking=0, owners=1), run_kind=3)
        prepared = prepared_literal(request)
        self.assertEqual(prepared.helper_permission, 2)
        self.assertEqual(len(prepared.stages), 1)
        self.assertEqual(prepared.stages[0].attributes, attributes)
        self.assertEqual(prepared.stages[0].inputs, raw.inputs)
        self.assertEqual(admit(prepared, 1), 1)
        for changed in (
            replace(request, ticket=replace(request.ticket, scope=2)),
            replace(request, ticket=replace(request.ticket, pattern=2)),
            replace(request, ticket=replace(request.ticket, tracking=1)),
            replace(request, ticket=replace(request.ticket, owners=2)),
            replace(request, run_kind=1),
            replace(request, forced_path=True),
            replace(request, seed=Operand((1,), struct.pack("<f", 1.0))),
        ):
            with self.assertRaisesRegex(ValueError, "four F32"):
                prepared_literal(changed)
        for position, value in ((2, 2), (3, 3), (4, 1)):
            changed = list(words)
            changed[position] = value
            with self.assertRaisesRegex(ValueError, "four F32"):
                prepared_literal(replace(request, attributes=struct.pack("<18I", *changed)))
        for scope in (4194304, 8388608):
            changed = list(words)
            changed[6] = scope
            self.assertEqual(
                len(
                    prepared_literal(
                        replace(request, attributes=struct.pack("<18I", *changed))
                    ).stages
                ),
                1,
            )
            changed[2] = 3
            with self.assertRaisesRegex(ValueError, "four F32"):
                prepared_literal(replace(request, attributes=struct.pack("<18I", *changed)))
        mutant = replace(request, ticket=replace(request.ticket, mutant=1))
        self.assertIs(prepared_literal(mutant), mutant)

    def test_prepared_workload_and_optimizer_refuse_alternating_lifecycles(self) -> None:
        original = parse_request(staged_request(3))
        for opcode in (19, 26, 27, 31, 32, 33, 34):
            attributes = struct.pack("<3I", opcode, 15 if opcode == 19 else 1, 1)
            stage = replace(original.stages[0], attributes=attributes)
            request = replace(
                original,
                operation="graph_probe",
                attributes=attributes,
                stages=(stage,),
            )
            for ticket in (
                replace(original.ticket, pattern=2),
                replace(original.ticket, owners=2),
                replace(original.ticket, mutant=1),
            ):
                with self.assertRaisesRegex(ValueError, "prepared recipe"):
                    admit(replace(request, ticket=ticket), 1)
            backward = replace(
                request,
                ticket=replace(original.ticket, scope=5),
                stages=(replace(stage, seed=stage.inputs),),
            )
            with self.assertRaisesRegex(ValueError, "prepared recipe"):
                admit(backward, 1)

    def test_memory_and_handoff_refuse_changed_scope_count_or_worker_binding(self) -> None:
        original = parse_request(staged_request(2))
        ticket = replace(
            original.ticket,
            scope=2,
            warmup=0,
            iterations=1,
            workers=1,
            owners=0,
            tracking=0,
            pattern=0,
        )
        for words in ((29, 1, 0, 3, 1, 1, 1), (30, 1, 17, 2, 1)):
            attributes = struct.pack("<" + "I" * len(words), *words)
            inputs = Fixture((), (), (0,))
            if words[0] == 30:
                inputs = parse_request(
                    make_request(
                        ("source", "copy", b""),
                        (values("f32", (17,), tuple(1.0 for _ in range(17))),),
                    )
                ).inputs
            stage = replace(original.stages[0], attributes=attributes, inputs=inputs)
            request = replace(
                original,
                operation="graph_probe",
                attributes=attributes,
                inputs=inputs,
                stages=(stage,),
                ticket=ticket,
                helper_permission=2,
            )
            self.assertEqual(admit(request, 1), 1)
            for changed in (
                replace(ticket, scope=3),
                replace(ticket, iterations=2),
                replace(ticket, workers=4),
                replace(ticket, warmup=1),
            ):
                with self.assertRaisesRegex(ValueError, "cold, untimed lifecycle"):
                    admit(replace(request, ticket=changed), 1)

    def test_typed_stage_order_permission_seed_and_ticket_roundtrip(self) -> None:
        request = parse_request(staged_request(3, True))
        self.assertEqual(request.ticket.raw[:4], b"TSTM")
        self.assertEqual(
            (request.ticket.warmup, request.ticket.iterations, request.ticket.workers), (1, 2, 4)
        )
        self.assertEqual(request.helper_permission, 1)
        self.assertEqual(len(request.stages), 2)
        self.assertIsNone(request.stages[0].seed)
        backward = parse_request(staged_request(4))
        self.assertEqual(backward.stages[0].seed.bases[0].dtype, "f64")
        self.assertEqual(request.stages[1].inputs.views[0].shape, (2, 3))

    def test_a_staged_vjp_takes_stage_cotangents_without_an_outer_seed(self) -> None:
        encoded = staged_request(4)
        tail = encoded.rindex(b"\3\0\0TSTM")
        vjp = parse_request(encoded[:tail] + b"\1" + encoded[tail + 1 :])
        self.assertEqual(vjp.run_kind, 1)
        self.assertIsNone(vjp.seed)
        self.assertEqual(vjp.stages[0].seed.bases[0].dtype, "f64")
        seeded = parse_request(typed_mul_request())
        payload = typed_mul_request()[6:]
        unseeded = payload[: -len(tensor_bytes(seeded.seed)) - 3] + b"\1\0\0"
        with self.assertRaisesRegex(ValueError, "explicit seed"):
            parse_request(frame(2, unseeded))

    def test_completion_slots_are_complete_typed_and_bijective(self) -> None:
        request = parse_request(staged_request(4))
        completed = synthetic_completed(request)
        actual = decode(encode(request.case_id, completed), request.case_id)
        self.assertEqual(actual, completed)
        verify_request(request, actual, 4)

    def test_rejects_changed_stage_permission_order_and_cotangent(self) -> None:
        encoded = staged_request(3, True)
        magic = encoded.index(b"TSPF")
        for relative, value in ((4, 2), (8, 0), (12, 1), (16, 1)):
            broken = bytearray(encoded)
            struct.pack_into("<I", broken, magic + relative, value)
            with self.subTest(relative=relative):
                with self.assertRaises(ValueError):
                    parse_request(bytes(broken))
        with self.assertRaises(ValueError):
            parse_request(encoded + b"\0")

    def test_rejects_a_tracked_seed_fixture(self) -> None:
        request = parse_request(staged_request(4))
        stage = request.stages[0]
        seed = replace(stage.seed, views=(replace(stage.seed.views[0], leaf_id="seed"),))
        envelope = b"TSPF" + struct.pack("<III", 1, 1, 1)
        envelope += (
            struct.pack("<I", 0)
            + blob(stage.attributes)
            + blob(stage.fixture)
            + blob(fixture_bytes(seed))
        )
        payload = (
            blob(request.case_id.encode(), "H")
            + blob(request.operation.encode(), "H")
            + blob(b"1.0.0", "H")
        )
        encoded = frame(
            2, payload + blob(request.attributes) + blob(envelope) + b"\3\0\0" + request.ticket.raw
        )
        with self.assertRaisesRegex(ValueError, "untracked"):
            parse_request(encoded)

    def test_rejects_changed_scope_fences_counts_slots_payload_and_budget(self) -> None:
        request = parse_request(staged_request(4))
        completed = synthetic_completed(request)
        for changed in (
            replace(completed, flags=4),
            replace(completed, calls=(1,)),
            replace(completed, workers=4),
            replace(completed, output_bytes=48),
            replace(completed, slots=()),
            replace(completed, values=completed.values + (completed.values[0],)),
            replace(completed, ticket=replace(completed.ticket, raw=b"changed")),
        ):
            with self.subTest(changed=changed.flags):
                with self.assertRaises(ValueError):
                    verify_request(request, changed, 4)


if __name__ == "__main__":
    unittest.main()
