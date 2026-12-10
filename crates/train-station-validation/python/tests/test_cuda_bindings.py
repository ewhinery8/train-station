"""Device selectors remain explicit and keep upload/download source lifecycles distinct."""

import struct
import unittest
from dataclasses import replace

from graph_probe import graph_operation
from lifecycle import admit
from protocol import OperationRequest, parse_request
from protocol_cases import make_request, values
from test_lifecycle import staged_request
from wire import Reader, blob, frame, take_frame


def forced_request(operation: str, attributes: bytes, identity: str) -> bytes:
    source = values("f32", (17,), tuple((index - 3) / 8 for index in range(17)))
    inputs = (
        (source,)
        if attributes[:4] in (struct.pack("<I", 30), struct.pack("<I", 35))
        else (source, source)
    )
    encoded = make_request(("device-selector", operation, attributes), inputs)
    reader = Reader(encoded)
    payload = take_frame(reader, 2)
    reader.finish()
    return frame(2, payload + b"\0\1" + blob(identity.encode(), "H") + blob(b"1.0.0", "H") + b"\0")


class CudaBindings(unittest.TestCase):
    def test_transfer_selector_requires_its_actual_opcode_and_both_directions_stay_distinct(
        self,
    ) -> None:
        for direction in (0, 1):
            request = parse_request(
                forced_request(
                    "graph_probe", struct.pack("<III", 35, 1, direction), "cuda-transfer"
                )
            )
            self.assertEqual(request.device, "cuda:0")
            self.assertEqual(struct.unpack("<III", request.attributes), (35, 1, direction))
            self.assertFalse(request.reference_control)
        with self.assertRaises(ValueError):
            parse_request(forced_request("graph_probe", struct.pack("<III", 35, 1, 0), "other"))
        with self.assertRaises(ValueError):
            parse_request(forced_request("add", b"", "cuda-transfer"))
        with self.assertRaises(ValueError):
            parse_request(
                forced_request("graph_probe", struct.pack("<III", 35, 1, 2), "cuda-transfer")
            )

    def test_cuda_chain_cannot_substitute_cpu_inputs(self) -> None:
        class Tensor:
            device = "cpu"

        with self.assertRaisesRegex(ValueError, "wrong device"):
            graph_operation(struct.pack("<III", 9, 3, 7), [Tensor()] * 3, None)

    def test_candidate_only_control_whitelist_does_not_admit_arbitrary_kernel_names(self) -> None:
        for name in (
            "arm-shell-on",
            "arm-shell-off",
            "arm-memo-on",
            "arm-memo-off",
            "arm-spin-0",
            "arm-spin-64",
            "arm-spin-256",
            "arm-spin-1024",
            "arm-native-pack",
            "arm-native-pack-control",
            "arm-destination-reuse",
            "arm-destination-control",
            "arm-epilogue-fused",
            "arm-epilogue-control",
            "arm-step-stages",
            "arm-step-control",
        ):
            request = parse_request(forced_request("add", b"", name))
            self.assertTrue(request.reference_control)
            self.assertEqual(request.device, "cpu")
        request = parse_request(forced_request("add", b"", "arm-spin-1"))
        self.assertFalse(request.reference_control)

    def test_only_exact_cache_controls_admit_the_handoff_force_boundary(self) -> None:
        template = parse_request(staged_request(2))

        def staged(encoded: bytes) -> OperationRequest:
            raw = parse_request(encoded)
            stage = replace(
                template.stages[0],
                attributes=raw.attributes,
                fixture=raw.fixture,
                inputs=raw.inputs,
                seed=None,
            )
            return replace(
                raw,
                run_kind=3,
                ticket=replace(template.ticket, warmup=0, iterations=1, workers=1, tracking=0),
                helper_permission=2,
                stages=(stage,),
            )

        attributes = struct.pack("<5I", 30, 1, 17, 2, 1)
        for name in ("arm-cache-64", "arm-cache-256", "arm-cache-512", "arm-cache-control"):
            request = staged(forced_request("graph_probe", attributes, name))
            self.assertTrue(request.reference_cache_control)
            self.assertEqual(admit(request, 1), 1)
            memory = struct.pack("<7I", 29, 1, 0, 0, 1, 1, 1)
            changed = replace(
                request, attributes=memory, stages=(replace(request.stages[0], attributes=memory),)
            )
            with self.assertRaisesRegex(ValueError, "memory and handoff"):
                admit(changed, 1)
        for name in ("arm-shell-off", "arm-cache-65"):
            request = staged(forced_request("graph_probe", attributes, name))
            self.assertFalse(request.reference_cache_control)
            with self.assertRaises(ValueError):
                admit(request, 1)
        with self.assertRaises(ValueError):
            admit(staged(forced_request("graph_probe", attributes, "cuda-validation")), 1)
        encoded = forced_request("graph_probe", attributes, "arm-cache-256")
        before, after = encoded.rsplit(b"1.0.0", 1)
        with self.assertRaisesRegex(ValueError, "forced kernel version"):
            staged(before + b"1.0.1" + after)
