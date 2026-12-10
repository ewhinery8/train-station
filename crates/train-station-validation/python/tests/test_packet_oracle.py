"""AdamW permits declared F32 state rounding while structure and supplied bytes stay exact."""

import math
import struct
import unittest

from compare import compare_outcomes
from packet_oracle import SHAPES, check
from protocol import parse_request
from protocol_cases import make_request, values
from wire import Operand


def fixture(variant: int) -> bytes:
    inputs = tuple(
        values("f32", SHAPES[ordinal % 3], (0,) * math.prod(SHAPES[ordinal % 3]))
        for ordinal in range(60)
    )
    return make_request(
        ("b3-w05-oracle-zero-control", "graph_probe", struct.pack("<4I", 26, 1, variant, 3)), inputs
    )


def zero_packet(variant: int = 1) -> Operand:
    packet = [1, variant, 3, 4, 12]
    for update in range(4):
        for parameter in range(12):
            present = parameter != 11
            packet.extend((update + 1 if present else 0, int(present)))
            shape = SHAPES[parameter % 3]
            count = math.prod(shape)
            for _ in range(4 if present else 3):
                packet.extend((len(shape), *shape, count))
                packet.extend((0,) * count)
    return Operand((len(packet),), struct.pack("<" + "q" * len(packet), *packet))


def changed(packet: Operand, offset: int, value: int) -> Operand:
    raw = bytearray(packet.data)
    struct.pack_into("<q", raw, offset * 8, value)
    return Operand(packet.shape, bytes(raw))


class AdamWPacketOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.request = parse_request(fixture(1))
        cls.packet = zero_packet()

    def test_adamw_preserves_existing_f32_budget_and_independent_state_check(self) -> None:
        result = check(self.request, (self.packet,) * 3)
        self.assertGreater(result["compatibility_values"], 0)
        self.assertGreater(result["independent_values"], 0)
        one_ulp = changed(self.packet, 11, 1)
        result = check(self.request, (one_ulp, self.packet, self.packet))
        self.assertEqual(result["different_state_words"], 1)

    def test_rejects_changed_lifecycle_shape_clock_presence_and_gradient(self) -> None:
        for offset, value in ((0, 2), (5, 2), (6, 0), (7, 3), (4111, 1), (11, -1)):
            with self.subTest(offset=offset):
                with self.assertRaises(ValueError):
                    check(
                        self.request,
                        (changed(self.packet, offset, value), self.packet, self.packet),
                    )

    def test_rejects_nonfinite_signed_zero_and_out_of_budget_state(self) -> None:
        large = struct.unpack("<I", struct.pack("<f", 10))[0]
        for value in (large, 0x7FC00000, 0x80000000):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    check(self.request, (changed(self.packet, 11, value), self.packet, self.packet))

    def test_independent_oracle_rejects_a_shared_wrong_answer(self) -> None:
        large = struct.unpack("<I", struct.pack("<f", 10))[0]
        wrong = changed(self.packet, 11, large)
        with self.assertRaisesRegex(ValueError, "budget"):
            check(self.request, (wrong,) * 3)
        wrong = changed(self.packet, 4111, 1)
        with self.assertRaisesRegex(ValueError, "immutable fixture"):
            check(self.request, (wrong,) * 3)

    def test_rejects_trailing_packet_words(self) -> None:
        wrong = Operand((self.packet.shape[0] + 1,), self.packet.data + bytes(8))
        with self.assertRaisesRegex(ValueError, "trailing"):
            check(self.request, (wrong, self.packet, self.packet))

    def test_w04_retains_exact_bytes_for_state(self) -> None:
        request = parse_request(fixture(0))
        packet = zero_packet(0)
        one_ulp = changed(packet, 11, 1)
        with self.assertRaisesRegex(ValueError, "differ"):
            compare_outcomes(request, [((one_ulp,), ()), ((packet,), ()), ((packet,), ())])


if __name__ == "__main__":
    unittest.main()
