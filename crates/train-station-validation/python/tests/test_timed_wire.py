"""Staged timing intake controls; synthetic elapsed words are not measured evidence."""

import struct
import unittest
from dataclasses import replace

from proof_wire import decode as decode_completed
from protocol import parse_request
from test_lifecycle import staged_request
from timed_wire import Timed, decode, encode, verify


class TimedWireTests(unittest.TestCase):
    def test_forward_ticket_stays_timed_and_dispatch_proof_stays_completed(self) -> None:
        proof = staged_request(3)
        timed = proof.replace(b"\3\0\0TSTM", b"\0\0\0TSTM")
        self.assertNotEqual(proof, timed)
        request = parse_request(timed)
        self.assertEqual(request.run_kind, 0)
        self.assertEqual(len(request.stages), 1)
        value = Timed(100, 48, 2, 1, (100,))
        encoded = encode(request.case_id, value)
        self.assertEqual(decode(encoded, request.case_id), value)
        verify(request, value, 4)
        with self.assertRaises(ValueError):
            decode_completed(encoded, request.case_id)
        with self.assertRaises(ValueError):
            verify(parse_request(proof), value, 4)

    def test_rejects_wrong_count_budget_zero_duration_and_forged_native_facts(self) -> None:
        request = parse_request(staged_request(3).replace(b"\3\0\0TSTM", b"\0\0\0TSTM"))
        value = Timed(100, 48, 2, 1, (100,))
        for invalid in (
            replace(value, kernel_ns=0),
            replace(value, iterations=3),
            replace(value, workers=4),
            replace(value, owner_walls=(101,)),
            replace(value, owner_walls=(100, 100)),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                verify(request, invalid, 4)
        encoded = encode(request.case_id, value)
        first_fact = 6 + 2 + len(request.case_id) + 1
        corrupted = bytearray(encoded)
        struct.pack_into("<Q", corrupted, first_fact + 8, 1)
        with self.assertRaises(ValueError):
            decode(bytes(corrupted), request.case_id)

    def test_diagnostic_run_kind_two_keeps_its_existing_meaning(self) -> None:
        encoded = staged_request(3).replace(b"\3\0\0TSTM", b"\2\0\0TSTM")
        with self.assertRaisesRegex(ValueError, "run kind"):
            parse_request(encoded)
