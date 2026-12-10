"""Warm class-loss execution owns its leaves and optimizer before invocation."""

import struct
import unittest
from typing import TYPE_CHECKING
from unittest.mock import patch

if TYPE_CHECKING:
    import torch

from lifecycle import Prepared
from workloads import PreparedWorkload, workload


def real(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


class PreparedWorkloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import torch

        cls.torch = torch

    def fixture(self) -> tuple[tuple[int, ...], list["torch.Tensor"]]:
        words = (19, 15, 2, 3, 0, 0, 0, 2, 3, 0xFFFFFF9C, real(0.1), real(0.01), real(0.9))
        inputs = [self.torch.tensor([[0.125, 0.25, 0.5], [-0.125, 0.375, 0.25]])]
        inputs.extend(self.torch.tensor([0, 2], dtype=self.torch.int64) for _ in range(3))
        return words, inputs

    def test_prepares_optimizer_before_warm_invocation_and_rejects_repeated_use(self) -> None:
        words, inputs = self.fixture()
        with patch.object(self.torch.optim, "SGD", wraps=self.torch.optim.SGD) as constructor:
            prepared = PreparedWorkload(words, inputs, self.torch)
            self.assertEqual(constructor.call_count, 1)
            before = prepared.publications()[0].detach().clone()
            prepared.invoke(capture=False)
            self.assertEqual(constructor.call_count, 1)
            self.assertFalse(self.torch.equal(before, prepared.publications()[0]))
        with self.assertRaisesRegex(ValueError, "captured completion"):
            prepared.observe()
        with self.assertRaisesRegex(ValueError, "reset"):
            prepared.invoke(capture=False)

    def test_reset_replays_the_complete_trajectory_without_mutating_inputs(self) -> None:
        words, inputs = self.fixture()
        originals = [value.clone() for value in inputs]
        expected = workload(words, inputs, self.torch)
        prepared = PreparedWorkload(words, inputs, self.torch)
        for _ in range(2):
            prepared.reset()
            prepared.invoke(capture=True)
            self.assertTrue(self.torch.equal(prepared.observe(), expected))
        for value, original in zip(inputs, originals, strict=True):
            self.assertTrue(self.torch.equal(value, original))

    def test_closing_stage_retires_state_without_another_optimizer_setup(self) -> None:
        words, inputs = self.fixture()
        with patch.object(self.torch.optim, "SGD", wraps=self.torch.optim.SGD) as constructor:
            owner = Prepared.__new__(Prepared)
            owner._stateful = PreparedWorkload(words, inputs, self.torch)
            owner._inputs = inputs.copy()
            owner._leaves = [None] * len(inputs)
            owner._sources = []
            owner.close()
            self.assertEqual(constructor.call_count, 1)
            self.assertIsNone(owner._stateful)

    def test_refuses_shorter_non_mlp_scope_and_wrong_optimizer(self) -> None:
        words, inputs = self.fixture()
        for offset, value in ((6, 4194304), (5, 2), (2, 1)):
            changed = list(words)
            changed[offset] = value
            with self.subTest(offset=offset):
                with self.assertRaises(ValueError):
                    PreparedWorkload(tuple(changed), inputs, self.torch)


if __name__ == "__main__":
    unittest.main()
