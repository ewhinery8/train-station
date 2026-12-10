"""B3f actual public recipes and lifecycle reset/retirement controls."""

import unittest

import torch
from practical import PreparedPractical, practical


class PracticalRecipes(unittest.TestCase):
    def test_linear_bias_relu_is_one_layer_with_matching_constants(self) -> None:
        input = torch.arange(64, dtype=torch.float32).reshape(1, 64) - 32
        inputs = [input, torch.eye(64), torch.full((64,), 0.25)]
        output = practical((31, 1), inputs, torch)
        self.assertTrue(torch.equal(output, torch.relu(input + 0.25)))
        self.assertFalse(output.requires_grad)
        with self.assertRaises(ValueError):
            practical((31, 2), inputs, torch)

    def test_three_slots_wrap_twice_and_complete_each_consumer(self) -> None:
        inputs = [torch.arange(16, dtype=torch.float32) / 8 + index for index in range(6)]
        for operation in (0, 1):
            for consumer in (0, 1):
                owner = PreparedPractical(
                    (32, 1, operation, consumer, 16, 6, 1 << 30), inputs, torch
                )
                expected = [
                    inputs[2 * slot] + inputs[2 * slot + 1] if operation == 0 else inputs[2 * slot]
                    for slot in range(3)
                ]
                if consumer:
                    expected = [value.sum().reshape(1) for value in expected]
                for _ in range(2):
                    owner.reset()
                    owner.invoke()
                    self.assertTrue(torch.equal(owner.observe(), torch.cat(expected)))
                    self.assertEqual(owner._slots, [])
                owner.reset()
                owner.invoke(capture=False)
                with self.assertRaises(ValueError):
                    owner.observe()
        with self.assertRaises(ValueError):
            PreparedPractical((32, 1, 0, 0, 16, 5, 1 << 30), inputs, torch)

    def test_destination_preserves_snapshot_saved_gradient_and_offset_base(self) -> None:
        source = torch.arange(16, dtype=torch.float32) / 8 - 1
        inputs = [source, torch.full((16,), 0.25)]
        seed = torch.tensor([(index % 7 - 3) / 8 for index in range(16)])
        for mode in range(4):
            owner = PreparedPractical((33, 1, mode, 16), inputs, torch)
            expected = [source + 0.25]
            if mode in (1, 2):
                expected.append(source)
            if mode == 2:
                expected.append(2 * source * seed)
            if mode == 3:
                expected.append(torch.cat((torch.zeros(1), source, torch.zeros(1))))
            for _ in range(2):
                owner.reset()
                owner.invoke()
                self.assertTrue(torch.equal(owner.observe(), torch.cat(expected)))
                self.assertTrue(torch.equal(inputs[0], source))
                self.assertEqual(owner._slots, [])
                self.assertIsNone(owner._saved)

    def test_inline_attributes_use_real_axis_scalar_mask_and_affine_operands(self) -> None:
        input = torch.arange(28, dtype=torch.float32).reshape(4, 7) / 8 - 1
        softmax = practical((34, 1, 0), [input], torch)
        torch.testing.assert_close(softmax.sum(1), torch.ones(4))
        normalized = practical((34, 1, 1), [input, torch.ones(7), torch.full((7,), 0.25)], torch)
        torch.testing.assert_close(normalized.mean(1), torch.full((4,), 0.25))
        input = torch.arange(16, dtype=torch.float32)
        scalar = practical((34, 1, 2), [input], torch)
        self.assertTrue(torch.equal(scalar, input + 0.25))
        mask = torch.tensor([index % 3 == 0 for index in range(16)])
        where = practical((34, 1, 3), [input, -input], torch)
        self.assertTrue(torch.equal(where, torch.where(mask, input, -input)))
        control = practical((34, 1, 4), [input, -input], torch)
        self.assertTrue(torch.equal(control, torch.zeros(16)))
