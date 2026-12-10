"""Frozen historical recipes retain work counts and explicit seeded gradients."""

import struct
import unittest
from unittest.mock import patch

import torch
from graph_probe import graph_operation


def run(words: tuple[int, ...], inputs: list[torch.Tensor]) -> torch.Tensor:
    return graph_operation(struct.pack("<" + "I" * len(words), *words), inputs, torch)


class HistoricalGraphRecipes(unittest.TestCase):
    def test_frozen_chain_paths_match_exact_values_and_seeded_input_gradients(self) -> None:
        for words in ((6, 0), (6, 2), (9, 0, 1), (9, 0, 2)):
            left = torch.tensor([[-2.0, 0.5, 4.0], [1.0, -0.5, 2.0]], requires_grad=True)
            right = torch.tensor([[1.0, -1.0, 2.0], [3.0, 0.5, -2.0]], requires_grad=True)
            seed = torch.tensor([[2.0, -3.0, 0.5], [-1.0, 4.0, 3.0]])
            output = run(words, [left, right])
            expected = torch.tensor([[2.0, -0.25, 24.0], [4.0, 0.0, 0.0]])
            self.assertTrue(torch.equal(output, expected))
            gradients = torch.autograd.grad(output, (left, right), seed)
            self.assertTrue(torch.equal(gradients[0], seed * (2 * left.detach() + right.detach())))
            self.assertTrue(torch.equal(gradients[1], seed * left.detach()))
            self.assertIsNone(left.grad)
            self.assertIsNone(right.grad)

    def test_physical_recipe_executes_one_square_and_both_contractions(self) -> None:
        left = torch.tensor([[1.0, -2.0], [0.5, 3.0]], requires_grad=True)
        right = torch.tensor([[2.0, -1.0], [0.5, 3.0]], requires_grad=True)
        with (
            patch.object(torch, "square", wraps=torch.square) as square,
            patch.object(torch, "matmul", wraps=torch.matmul) as matmul,
        ):
            output = run((8, 1, 1), [left, right])
        self.assertEqual(square.call_count, 1)
        self.assertEqual(matmul.call_count, 2)
        self.assertIs(matmul.call_args_list[0].args[0], left)
        self.assertIs(matmul.call_args_list[1].args[0], left)
        self.assertIs(matmul.call_args_list[0].args[1], matmul.call_args_list[1].args[1])
        self.assertTrue(torch.equal(output, torch.tensor([[7.0, -34.0], [5.5, 55.0]])))
        seed = torch.tensor([[2.0, -1.0], [0.5, 3.0]])
        gradients = torch.autograd.grad(output, (left, right), seed)
        expected_left = 2 * seed @ (right.detach() ** 2).T
        expected_right = 4 * right.detach() * (left.detach().T @ seed)
        self.assertTrue(torch.equal(gradients[0], expected_left))
        self.assertTrue(torch.equal(gradients[1], expected_right))

    def test_eager_chain_preserves_public_broadcasting_empty_shapes_and_strided_inputs(
        self,
    ) -> None:
        left = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).T
        right = torch.tensor([[0.5, -1.0]])
        self.assertFalse(left.is_contiguous())
        self.assertTrue(torch.equal(run((6, 0), [left, right]), (left + right) * left))
        empty = run((6, 0), [torch.empty((0, 3)), torch.ones((1, 3))])
        self.assertEqual(tuple(empty.shape), (0, 3))

    def test_unknown_mode_path_or_operand_contract_is_rejected(self) -> None:
        inputs = [torch.ones((2, 2)), torch.ones((2, 2))]
        for words in ((6,), (6, 1), (6, 3), (8, 0, 1), (8, 1, 2), (9, 0, 0), (9, 0, 3)):
            with self.assertRaises(ValueError):
                run(words, inputs)
        with self.assertRaises(ValueError):
            run((6, 0), inputs[:1])
        with self.assertRaises(ValueError):
            run((6, 0), [value.to(torch.float64) for value in inputs])
