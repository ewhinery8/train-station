"""The six frozen functional recipes retain graph preparation and leave slots untouched."""

import unittest
from unittest.mock import patch

import torch
from functional_item import PreparedFunctional, validate_words


class FunctionalItemRecipes(unittest.TestCase):
    def test_six_retained_parent_requests_match_the_exact_sparse_seed_oracle(self) -> None:
        source = torch.zeros((512, 512), dtype=torch.float32)
        for kind in (0, 1):
            for count in (1, 8, 64):
                owner = PreparedFunctional((36, 1, kind, count), [source], torch)
                parent, items, seeds = owner._parent, tuple(owner._items), tuple(owner._seeds)
                expected = torch.zeros_like(source)
                for index in range(count):
                    if kind:
                        expected[:, index * 7] = index + 2
                    else:
                        expected.reshape(-1)[index * 4093] = index + 2
                expected_words = expected.view(torch.int32).reshape(-1).to(torch.int64)
                for _ in range(3):
                    owner.reset()
                    owner.invoke(capture=True)
                    packet = owner.observe()
                    self.assertEqual(packet[:7].tolist(), [1, kind, count, 512, 512, 0, 0])
                    self.assertTrue(torch.equal(packet[7:], expected_words))
                    self.assertIs(owner._parent, parent)
                    self.assertTrue(all(left is right for left, right in zip(owner._items, items)))
                    self.assertTrue(all(left is right for left, right in zip(owner._seeds, seeds)))
                    self.assertIsNone(parent.grad)
                owner.reset()
                owner.invoke(capture=False)
                with self.assertRaises(ValueError):
                    owner.observe()

    def test_requests_use_explicit_parent_only_nonunit_seeds_and_retain_the_primal(self) -> None:
        owner = PreparedFunctional((36, 1, 1, 8), [torch.zeros((512, 512))], torch)
        original = torch.autograd.grad
        with patch.object(torch.autograd, "grad", wraps=original) as call:
            owner.invoke(capture=True)
        self.assertEqual(call.call_count, 1)
        arguments, keywords = call.call_args
        self.assertEqual(arguments[1], (owner._parent,))
        self.assertEqual(len(arguments[0]), 8)
        self.assertEqual([seed[0].item() for seed in arguments[2]], list(range(2, 10)))
        self.assertEqual(
            keywords, {"retain_graph": True, "create_graph": False, "allow_unused": False}
        )

    def test_implicit_backward_substitution_and_malformed_recipe_or_parent_are_rejected(
        self,
    ) -> None:
        for words in ((25, 1, 4, 1), (36, 2, 0, 1), (36, 1, 2, 1), (36, 1, 0, 2)):
            with self.assertRaises(ValueError):
                validate_words(words)
        for source in (torch.ones((512, 512)), torch.zeros((512,)), torch.zeros((512, 512)).T):
            with self.assertRaises(ValueError):
                PreparedFunctional((36, 1, 0, 1), [source], torch)
        owner = PreparedFunctional((36, 1, 0, 1), [torch.zeros((512, 512))], torch)
        original = torch.autograd.grad

        def implicit(outputs, inputs, seeds, **keywords):
            result = original(outputs, inputs, seeds, **keywords)
            inputs[0].grad = result[0]
            return result

        with patch.object(torch.autograd, "grad", side_effect=implicit):
            with self.assertRaisesRegex(ValueError, "implicit gradient slot"):
                owner.invoke(capture=True)
