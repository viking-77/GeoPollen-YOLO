import unittest

import torch

from ultralytics.nn.modules import CFHDetect


class CFHHeadTest(unittest.TestCase):
    def test_neutral_logits_form_valid_hierarchy(self) -> None:
        raw = torch.zeros(1, 5, 1, 1)
        probabilities = CFHDetect.conditional_class_probabilities(raw)
        expected = torch.tensor([0.25, 1 / 12, 1 / 12, 1 / 12]).view(1, 4, 1, 1)
        self.assertTrue(torch.allclose(probabilities, expected, atol=1e-6))
        self.assertTrue(torch.allclose(probabilities.sum(1), torch.tensor([[[0.5]]]), atol=1e-6))

    def test_objectness_gates_background(self) -> None:
        raw = torch.zeros(1, 5, 1, 1)
        raw[:, 0] = -20.0
        probabilities = CFHDetect.conditional_class_probabilities(raw)
        self.assertLess(float(probabilities.sum()), 1e-6)

    def test_fertility_and_subtype_are_conditionally_factorized(self) -> None:
        raw = torch.tensor([20.0, 20.0, -10.0, 10.0, -10.0]).view(1, 5, 1, 1)
        probabilities = CFHDetect.conditional_class_probabilities(raw)
        self.assertLess(float(probabilities[:, 0]), 1e-6)
        self.assertGreater(float(probabilities[:, 2]), 0.999)

    def test_probability_logits_round_trip(self) -> None:
        raw = torch.randn(2, 5, 4, 4)
        probabilities = CFHDetect.conditional_class_probabilities(raw)
        reconstructed = CFHDetect.conditional_class_logits(raw).sigmoid()
        self.assertTrue(torch.allclose(probabilities, reconstructed, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
