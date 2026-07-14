import unittest

import torch

from ultralytics.utils.loss import v8DetectionLoss


class HierarchyLossTest(unittest.TestCase):
    def test_sterile_logit_is_probability_of_logical_or(self) -> None:
        logits = torch.zeros(1, 3)
        probability = v8DetectionLoss.logical_or_logits(logits).sigmoid()
        self.assertAlmostEqual(float(probability), 0.875, places=6)

    def test_correct_fertility_groups_have_lower_loss(self) -> None:
        criterion = object.__new__(v8DetectionLoss)
        criterion.bce = torch.nn.BCEWithLogitsLoss(reduction="none")
        criterion.hierarchy_fertile_class = 0
        criterion.hierarchy_sterile_classes = (1, 2, 3)
        targets = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]])
        correct = torch.tensor([[[5.0, -5.0, -5.0, -5.0], [-5.0, 5.0, -5.0, -5.0]]])
        wrong = torch.tensor([[[-5.0, 5.0, -5.0, -5.0], [5.0, -5.0, -5.0, -5.0]]])
        correct_loss = criterion.hierarchy_classification_loss(correct, targets, targets.sum())
        wrong_loss = criterion.hierarchy_classification_loss(wrong, targets, targets.sum())
        self.assertLess(float(correct_loss), float(wrong_loss))


if __name__ == "__main__":
    unittest.main()
