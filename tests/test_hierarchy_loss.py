import unittest

import torch

from ultralytics.utils.loss import BboxLoss, v8DetectionLoss


class HierarchyLossTest(unittest.TestCase):
    def test_nwd_is_one_for_identical_boxes_and_smooth_for_disjoint_tiny_boxes(self) -> None:
        identical = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
        shifted = torch.tensor([[2.0, 0.0, 4.0, 2.0]])
        self.assertAlmostEqual(
            float(BboxLoss.normalized_wasserstein_similarity(identical, identical)), 1.0, places=6
        )
        similarity = BboxLoss.normalized_wasserstein_similarity(identical, shifted, constant=32.0)
        self.assertGreater(float(similarity), 0.0)
        self.assertLess(float(similarity), 1.0)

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

    def test_rate_consistency_prefers_correct_image_level_rate(self) -> None:
        criterion = object.__new__(v8DetectionLoss)
        criterion.hierarchy_fertile_class = 0
        criterion.hierarchy_sterile_classes = (1, 2, 3)
        criterion.rate_consistency_beta = 0.02
        # Two anchors for GT 0 and one anchor for GT 1. Per-GT pooling must keep the target rate at 1/2.
        targets = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]])
        foreground = torch.tensor([[True, True, True]])
        target_gt_idx = torch.tensor([[0, 0, 1]])
        gt_labels = torch.tensor([[[0.0], [1.0]]])
        mask_gt = torch.tensor([[[True], [True]]])
        correct = torch.tensor([[[6.0, -6.0, -6.0, -6.0], [6.0, -6.0, -6.0, -6.0], [-6.0, 6.0, -6.0, -6.0]]])
        wrong = torch.tensor([[[6.0, -6.0, -6.0, -6.0], [6.0, -6.0, -6.0, -6.0], [6.0, -6.0, -6.0, -6.0]]])

        correct_loss = criterion.fertility_rate_consistency_loss(
            correct, targets, foreground, target_gt_idx, gt_labels, mask_gt
        )
        wrong_loss = criterion.fertility_rate_consistency_loss(
            wrong, targets, foreground, target_gt_idx, gt_labels, mask_gt
        )
        self.assertLess(float(correct_loss), float(wrong_loss))

    def test_rate_consistency_is_differentiable(self) -> None:
        criterion = object.__new__(v8DetectionLoss)
        criterion.hierarchy_fertile_class = 0
        criterion.hierarchy_sterile_classes = (1, 2, 3)
        criterion.rate_consistency_beta = 0.02
        logits = torch.zeros(1, 2, 4, requires_grad=True)
        loss = criterion.fertility_rate_consistency_loss(
            logits,
            torch.tensor([[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]]),
            torch.tensor([[True, True]]),
            torch.tensor([[0, 1]]),
            torch.tensor([[[0.0], [1.0]]]),
            torch.tensor([[[True], [True]]]),
        )
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
