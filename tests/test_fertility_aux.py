import unittest
from types import SimpleNamespace

import torch

from ultralytics.nn.modules.head import Detect, FertilityAuxDetect
from ultralytics.utils.loss import v8DetectionLoss


class FertilityAuxiliaryTest(unittest.TestCase):
    def test_auxiliary_logits_exist_only_during_training(self) -> None:
        head = FertilityAuxDetect(nc=4, ch=(32, 64))
        head.train()
        outputs = head([torch.randn(2, 32, 16, 16), torch.randn(2, 64, 8, 8)])
        self.assertEqual([tuple(item.shape) for item in outputs], [(2, 68, 16, 16), (2, 68, 8, 8)])
        self.assertEqual([tuple(item.shape) for item in head.aux_outputs], [(2, 2, 16, 16), (2, 2, 8, 8)])

        head.stride = torch.tensor([8.0, 16.0])
        head.eval()
        with torch.no_grad():
            prediction, raw = head([torch.randn(2, 32, 16, 16), torch.randn(2, 64, 8, 8)])
        self.assertEqual(prediction.shape[1], 8)
        self.assertEqual(len(raw), 2)
        self.assertIsNone(head.aux_outputs)

    def test_clean_detect_head_accepts_every_non_auxiliary_weight(self) -> None:
        auxiliary = FertilityAuxDetect(nc=4, ch=(32, 64))
        clean = Detect(nc=4, ch=(32, 64))
        state = {key: value for key, value in auxiliary.state_dict().items() if not key.startswith("aux_cv3.")}
        incompatibility = clean.load_state_dict(state, strict=False)
        self.assertEqual(incompatibility.missing_keys, [])
        self.assertEqual(incompatibility.unexpected_keys, [])

    def test_matching_binary_teacher_reduces_distillation_loss(self) -> None:
        criterion = object.__new__(v8DetectionLoss)
        criterion.bce = torch.nn.BCEWithLogitsLoss(reduction="none")
        criterion.hierarchy_fertile_class = 0
        criterion.hierarchy_sterile_classes = (1, 2, 3)
        criterion.distillation_temperature = 2.0
        main_logits = torch.tensor([[[6.0, -6.0, -6.0, -6.0]]])
        targets = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
        foreground = torch.tensor([[True]])

        criterion.head = SimpleNamespace(aux_outputs=[torch.tensor([[[[6.0]], [[-6.0]]]])])
        _, matching = criterion.fertility_auxiliary_losses(main_logits, targets, targets.sum(), foreground)
        criterion.head = SimpleNamespace(aux_outputs=[torch.tensor([[[[-6.0]], [[6.0]]]])])
        _, conflicting = criterion.fertility_auxiliary_losses(main_logits, targets, targets.sum(), foreground)
        self.assertLess(float(matching), float(conflicting))


if __name__ == "__main__":
    unittest.main()
