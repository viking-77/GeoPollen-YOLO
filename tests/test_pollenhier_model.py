import unittest
from pathlib import Path

from ultralytics import YOLO
from ultralytics.nn.modules import CFHDetect, DPD, SMDG


PROJECT = Path(__file__).resolve().parents[1]


class PollenHierModelTest(unittest.TestCase):
    def test_full_model_contains_expected_modules_and_scales(self) -> None:
        model = YOLO(
            str(
                PROJECT
                / "ablation_archive/legacy_b6bacc4/configs/models/"
                "yolov13n-p3p4-dpd-smdg-cfh.yaml"
            )
        ).model
        modules = list(model.modules())
        self.assertEqual(sum(isinstance(module, DPD) for module in modules), 2)
        self.assertEqual(sum(isinstance(module, SMDG) for module in modules), 1)
        self.assertEqual(sum(isinstance(module, CFHDetect) for module in modules), 1)
        self.assertEqual(model.model[-1].nl, 2)
        self.assertEqual(tuple(float(value) for value in model.stride), (8.0, 16.0))


if __name__ == "__main__":
    unittest.main()
