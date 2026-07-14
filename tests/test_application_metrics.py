import unittest

import numpy as np

from pollen_yolo.metrics import detection_confusion, regression_metrics, summarize_detection


class ApplicationMetricsTest(unittest.TestCase):
    def test_perfect_detection_confusion(self) -> None:
        boxes = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float)
        classes = np.array([0, 1])
        confusion = detection_confusion(boxes, classes, boxes.copy(), classes.copy(), class_count=2)
        self.assertEqual(confusion["tp"].tolist(), [1, 1])
        self.assertEqual(confusion["fp"].tolist(), [0, 0])
        self.assertEqual(confusion["fn"].tolist(), [0, 0])
        self.assertEqual(summarize_detection(confusion, ["fertile", "sterile"])["micro_f1"], 1.0)

    def test_wrong_class_is_false_positive_and_false_negative(self) -> None:
        boxes = np.array([[0, 0, 10, 10]], dtype=float)
        confusion = detection_confusion(boxes, np.array([0]), boxes.copy(), np.array([1]), class_count=2)
        self.assertEqual(confusion["tp"].tolist(), [0, 0])
        self.assertEqual(confusion["fp"].tolist(), [0, 1])
        self.assertEqual(confusion["fn"].tolist(), [1, 0])

    def test_regression_metrics(self) -> None:
        metrics = regression_metrics([10, 20], [12, 18])
        self.assertEqual(metrics["mae"], 2.0)
        self.assertEqual(metrics["rmse"], 2.0)
        self.assertEqual(metrics["bias"], 0.0)
        self.assertTrue(np.isclose(metrics["normalized_mae_percent"], 100 * 4 / 30))


if __name__ == "__main__":
    unittest.main()
