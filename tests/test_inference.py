import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pollen_yolo.inference import CLASS_NAMES, DetectorSettings, PollenCounts, PollenDetector


class FakeBox:
    def __init__(self, class_id: int, confidence: float = 0.8) -> None:
        self.cls = SimpleNamespace(item=lambda: class_id)
        self.conf = SimpleNamespace(item=lambda: confidence)
        self.xyxy = np.asarray([[1.0, 2.0, 3.0, 4.0]])


class FakeBoxes(list):
    def cpu(self):
        return self

    def numpy(self):
        return self


class FakeModel:
    names = dict(enumerate(CLASS_NAMES))

    def __init__(self) -> None:
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        boxes = FakeBoxes([FakeBox(0), FakeBox(1), FakeBox(2), FakeBox(3)])
        return [SimpleNamespace(boxes=boxes, speed={"inference": 2.0})]


class InferenceTests(unittest.TestCase):
    def test_counts_preserve_four_classes_and_binary_total(self) -> None:
        counts = PollenCounts.from_labels(["fertile", "fertile", "typical", "stain", "circle"])
        self.assertEqual(counts.fertile, 2)
        self.assertEqual(counts.sterile, 3)
        self.assertEqual(counts.total, 5)
        self.assertAlmostEqual(counts.fertility_rate_percent, 40.0)

    def test_manifest_resolves_relative_weights(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "model.json"
            manifest.write_text(
                json.dumps({"weights": "best.pt", "imgsz": 800, "confidence": 0.47}), encoding="utf-8"
            )
            settings = DetectorSettings.from_manifest(manifest)
            self.assertEqual(settings.weights, root / "best.pt")
            self.assertEqual(settings.max_det, 1000)

    def test_manifest_rejects_weight_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "best.pt").write_bytes(b"model contents")
            manifest = root / "model.json"
            manifest.write_text(
                json.dumps(
                    {
                        "weights": "best.pt",
                        "weights_sha256": "0" * 64,
                        "imgsz": 960,
                        "confidence": 0.45,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                DetectorSettings.from_manifest(manifest)

    def test_detector_uses_manifest_settings(self) -> None:
        model = FakeModel()
        settings = DetectorSettings(Path("unused.pt"), imgsz=800, confidence=0.47)
        prediction = PollenDetector(settings, model=model).predict("image.jpg")
        self.assertEqual(prediction.counts.total, 4)
        self.assertEqual(prediction.counts.sterile, 3)
        self.assertEqual(model.calls[0]["max_det"], 1000)
        self.assertEqual(model.calls[0]["conf"], 0.47)
        self.assertTrue(model.calls[0]["agnostic_nms"])


if __name__ == "__main__":
    unittest.main()
