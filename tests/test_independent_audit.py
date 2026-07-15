from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class IndependentAuditTest(unittest.TestCase):
    def test_reports_cross_set_duplicate_and_missing_label(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference"
            candidate = root / "candidate"
            labels = candidate / "labels"
            reference.mkdir()
            candidate.mkdir()
            labels.mkdir()

            original = reference / "original.jpg"
            Image.new("RGB", (16, 12), color=(10, 20, 30)).save(original)
            duplicate = candidate / "duplicate.jpg"
            shutil.copy2(original, duplicate)
            novel = candidate / "novel.jpg"
            Image.new("RGB", (16, 12), color=(40, 50, 60)).save(novel)
            (labels / "novel.txt").write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
            output = root / "audit.json"

            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "audit_independent.py"),
                    "--reference-images",
                    str(reference),
                    "--candidate",
                    str(candidate),
                    "--output",
                    str(output),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["reference_image_count"], 1)
            self.assertEqual(report["candidate_image_count"], 2)
            self.assertEqual(report["exact_cross_set_duplicate_count"], 1)
            self.assertEqual(report["missing_label_count"], 1)
            self.assertEqual(report["invalid_label_count"], 0)
            self.assertEqual(report["orphan_label_count"], 0)
            self.assertEqual(report["novel_labelled_image_count"], 1)
            self.assertFalse(report["eligible_for_labelled_independent_evaluation"])

    def test_prefers_standard_images_directory_and_validates_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference"
            candidate = root / "candidate"
            images = candidate / "images"
            labels = candidate / "labels"
            reference.mkdir()
            images.mkdir(parents=True)
            labels.mkdir()

            Image.new("RGB", (16, 12)).save(candidate / "stale.jpg")
            Image.new("RGB", (16, 12), color=(1, 2, 3)).save(images / "sample.jpg")
            (labels / "sample.txt").write_text("4 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            (labels / "classes.txt").write_text("fertile\n", encoding="utf-8")
            output = root / "audit.json"

            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "audit_independent.py"),
                    "--reference-images",
                    str(reference),
                    "--candidate",
                    str(candidate),
                    "--output",
                    str(output),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["candidate_image_count"], 1)
            self.assertEqual(report["invalid_label_count"], 1)
            self.assertEqual(report["orphan_label_count"], 0)
            self.assertFalse(report["eligible_for_labelled_independent_evaluation"])


if __name__ == "__main__":
    unittest.main()
