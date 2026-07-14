import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from backend.app import create_app
from pollen_yolo.inference import PollenCounts, PollenDetection, PollenPrediction


class FakeDetector:
    settings = type("Settings", (), {"imgsz": 800, "confidence": 0.47, "max_det": 1000})()

    def predict(self, source):
        detections = (
            PollenDetection(1, 2, 3, 4, 0.9, 0, "fertile"),
            PollenDetection(5, 6, 7, 8, 0.8, 1, "typical"),
        )
        return PollenPrediction(detections, PollenCounts.from_labels(["fertile", "typical"]), {"inference": 2.0})


def image_bytes() -> io.BytesIO:
    output = io.BytesIO()
    Image.new("RGB", (16, 16), "white").save(output, format="JPEG")
    output.seek(0)
    return output


class BackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        app = create_app(FakeDetector(), Path(self.directory.name))
        app.config["TESTING"] = True
        self.client = app.test_client()

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_predict_returns_compatible_counts(self) -> None:
        response = self.client.post(
            "/predict", data={"file": (image_bytes(), "水稻花粉.jpg")}, content_type="multipart/form-data"
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["fertile_count"], 1)
        self.assertEqual(payload["sterile_total"], 1)
        self.assertEqual(payload["fertile_rate"], 50.0)
        annotations = self.client.get(f"/annotation/list?image_uuid={payload['image_uuid']}").get_json()
        self.assertEqual(len(annotations), 2)

    def test_download_does_not_allow_arbitrary_paths(self) -> None:
        response = self.client.get("/download_result?file_path=/etc/passwd")
        self.assertEqual(response.status_code, 404)

    def test_health_exposes_dense_detection_limit(self) -> None:
        payload = self.client.get("/health").get_json()
        self.assertEqual(payload["model"]["max_det"], 1000)

    def test_backend_script_imports_outside_project_directory(self) -> None:
        script = Path(__file__).resolve().parents[1] / "backend" / "app.py"
        code = f"import runpy; runpy.run_path({str(script)!r}, run_name='backend_smoke')"
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=self.directory.name,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
