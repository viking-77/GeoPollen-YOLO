"""Thread-safe four-class rice-pollen inference and fertility aggregation."""

from __future__ import annotations

import hashlib
import json
import threading
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


CLASS_NAMES = ("fertile", "typical", "stain", "circle")
STERILE_NAMES = ("typical", "stain", "circle")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class DetectorSettings:
    weights: Path
    imgsz: int
    confidence: float
    iou: float = 0.7
    agnostic_nms: bool = True
    max_det: int = 1000
    device: str = "0"
    half: bool = True

    @classmethod
    def from_manifest(cls, manifest_path: Path) -> "DetectorSettings":
        manifest_path = manifest_path.resolve()
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        weights = Path(data["weights"])
        if not weights.is_absolute():
            weights = (manifest_path.parent / weights).resolve()
        expected_digest = data.get("weights_sha256")
        if expected_digest and weights.is_file():
            observed_digest = file_sha256(weights)
            if observed_digest != expected_digest:
                raise ValueError(
                    f"Weight SHA-256 mismatch for {weights}: expected {expected_digest}, got {observed_digest}"
                )
        return cls(
            weights=weights,
            imgsz=int(data["imgsz"]),
            confidence=float(data["confidence"]),
            iou=float(data.get("iou", 0.7)),
            agnostic_nms=bool(data.get("agnostic_nms", True)),
            max_det=int(data.get("max_det", 1000)),
            device=str(data.get("device", "0")),
            half=bool(data.get("half", True)),
        )


@dataclass(frozen=True)
class PollenDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    label: str


@dataclass(frozen=True)
class PollenCounts:
    fertile: int
    typical: int
    stain: int
    circle: int
    sterile: int
    total: int
    fertility_rate_percent: float

    @classmethod
    def from_labels(cls, labels: list[str]) -> "PollenCounts":
        counts = Counter(labels)
        fertile = counts["fertile"]
        typical = counts["typical"]
        stain = counts["stain"]
        circle = counts["circle"]
        sterile = typical + stain + circle
        total = fertile + sterile
        rate = 100.0 * fertile / total if total else 0.0
        return cls(fertile, typical, stain, circle, sterile, total, rate)

    def to_api_dict(self) -> dict[str, int | float]:
        return {
            "fertile_count": self.fertile,
            "typical_count": self.typical,
            "stain_count": self.stain,
            "circle_count": self.circle,
            "sterile_total": self.sterile,
            "total_count": self.total,
            "fertile_rate": round(self.fertility_rate_percent, 4),
        }


@dataclass(frozen=True)
class PollenPrediction:
    detections: tuple[PollenDetection, ...]
    counts: PollenCounts
    speed_ms: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "detections": [asdict(item) for item in self.detections],
            "counts": self.counts.to_api_dict(),
            "speed_ms": self.speed_ms,
        }


class PollenDetector:
    """Own one YOLO model and serialize calls for safe Flask worker-thread use."""

    def __init__(self, settings: DetectorSettings, model: Any | None = None) -> None:
        self.settings = settings
        if model is None:
            from ultralytics import YOLO

            if not settings.weights.is_file():
                raise FileNotFoundError(f"Model weights not found: {settings.weights}")
            model = YOLO(str(settings.weights))
        self.model = model
        self.lock = threading.Lock()
        self._validate_class_names()

    @classmethod
    def from_manifest(cls, manifest_path: Path) -> "PollenDetector":
        return cls(DetectorSettings.from_manifest(manifest_path))

    def _validate_class_names(self) -> None:
        names = self.model.names
        ordered = tuple(names[index] for index in range(len(names))) if isinstance(names, dict) else tuple(names)
        if ordered != CLASS_NAMES:
            raise ValueError(f"Expected class names {CLASS_NAMES}, got {ordered}")

    def predict(self, source: Any) -> PollenPrediction:
        with self.lock:
            result = self.model.predict(
                source=source,
                imgsz=self.settings.imgsz,
                conf=self.settings.confidence,
                iou=self.settings.iou,
                agnostic_nms=self.settings.agnostic_nms,
                max_det=self.settings.max_det,
                device=self.settings.device,
                half=self.settings.half,
                verbose=False,
            )[0]
        detections = []
        for box in result.boxes.cpu().numpy():
            class_id = int(box.cls.item())
            x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
            detections.append(
                PollenDetection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=float(box.conf.item()),
                    class_id=class_id,
                    label=CLASS_NAMES[class_id],
                )
            )
        labels = [item.label for item in detections]
        speed = {key: float(value) for key, value in getattr(result, "speed", {}).items()}
        return PollenPrediction(tuple(detections), PollenCounts.from_labels(labels), speed)
