"""Flask backend compatible with the existing rice-pollen web interface."""

from __future__ import annotations

import base64
import json
import os
import shutil
import sys
import threading
import time
import uuid
import zipfile
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, send_file
from flask_cors import CORS
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pollen_yolo.inference import CLASS_NAMES, PollenCounts, PollenDetector


ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def safe_display_name(filename: str) -> str:
    """Keep Unicode for display while removing path components and control characters."""
    name = Path(filename.replace("\\", "/")).name.strip()
    return "".join(character for character in name if character.isprintable()) or "image.jpg"


def annotation_counts(annotations: list[dict[str, Any]]) -> PollenCounts:
    return PollenCounts.from_labels([item["label"] for item in annotations])


def decision_fields(counts: PollenCounts, lang: str) -> dict[str, str]:
    """Preserve frontend fields without asserting unvalidated breeding-line thresholds."""
    if lang == "en":
        return {
            "line_type": "Pending expert interpretation",
            "conclusion": f"Measured pollen fertility: {counts.fertility_rate_percent:.2f}%",
            "suggestion": "Apply a validated breeding-line threshold before making a breeding decision.",
        }
    return {
        "line_type": "待专家判定",
        "conclusion": f"本视野花粉可育率为 {counts.fertility_rate_percent:.2f}%",
        "suggestion": "请在建立并验证育种材料判定阈值后再作育种决策。",
    }


def statistics_payload(annotations: list[dict[str, Any]], lang: str = "zh") -> dict[str, Any]:
    counts = annotation_counts(annotations)
    return {**counts.to_api_dict(), **decision_fields(counts, lang)}


def prediction_annotations(prediction: Any) -> list[dict[str, Any]]:
    return [
        {
            "id": f"yolo_{uuid.uuid4().hex}",
            "x1": item.x1,
            "y1": item.y1,
            "x2": item.x2,
            "y2": item.y2,
            "label": item.label,
            "conf": item.confidence,
            "type": "yolo",
        }
        for item in prediction.detections
    ]


def report_row(filename: str, annotations: list[dict[str, Any]], lang: str) -> dict[str, Any]:
    counts = annotation_counts(annotations)
    decision = decision_fields(counts, lang)
    if lang == "en":
        return {
            "Image Name": filename,
            "Fertile Count": counts.fertile,
            "Typical Sterile Count": counts.typical,
            "Stain Sterile Count": counts.stain,
            "Round Sterile Count": counts.circle,
            "Sterile Total": counts.sterile,
            "Total Pollen": counts.total,
            "Fertile Ratio": f"{counts.fertility_rate_percent:.2f}%",
            "Sterile Ratio": f"{100.0 - counts.fertility_rate_percent:.2f}%",
            "Line Type": decision["line_type"],
            "Biological Conclusion": decision["conclusion"],
            "Breeding Suggestion": decision["suggestion"],
        }
    return {
        "图像名称": filename,
        "可育花粉数量": counts.fertile,
        "典败花粉数量": counts.typical,
        "染败花粉数量": counts.stain,
        "圆败花粉数量": counts.circle,
        "不育花粉总数": counts.sterile,
        "花粉总数": counts.total,
        "可育比例": f"{counts.fertility_rate_percent:.2f}%",
        "不育比例": f"{100.0 - counts.fertility_rate_percent:.2f}%",
        "品系判定": decision["line_type"],
        "生物学结论": decision["conclusion"],
        "育种生产建议": decision["suggestion"],
    }


def create_app(detector: PollenDetector | Any | None = None, base_dir: Path | None = None) -> Flask:
    base_dir = (base_dir or PROJECT_ROOT).resolve()
    template_dir = Path(os.environ.get("POLLEN_TEMPLATE_DIR", base_dir / "templates"))
    app = Flask(__name__, template_folder=str(template_dir))
    CORS(app, supports_credentials=True)
    app.config.update(
        JSON_AS_ASCII=False,
        MAX_CONTENT_LENGTH=int(os.environ.get("POLLEN_MAX_UPLOAD_BYTES", 64 * 1024 * 1024)),
        UPLOAD_FOLDER=base_dir / "uploads",
        OUTPUT_FOLDER=base_dir / "outputs",
        TEMP_FOLDER=base_dir / "temp",
    )
    for folder in (app.config["UPLOAD_FOLDER"], app.config["OUTPUT_FOLDER"], app.config["TEMP_FOLDER"]):
        Path(folder).mkdir(parents=True, exist_ok=True)

    if detector is None:
        manifest = Path(os.environ.get("POLLEN_MODEL_MANIFEST", base_dir / "artifacts" / "models" / "current.json"))
        detector = PollenDetector.from_manifest(manifest)
    app.detector = detector
    app.annotation_store: dict[str, list[dict[str, Any]]] = {}
    app.image_store: dict[str, dict[str, Any]] = {}
    app.batch_progress: dict[str, dict[str, Any]] = {}
    app.state_lock = threading.RLock()

    def save_upload(file_storage: Any, destination: Path) -> tuple[Path, str]:
        display_name = safe_display_name(file_storage.filename or "image.jpg")
        suffix = Path(display_name).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise ValueError(f"Unsupported image type: {suffix or 'missing extension'}")
        path = destination / f"{uuid.uuid4().hex}{suffix}"
        file_storage.save(path)
        with Image.open(path) as image:
            image.verify()
        return path, display_name

    def register_prediction(path: Path, filename: str) -> tuple[str, list[dict[str, Any]], Any]:
        prediction = app.detector.predict(str(path))
        annotations = prediction_annotations(prediction)
        image_uuid = str(uuid.uuid4())
        output_path = Path(app.config["OUTPUT_FOLDER"]) / f"pred_{image_uuid}{path.suffix.lower()}"
        shutil.copy2(path, output_path)
        with app.state_lock:
            app.annotation_store[image_uuid] = annotations
            app.image_store[image_uuid] = {"filename": filename, "path": output_path}
        return image_uuid, annotations, prediction

    @app.get("/")
    def index():
        if (template_dir / "index.html").is_file():
            return render_template("index.html")
        return jsonify({"service": "rice-pollen-fertility", "status": "ready"})

    @app.get("/health")
    def health():
        settings = getattr(app.detector, "settings", None)
        return jsonify(
            {
                "status": "ok",
                "classes": list(CLASS_NAMES),
                "model": {
                    "imgsz": getattr(settings, "imgsz", None),
                    "confidence": getattr(settings, "confidence", None),
                    "agnostic_nms": getattr(settings, "agnostic_nms", None),
                    "max_det": getattr(settings, "max_det", None),
                },
            }
        )

    @app.post("/predict")
    def predict():
        file_storage = request.files.get("file")
        if file_storage is None or not file_storage.filename:
            return jsonify({"error": "未上传图像文件"}), 400
        try:
            path, filename = save_upload(file_storage, Path(app.config["UPLOAD_FOLDER"]))
            image_uuid, annotations, prediction = register_prediction(path, filename)
            return jsonify(
                {
                    "success": True,
                    "image_uuid": image_uuid,
                    "filename": filename,
                    **statistics_payload(annotations, "zh"),
                    "speed_ms": prediction.speed_ms,
                }
            )
        except (ValueError, OSError) as error:
            return jsonify({"error": str(error)}), 400
        except Exception as error:
            app.logger.exception("Prediction failed")
            return jsonify({"error": f"预测失败: {error}"}), 500

    @app.get("/annotation/list")
    def list_annotations():
        image_uuid = request.args.get("image_uuid", "")
        if not image_uuid:
            return jsonify({"error": "缺少 image_uuid"}), 400
        with app.state_lock:
            return jsonify(list(app.annotation_store.get(image_uuid, [])))

    @app.post("/annotation/add")
    def add_annotation():
        data = request.get_json(silent=True) or {}
        required = ("image_uuid", "x1", "y1", "x2", "y2", "label")
        if any(data.get(key) is None for key in required) or data.get("label") not in CLASS_NAMES:
            return jsonify({"error": "参数不完整或标签无效"}), 400
        annotation = {
            "id": data.get("id") or f"user_{uuid.uuid4().hex}",
            "x1": float(data["x1"]),
            "y1": float(data["y1"]),
            "x2": float(data["x2"]),
            "y2": float(data["y2"]),
            "label": data["label"],
            "conf": 1.0,
            "type": "user",
        }
        with app.state_lock:
            image_uuid = data["image_uuid"]
            if image_uuid not in app.annotation_store:
                return jsonify({"error": "图像不存在"}), 404
            app.annotation_store[image_uuid].append(annotation)
            payload = statistics_payload(app.annotation_store[image_uuid], "zh")
        return jsonify({"success": True, **payload})

    @app.post("/annotation/delete")
    def delete_annotation():
        data = request.get_json(silent=True) or {}
        image_uuid = data.get("image_uuid")
        annotation_id = data.get("annotation_id")
        if not image_uuid or not annotation_id:
            return jsonify({"error": "参数不完整"}), 400
        with app.state_lock:
            if image_uuid not in app.annotation_store:
                return jsonify({"error": "图像不存在"}), 404
            before = len(app.annotation_store[image_uuid])
            app.annotation_store[image_uuid] = [
                item for item in app.annotation_store[image_uuid] if item["id"] != annotation_id
            ]
            if len(app.annotation_store[image_uuid]) == before:
                return jsonify({"error": "标注不存在"}), 404
            payload = statistics_payload(app.annotation_store[image_uuid], "zh")
        return jsonify({"success": True, **payload})

    @app.get("/get_batch_image")
    def get_batch_image():
        image_uuid = request.args.get("image_uuid", "")
        with app.state_lock:
            record = app.image_store.get(image_uuid)
            annotations = list(app.annotation_store.get(image_uuid, []))
        if not record:
            return jsonify({"error": "图像不存在"}), 404
        with Image.open(record["path"]) as image:
            output = BytesIO()
            image.convert("RGB").save(output, format="JPEG", quality=92)
        encoded = base64.b64encode(output.getvalue()).decode("ascii")
        return jsonify(
            {
                "success": True,
                "image": f"data:image/jpeg;base64,{encoded}",
                "filename": record["filename"],
                **statistics_payload(annotations, "zh"),
            }
        )

    def process_batch(batch_uuid: str, items: list[tuple[Path, str]], lang: str) -> None:
        output_dir = Path(app.config["OUTPUT_FOLDER"]) / f"{batch_uuid}_{datetime.now():%Y%m%d_%H%M%S}"
        output_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        results = []
        try:
            for index, (path, filename) in enumerate(items, start=1):
                try:
                    image_uuid, annotations, _ = register_prediction(path, filename)
                    counts_payload = statistics_payload(annotations, lang)
                    results.append(
                        {
                            "filename": filename,
                            "image_uuid": image_uuid,
                            **counts_payload,
                            "fertile_ratio": f"{counts_payload['fertile_rate']:.2f}%",
                        }
                    )
                    rows.append(report_row(filename, annotations, lang))
                except Exception as error:
                    app.logger.exception("Batch item failed: %s", filename)
                    results.append({"filename": filename, "error": str(error)})
                with app.state_lock:
                    app.batch_progress[batch_uuid].update(processed=index, results=list(results))

            excel_name = "pollen_summary_zh.xlsx" if lang == "zh" else "pollen_summary_en.xlsx"
            excel_path = output_dir / excel_name
            pd.DataFrame(rows).to_excel(excel_path, index=False)
            zip_path = Path(app.config["OUTPUT_FOLDER"]) / f"pollen_results_{batch_uuid}.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.write(excel_path, excel_path.name)
            with app.state_lock:
                app.batch_progress[batch_uuid].update(
                    finished=True,
                    results=results,
                    excel_file=str(excel_path),
                    zip_file=str(zip_path),
                )
        except Exception as error:
            app.logger.exception("Batch failed")
            with app.state_lock:
                app.batch_progress[batch_uuid].update(finished=True, error=str(error))
        finally:
            shutil.rmtree(Path(app.config["TEMP_FOLDER"]) / batch_uuid, ignore_errors=True)

    @app.post("/batch_upload")
    def batch_upload():
        files = [item for item in request.files.getlist("files") if item.filename]
        if not files:
            return jsonify({"error": "未上传图像文件"}), 400
        lang = request.args.get("lang", "zh")
        lang = lang if lang in {"zh", "en"} else "zh"
        batch_uuid = str(uuid.uuid4())
        temp_dir = Path(app.config["TEMP_FOLDER"]) / batch_uuid
        temp_dir.mkdir(parents=True)
        try:
            items = [save_upload(file_storage, temp_dir) for file_storage in files]
        except (ValueError, OSError) as error:
            shutil.rmtree(temp_dir, ignore_errors=True)
            return jsonify({"error": str(error)}), 400
        with app.state_lock:
            app.batch_progress[batch_uuid] = {
                "total": len(items),
                "processed": 0,
                "results": [],
                "zip_file": None,
                "excel_file": None,
                "finished": False,
                "lang": lang,
            }
        threading.Thread(target=process_batch, args=(batch_uuid, items, lang), daemon=True).start()
        return jsonify({"success": True, "batch_uuid": batch_uuid, "total_images": len(items)})

    @app.get("/batch_predict_progress")
    def batch_predict_progress():
        batch_uuid = request.args.get("batch_uuid", "")

        def events():
            while True:
                with app.state_lock:
                    progress = dict(app.batch_progress.get(batch_uuid, {}))
                if not progress:
                    yield f"event: error\ndata: {json.dumps({'error': 'batch not found'})}\n\n"
                    return
                if progress["finished"]:
                    payload = {key: progress.get(key) for key in ("results", "zip_file", "error")}
                    yield f"event: complete\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    return
                payload = {key: progress[key] for key in ("processed", "total")}
                yield f"event: progress\ndata: {json.dumps(payload)}\n\n"
                time.sleep(0.5)

        return Response(events(), mimetype="text/event-stream")

    @app.get("/download_single_excel")
    def download_single_excel():
        image_uuid = request.args.get("image_uuid", "")
        lang = request.args.get("lang", "zh")
        lang = lang if lang in {"zh", "en"} else "zh"
        with app.state_lock:
            record = app.image_store.get(image_uuid)
            annotations = list(app.annotation_store.get(image_uuid, []))
        if not record:
            return jsonify({"error": "图像不存在"}), 404
        row = {"Detection Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **report_row(record["filename"], annotations, lang)}
        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            pd.DataFrame([row]).to_excel(writer, sheet_name="Report", index=False)
        output.seek(0)
        return send_file(
            output,
            as_attachment=True,
            download_name=f"pollen_report_{image_uuid}.xlsx",
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    @app.get("/download_batch_excel")
    def download_batch_excel():
        batch_uuid = request.args.get("batch_uuid", "")
        with app.state_lock:
            path = app.batch_progress.get(batch_uuid, {}).get("excel_file")
        if not path or not Path(path).is_file():
            return jsonify({"error": "文件不存在"}), 404
        return send_file(path, as_attachment=True)

    @app.get("/download_result")
    def download_result():
        requested = request.args.get("file_path", "")
        if not requested:
            return jsonify({"error": "文件不存在"}), 404
        path = Path(requested).resolve()
        output_root = Path(app.config["OUTPUT_FOLDER"]).resolve()
        if not path.is_file() or path.suffix.lower() != ".zip" or not path.is_relative_to(output_root):
            return jsonify({"error": "文件不存在"}), 404
        return send_file(path, as_attachment=True, mimetype="application/zip")

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), threaded=True)
