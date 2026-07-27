#!/usr/bin/env python3
"""Generate the locked seed-3407 P3-only optimization experiment set for Fig. 9."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import yaml


ROOT = Path("/home/a100/mystudy/pollen_insight_a100_controls")
MAIN_ROOT = Path("/home/a100/mystudy/pollen_insight_a100_final")
MODEL_DIR = ROOT / "configs" / "models"
EXPERIMENT_DIR = ROOT / "configs" / "experiments"
CONTRACT = ROOT / "state" / "fig9_p3only_contract.json"

BASE_MODEL = MAIN_ROOT / "configs" / "models" / "yolov13n-p3-only-hier.yaml"
BASE_EXPERIMENT = MAIN_ROOT / "configs" / "experiments" / "ablation-p3-only-hier-fold0.yaml"

EXPECTED_BASE_MODEL_SHA256 = "277b8a88d6c84c8a04a5ff7b7f49d595e2446217d8a244e4404dc0814d10e34a"
COMMON_TRAIN = {
    "data": "configs/data/pollen-fold0.yaml",
    "project": "runs/train",
    "epochs": 300,
    "patience": 80,
    "imgsz": 960,
    "batch": 16,
    "device": 0,
    "workers": 4,
    "cache": "disk",
    "optimizer": "AdamW",
    "lr0": 0.001,
    "lrf": 0.01,
    "weight_decay": 0.0005,
    "warmup_epochs": 5,
    "cos_lr": True,
    "amp": True,
    "deterministic": True,
    "seed": 3407,
    "max_det": 1000,
    "close_mosaic": 20,
    "mosaic": 1.0,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "degrees": 180.0,
    "translate": 0.08,
    "scale": 0.30,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.5,
    "fliplr": 0.5,
    "hsv_h": 0.005,
    "hsv_s": 0.15,
    "hsv_v": 0.15,
    "plots": True,
    "save": True,
    "val": True,
    "verbose": True,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8-sig"))


def write_locked(path: Path, value: object, *, as_json: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if as_json:
        text = json.dumps(value, indent=2, sort_keys=True) + "\n"
    else:
        text = yaml.safe_dump(value, sort_keys=False, allow_unicode=True)
    if path.exists():
        current = path.read_text(encoding="utf-8")
        if current != text:
            raise FileExistsError(f"refusing to overwrite non-identical locked file: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def base_model() -> dict:
    if sha256(BASE_MODEL) != EXPECTED_BASE_MODEL_SHA256:
        raise RuntimeError(f"unexpected P3-only base model hash: {sha256(BASE_MODEL)}")
    model = read_yaml(BASE_MODEL)
    if model["head"][-1] != [[23], 1, "Detect", ["nc"]]:
        raise RuntimeError("the frozen GeoPollen P3-only base head is not the expected layer-23 Detect head")
    return model


def source_section(name: str) -> dict:
    return read_yaml(ROOT / "configs" / "models" / name)


def replace_head(model: dict, head_name: str) -> dict:
    output = deepcopy(model)
    output["head"][-1] = [[23], 1, head_name, ["nc"]]
    return output


def build_models() -> dict[str, dict]:
    base = base_model()
    cfh_source = source_section("yolov13n-p3p4-cfh-aux.yaml")
    conditional_source = source_section("yolov13n-p3p4-conditional.yaml")
    conditional_aux_source = source_section("yolov13n-p3p4-conditional-aux.yaml")
    ema_source = source_section("yolov13n-p3p4-fad-ema.yaml")
    ema_lite_source = source_section("yolov13n-p3p4-fad-ema-lite.yaml")
    frc_source = source_section("yolov13n-p3p4-frc.yaml")
    nwd_source = source_section("yolov13n-p3p4-nwd.yaml")

    cfh_aux = replace_head(base, "CFHDetect")
    cfh_aux["fertility_hierarchy"] = deepcopy(cfh_source["fertility_hierarchy"])

    conditional = replace_head(base, "ConditionalHierarchyDetect")
    conditional["fertility_hierarchy"] = deepcopy(conditional_source["fertility_hierarchy"])
    conditional["conditional_hierarchy"] = deepcopy(conditional_source["conditional_hierarchy"])

    conditional_aux = replace_head(base, "ConditionalHierarchyAuxDetect")
    conditional_aux["fertility_hierarchy"] = deepcopy(conditional_aux_source["fertility_hierarchy"])
    conditional_aux["conditional_hierarchy"] = deepcopy(conditional_aux_source["conditional_hierarchy"])

    fad_ema = replace_head(base, "FertilityAuxDetect")
    fad_ema["fertility_aux_distillation"] = deepcopy(ema_source["fertility_aux_distillation"])

    fad_ema_lite = replace_head(base, "FertilityAuxDetect")
    fad_ema_lite["fertility_aux_distillation"] = deepcopy(ema_lite_source["fertility_aux_distillation"])

    dpd_hier = deepcopy(base)
    dpd_hier["backbone"][1] = [-1, 1, "DPD", [128]]
    dpd_hier["backbone"][3] = [-1, 1, "DPD", [256]]

    smdg_hier = deepcopy(base)
    smdg_hier["head"][-1:] = [
        [-1, 1, "SMDG", []],
        [[24], 1, "Detect", ["nc"]],
    ]

    frc = deepcopy(base)
    frc["fertility_rate_consistency"] = deepcopy(frc_source["fertility_rate_consistency"])

    nwd = deepcopy(base)
    nwd["tiny_object_nwd"] = deepcopy(nwd_source["tiny_object_nwd"])

    return {
        "cfh-aux": cfh_aux,
        "conditional": conditional,
        "conditional-aux": conditional_aux,
        "fad-ema": fad_ema,
        "fad-ema-lite": fad_ema_lite,
        "dpd-hier": dpd_hier,
        "smdg-hier": smdg_hier,
        "frc": frc,
        "nwd": nwd,
    }


def remap_for(strategy: str) -> list[dict[str, str]]:
    detect_index = 25 if strategy == "smdg-hier" else 24
    cls_target = "hier_cv3" if strategy == "conditional" else "cv3"
    return [
        {"source": "model.32.cv2.0.", "target": f"model.{detect_index}.cv2.0."},
        {"source": "model.32.cv3.0.", "target": f"model.{detect_index}.{cls_target}.0."},
        {"source": "model.32.dfl.", "target": f"model.{detect_index}.dfl."},
    ]


def main() -> None:
    if not BASE_EXPERIMENT.is_file():
        raise FileNotFoundError(BASE_EXPERIMENT)
    reference_train = read_yaml(BASE_EXPERIMENT)["train"]
    for key, expected in COMMON_TRAIN.items():
        if key == "seed":
            continue
        if reference_train.get(key) != expected:
            raise RuntimeError(f"GeoPollen train contract mismatch for {key}: {reference_train.get(key)!r} != {expected!r}")

    models = build_models()
    experiments = {}
    for strategy, model in models.items():
        model_name = f"fig9-p3only-{strategy}.yaml"
        experiment_name = f"fig9-p3only-{strategy}-seed3407-geopollen"
        experiment_file = f"fig9-p3only-{strategy}-seed3407.yaml"
        write_locked(MODEL_DIR / model_name, model)
        train = deepcopy(COMMON_TRAIN)
        train["name"] = experiment_name
        experiment = {
            "model": f"configs/models/{model_name}",
            "pretrained": "artifacts/pretrained/yolov13n.pt",
            "pretrained_remap": remap_for(strategy),
            "train": train,
        }
        write_locked(EXPERIMENT_DIR / experiment_file, experiment)
        experiments[strategy] = {
            "label": {
                "cfh-aux": "Conditional head + auxiliary loss",
                "conditional": "Conditional hierarchy head",
                "conditional-aux": "Conditional hierarchy + auxiliary",
                "fad-ema": "FAD with EMA teacher",
                "fad-ema-lite": "FAD with lightweight EMA teacher",
                "dpd-hier": "DPD + hierarchy",
                "smdg-hier": "SMDG + hierarchy",
                "frc": "Fertility-rate consistency",
                "nwd": "Normalized Wasserstein distance",
            }[strategy],
            "model": f"configs/models/{model_name}",
            "experiment": f"configs/experiments/{experiment_file}",
            "run_name": experiment_name,
        }

    contract = {
        "schema": "fig9-p3only-optimization-contract-v1",
        "created_at": datetime.now().astimezone().isoformat(),
        "purpose": "Strictly comparable Fig. 9 optimization ablations on the frozen GeoPollen P3-only basis.",
        "environment": {
            "python": "/home/a100/mystudy/enyolov13/.conda/envs/enyolov13/bin/python",
            "source": "/home/a100/mystudy/pollen_insight_a100_controls/yolov13-main",
            "gpu": "NVIDIA A100 80GB PCIe",
        },
        "fixed_factors": COMMON_TRAIN,
        "frozen_inputs": {
            "p3_only_base_model": str(BASE_MODEL),
            "p3_only_base_model_sha256": sha256(BASE_MODEL),
            "data_yaml": str(ROOT / "configs" / "data" / "pollen-fold0.yaml"),
            "train_split_sha256": sha256(ROOT / "splits" / "fold_0" / "train.txt"),
            "val_split_sha256": sha256(ROOT / "splits" / "fold_0" / "val.txt"),
            "pretrained_sha256": sha256(ROOT / "artifacts" / "pretrained" / "yolov13n.pt"),
        },
        "existing_valid_references": {
            "P3-only + hierarchy": str(
                MAIN_ROOT / "runs" / "train" / "scale-p3-only-hier-fold0-seed3407-a100-final" / "weights" / "best.pt"
            ),
            "P3-only + FAD": str(
                MAIN_ROOT
                / "runs"
                / "train"
                / "challenge-p3-only-fad-fold0-seed3407-a100-final"
                / "weights"
                / "best.pt"
            ),
        },
        "formal_training_queue": experiments,
        "excluded_from_fig9_optimization_panel": [
            "P2/P3/P4 (800 px)",
            "P2/P3/P4 (960 px)",
            "P3/P4 + hierarchy",
            "P3/P4 FAD branch",
            "native YOLOv13n",
        ],
        "analysis_policy": "Do not mix legacy P3/P4 or seed-42 results into the new Fig. 9 comparison.",
    }
    write_locked(CONTRACT, contract, as_json=True)
    print(json.dumps({"status": "PREPARED", "contract": str(CONTRACT), "experiments": len(experiments)}, indent=2))


if __name__ == "__main__":
    main()
