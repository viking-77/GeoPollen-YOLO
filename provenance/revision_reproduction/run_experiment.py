"""Recreate a revision run using the published configs and a local dataset copy."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml


REPO = Path(__file__).resolve().parents[2]
PROV = REPO / "provenance"
LOSS = PROV / "fad_component_loss_off"
LABEL = PROV / "p3_label_scheme_control"
PAIRED = PROV / "paired_seed_repeatability"
LOSS_ARMS = ("full-fad", "no-hierarchy-loss", "no-aux-supervision-loss", "no-distillation-loss")
LABEL_ARMS = ("p3_binary_plain", "p3_four_plain")
ENTRY = """
import pathlib,sys
if sys.argv.pop(1)=='preseed':
    from ultralytics.utils.torch_utils import init_seeds
    init_seeds(int(sys.argv[1]), deterministic=True)
sys.argv.pop(1)
source=pathlib.Path(sys.argv.pop(1))
del sys.argv[0]
entry=pathlib.Path(sys.argv[0])
sys.path.insert(0,str(entry.parent))
exec(compile(source.read_bytes(),str(entry),'exec'),
     {'__name__':'__main__','__file__':str(entry)})
"""


def save_yaml(path, value):
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def stage_data(out, binary):
    target = out / "dataset"
    (target / "images").mkdir(parents=True)
    (target / "labels").mkdir()
    used = set()
    for part, expected in [("train", 80), ("val", 20)]:
        source_list = REPO / "splits" / "fold_0" / (part + ".txt")
        items = []
        for line in source_list.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            img = Path(line.strip())
            if not img.is_absolute():
                img = (source_list.parent / img).resolve()
            assert img.is_file() and img.name not in used, img
            used.add(img.name)
            label = img.parent.parent / "labels" / (img.stem + ".txt")
            staged_img = target / "images" / img.name
            staged_label = target / "labels" / label.name
            shutil.copyfile(img, staged_img)
            if binary:
                rows = []
                for line in label.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        category, box = line.split(maxsplit=1)
                        assert category in {"0", "1", "2", "3"} and len(box.split()) == 4
                        rows.append(f"{int(category != '0')} {box}\n")
                staged_label.write_text("".join(rows), encoding="utf-8")
            else:
                shutil.copyfile(label, staged_label)
            items.append(staged_img.as_posix() + "\n")
        assert len(items) == expected
        (target / (part + ".txt")).write_text("".join(items), encoding="utf-8")
    data_yaml = target / "data.yaml"
    names = ["fertile", "sterile"] if binary else ["fertile", "typical", "stain", "circle"]
    save_yaml(data_yaml, dict(path=target.as_posix(), train="train.txt", val="val.txt", names=names))
    return data_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("label-scheme", "loss-off", "paired-seed"))
    parser.add_argument("arm")
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    parser.add_argument("--seed", type=int, help="Required only for paired-seed")
    parser.add_argument("--device", default="0")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    study, arm = args.study, args.arm
    out = args.output.resolve()
    seed = 3407
    if study == "paired-seed":
        assert arm in {"hierarchy-only", "full-fad"}
        with (PAIRED / "paired_seed_metrics.csv").open(newline="", encoding="utf-8-sig") as f:
            seeds = {int(row["seed"]) for row in csv.DictReader(f)}
        assert args.seed in seeds
        seed = args.seed
        template = PAIRED / "configs" / (arm + ".yaml")
    else:
        allowed = LOSS_ARMS if study == "loss-off" else LABEL_ARMS
        assert arm in allowed and args.seed is None
        template = (LOSS if study == "loss-off" else LABEL) / "configs" / (arm + ".yaml")
    out.mkdir(parents=True, exist_ok=False)
    data = stage_data(out, arm == "p3_binary_plain")
    config = yaml.safe_load(template.read_text(encoding="utf-8"))
    config["train"].update(data=str(data), project=str(out / "runs"), name=arm, seed=seed)
    config_path = out / "train.yaml"
    save_yaml(config_path, config)
    if args.prepare_only:
        print(config_path)
        return
    env = os.environ.copy()
    env.update(PYTHONPATH=str(REPO / "yolov13-main"), PYTHONHASHSEED="0",
               YOLO_CONFIG_DIR=str(out / "ultralytics"), MPLCONFIGDIR=str(out / "mpl"),
               NO_ALBUMENTATIONS_UPDATE="1")
    scripts = REPO / "scripts"
    original = PROV / "a100-original" / "scripts"

    def run(filename, *options, preseed=False):
        proc = [sys.executable, "-u", "-c", ENTRY, "preseed" if preseed else "ordinary",
                str(seed), str(original / filename), str(scripts / filename)]
        subprocess.run(proc + list(map(str, options)), cwd=REPO, env=env, check=True)

    run("train.py", "--config", config_path, "--device", args.device,
        preseed=(study == "loss-off"))
    weights = out / "runs" / arm / "weights" / "best.pt"
    assert weights.is_file()
    if study == "loss-off" or (study == "paired-seed" and arm == "full-fad"):
        clean = weights.with_name("best-clean.pt")
        run("strip_fertility_aux.py", "--weights", weights, "--clean-model",
            REPO / "configs/models/yolov13n-p3-only-hier.yaml", "--output", clean)
        weights = clean
    run("evaluate_application.py", "--weights", weights, "--data", data, "--split", "val",
        "--imgsz", 960, "--threshold", "auto", "--iou", .70, "--agnostic-nms",
        "--match-iou", .50, "--max-det", 1000, "--device", args.device, "--output", out / "evaluation")


if __name__ == "__main__":
    main()
