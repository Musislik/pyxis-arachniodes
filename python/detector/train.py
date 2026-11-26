"""Train Stage-1 YOLOv8n tortoise detector using settings from configs/detector.yaml."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_resolved_dataset_yaml(dataset_dir: Path, class_names: dict[int, str], out_path: Path) -> Path:
    """Create a dataset YAML with absolute paths so Ultralytics resolves splits reliably."""
    payload = {
        "path": str(dataset_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "names": {int(k): str(v) for k, v in class_names.items()},
    }
    test_dir = dataset_dir / "test" / "images"
    if test_dir.is_dir():
        payload["test"] = "test/images"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-1 YOLOv8n tortoise detector.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "detector.yaml",
        help="Path to detector YAML config.",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_cfg = dict(cfg["train"])

    dataset_dir = REPO_ROOT / cfg["dataset_dir"]
    resolved_data_yaml = build_resolved_dataset_yaml(
        dataset_dir=dataset_dir,
        class_names=cfg["class_names"],
        out_path=REPO_ROOT / "artifacts" / "runs" / "resolved_dataset.yaml",
    )

    weights_dir = REPO_ROOT / "artifacts" / "models"
    weights_dir.mkdir(parents=True, exist_ok=True)
    model_ref = cfg["model"]
    local_weights = weights_dir / Path(model_ref).name
    model_path = local_weights if local_weights.is_file() else model_ref

    project_dir = REPO_ROOT / train_cfg.pop("project", "artifacts/runs")
    run_name = train_cfg.pop("name", "yolov8n_tortoise")

    model = YOLO(str(model_path))
    model.train(
        data=str(resolved_data_yaml),
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        **train_cfg,
    )


if __name__ == "__main__":
    main()
