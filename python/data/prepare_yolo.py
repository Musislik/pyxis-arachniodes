"""Prepare ROI-cropped YOLO train/val dataset from annotated Video 1 frames."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_yolo_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Read normalized YOLO boxes (cls, xc, yc, w, h) from a .txt file."""
    if not label_path.is_file():
        return []
    boxes: list[tuple[int, float, float, float, float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        cls_id = int(parts[0])
        xc, yc, w, h = (float(v) for v in parts[1:5])
        boxes.append((cls_id, xc, yc, w, h))
    return boxes


def crop_boxes_to_roi(
    boxes: list[tuple[int, float, float, float, float]],
    src_w: int,
    src_h: int,
    roi_x: int,
    roi_y: int,
    roi_w: int,
    roi_h: int,
) -> list[tuple[int, float, float, float, float]]:
    """Convert normalized full-frame boxes into normalized ROI-cropped coordinates."""
    cropped: list[tuple[int, float, float, float, float]] = []
    for cls_id, xc, yc, bw, bh in boxes:
        x1 = (xc - bw / 2.0) * src_w - roi_x
        y1 = (yc - bh / 2.0) * src_h - roi_y
        x2 = (xc + bw / 2.0) * src_w - roi_x
        y2 = (yc + bh / 2.0) * src_h - roi_y

        if x1 < 0 or y1 < 0 or x2 > roi_w or y2 > roi_h:
            raise ValueError(
                f"Box [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}] falls outside ROI {roi_w}x{roi_h}"
            )

        new_w = (x2 - x1) / roi_w
        new_h = (y2 - y1) / roi_h
        new_xc = (x1 + x2) / (2.0 * roi_w)
        new_yc = (y1 + y2) / (2.0 * roi_h)
        cropped.append((cls_id, new_xc, new_yc, new_w, new_h))
    return cropped


def split_manifest(manifest_rows: list[dict[str, str]]) -> tuple[set[str], set[str]]:
    """Create a deterministic stratified temporal train/val split (~80/20)."""
    by_seg: dict[str, list[str]] = {"pre_motion": [], "motion": [], "post_motion": []}
    for row in manifest_rows:
        by_seg.setdefault(row["segment"], []).append(row["filename"])

    val_files: set[str] = set()

    # Hold out 2 frames from pre_motion, 4 evenly spaced from post_motion.
    pre = by_seg.get("pre_motion", [])
    for idx in (2, 5):
        if idx < len(pre):
            val_files.add(pre[idx])

    post = by_seg.get("post_motion", [])
    for idx in (2, 7, 12, 16):
        if idx < len(post):
            val_files.add(post[idx])

    # Hold out 1 contiguous 8-frame block + 8 evenly spaced frames from motion (16/81).
    motion = by_seg.get("motion", [])
    block_start = len(motion) // 2 - 4
    for idx in range(max(0, block_start), min(len(motion), block_start + 8)):
        val_files.add(motion[idx])
    step_candidates = [i for i in range(len(motion)) if motion[i] not in val_files]
    stride = max(1, len(step_candidates) // 8)
    for idx in step_candidates[::stride][:8]:
        val_files.add(motion[idx])

    train_files = {row["filename"] for row in manifest_rows if row["filename"] not in val_files}
    return train_files, val_files


def prepare_dataset(
    source_dir: Path,
    out_dir: Path,
    roi: tuple[int, int, int, int],
    roboflow_dir: Path | None,
    roboflow_sample: int,
    seed: int,
) -> None:
    """Build ROI-cropped YOLO train/valid dataset ready for Ultralytics training."""
    roi_x, roi_y, roi_w, roi_h = roi
    manifest_path = source_dir / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8") as fh:
        manifest_rows = list(csv.DictReader(fh))

    train_files, val_files = split_manifest(manifest_rows)

    for split in ("train", "valid"):
        for sub in ("images", "labels"):
            d = out_dir / split / sub
            d.mkdir(parents=True, exist_ok=True)
            for old in d.iterdir():
                old.unlink()

    counts = {"train": 0, "valid": 0}
    box_counts = {"train": 0, "valid": 0}

    for row in manifest_rows:
        fname = row["filename"]
        split = "valid" if fname in val_files else "train"
        img_path = source_dir / fname
        label_path = source_dir / "labels" / f"{img_path.stem}.txt"

        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        src_h, src_w = img.shape[:2]

        boxes = parse_yolo_labels(label_path)
        cropped_boxes = crop_boxes_to_roi(boxes, src_w, src_h, roi_x, roi_y, roi_w, roi_h)

        crop = img[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w]
        out_img = out_dir / split / "images" / fname
        cv2.imwrite(str(out_img), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])

        out_lbl = out_dir / split / "labels" / f"{img_path.stem}.txt"
        lines = [f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for c, xc, yc, bw, bh in cropped_boxes]
        out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        counts[split] += 1
        box_counts[split] += len(cropped_boxes)

    if roboflow_dir is not None and roboflow_sample > 0:
        rf_imgs = sorted((roboflow_dir / "train" / "images").glob("*.jpg"))
        rng = random.Random(seed)
        chosen = rng.sample(rf_imgs, min(roboflow_sample, len(rf_imgs)))
        for rf_img in chosen:
            rf_lbl = roboflow_dir / "train" / "labels" / f"{rf_img.stem}.txt"
            if not rf_lbl.is_file():
                continue
            dst_img = out_dir / "train" / "images" / f"rf_{rf_img.name}"
            dst_lbl = out_dir / "train" / "labels" / f"rf_{rf_img.stem}.txt"
            dst_img.symlink_to(rf_img.resolve())
            dst_lbl.symlink_to(rf_lbl.resolve())
            counts["train"] += 1

    roi_meta = {
        "source_dir": str(source_dir),
        "roi": {"x": roi_x, "y": roi_y, "width": roi_w, "height": roi_h},
        "splits": {
            "train_images": counts["train"],
            "train_boxes": box_counts["train"],
            "valid_images": counts["valid"],
            "valid_boxes": box_counts["valid"],
        },
    }
    (out_dir / "roi.json").write_text(json.dumps(roi_meta, indent=2), encoding="utf-8")

    print(
        f"Prepared ROI ({roi_w}x{roi_h} @ x={roi_x}, y={roi_y}) dataset -> {out_dir}\n"
        f"  train: {counts['train']} images ({box_counts['train']} enclosure boxes)\n"
        f"  valid: {counts['valid']} images ({box_counts['valid']} enclosure boxes)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare ROI-cropped YOLO dataset for fine-tuning.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "enclosure" / "hiv00057_frames",
        help="Directory with frames, labels/, and manifest.csv.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "enclosure" / "finetune_roi960",
        help="Output YOLO dataset root.",
    )
    parser.add_argument("--roi-x", type=int, default=270, help="ROI top-left X in pixels.")
    parser.add_argument("--roi-y", type=int, default=320, help="ROI top-left Y in pixels.")
    parser.add_argument("--roi-w", type=int, default=960, help="ROI width in pixels.")
    parser.add_argument("--roi-h", type=int, default=540, help="ROI height in pixels.")
    parser.add_argument("--roboflow-sample", type=int, default=0, help="Optional Roboflow train sample.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    prepare_dataset(
        source_dir=args.source_dir,
        out_dir=args.out_dir,
        roi=(args.roi_x, args.roi_y, args.roi_w, args.roi_h),
        roboflow_dir=REPO_ROOT / "photo" / "enclosure",
        roboflow_sample=args.roboflow_sample,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
