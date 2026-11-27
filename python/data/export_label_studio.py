"""Export bounding-box annotations from Label Studio SQLite DB into YOLO .txt format."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UUID_PREFIX_RE = re.compile(r"^[0-9a-f]{8}-")


def export_project(
    db_path: Path,
    project_id: int,
    images_dir: Path,
    class_names: list[str],
) -> tuple[int, int]:
    """Export non-cancelled annotations from a Label Studio project to YOLO .txt files."""
    if not db_path.is_file():
        raise FileNotFoundError(f"Label Studio database not found: {db_path}")

    labels_dir = images_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    for existing in labels_dir.glob("*.txt"):
        existing.unlink()

    class_to_id = {name: idx for idx, name in enumerate(class_names)}

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT t.id AS task_id, t.data, a.id AS ann_id, a.result, a.updated_at
            FROM task t
            JOIN task_completion a ON a.task_id = t.id
            WHERE t.project_id = ? AND a.was_cancelled = 0
            ORDER BY t.id, a.id DESC
            """,
            (project_id,),
        ).fetchall()
    finally:
        conn.close()

    # Keep the latest annotation per task_id if multiple exist.
    seen_tasks: set[int] = set()
    exported_tasks = 0
    total_boxes = 0
    ls_backup: list[dict] = []

    for row in rows:
        task_id = int(row["task_id"])
        if task_id in seen_tasks:
            continue
        seen_tasks.add(task_id)

        task_data = json.loads(row["data"])
        raw_name = Path(task_data["image"]).name
        image_name = UUID_PREFIX_RE.sub("", raw_name)
        image_path = images_dir / image_name
        if not image_path.is_file():
            raise FileNotFoundError(f"Image for task {task_id} not found at {image_path}")

        regions = json.loads(row["result"]) if row["result"] else []
        yolo_lines: list[str] = []
        for region in regions:
            if region.get("type") != "rectanglelabels":
                continue
            val = region["value"]
            labels = val.get("rectanglelabels") or []
            if not labels:
                continue
            cls_name = labels[0]
            if cls_name not in class_to_id:
                raise ValueError(f"Unknown label {cls_name!r} in task {task_id}")
            cls_id = class_to_id[cls_name]

            # Label Studio stores x, y, width, height as top-left percentages in [0, 100].
            w_norm = max(0.0, min(1.0, float(val["width"]) / 100.0))
            h_norm = max(0.0, min(1.0, float(val["height"]) / 100.0))
            xc_norm = max(0.0, min(1.0, float(val["x"]) / 100.0 + w_norm / 2.0))
            yc_norm = max(0.0, min(1.0, float(val["y"]) / 100.0 + h_norm / 2.0))
            yolo_lines.append(f"{cls_id} {xc_norm:.6f} {yc_norm:.6f} {w_norm:.6f} {h_norm:.6f}")

        label_path = labels_dir / f"{image_path.stem}.txt"
        label_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

        exported_tasks += 1
        total_boxes += len(yolo_lines)
        ls_backup.append(
            {
                "task_id": task_id,
                "image": image_name,
                "updated_at": row["updated_at"],
                "annotations": regions,
            }
        )

    (images_dir / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")
    (images_dir / "annotations_ls.json").write_text(
        json.dumps(ls_backup, indent=2), encoding="utf-8"
    )
    return exported_tasks, total_boxes


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Label Studio project to YOLO labels.")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path.home() / ".local" / "share" / "label-studio" / "label_studio.sqlite3",
        help="Path to Label Studio SQLite database.",
    )
    parser.add_argument("--project-id", type=int, default=1, help="Label Studio project ID.")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "enclosure" / "hiv00057_frames",
        help="Directory containing the exported video frames.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=["tortoise"],
        help="Ordered class names matching Label Studio labels.",
    )
    args = parser.parse_args()

    tasks, boxes = export_project(
        db_path=args.db,
        project_id=args.project_id,
        images_dir=args.images_dir,
        class_names=args.classes,
    )
    print(f"Exported {tasks} label files ({boxes} boxes) -> {args.images_dir / 'labels'}")


if __name__ == "__main__":
    main()
