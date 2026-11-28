"""Render YOLO object detections (bounding box, class name, confidence) into a video."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
from ultralytics import YOLO

# Distinct BGR colors for multi-class visualization.
PALETTE = [
    (46, 204, 113),
    (52, 152, 219),
    (231, 76, 60),
    (241, 196, 15),
    (155, 89, 182),
    (230, 126, 34),
    (26, 188, 156),
]


def parse_arguments():
    parser = argparse.ArgumentParser(description="Render detections of a trained YOLO model into a video.")

    parser.add_argument("-m", "--model", type=str, required=True, help="Path to the trained YOLO model (best.pt).")
    parser.add_argument("-v", "--video", type=str, required=True, help="Path to the input video file.")
    parser.add_argument("-o", "--output", type=str, required=True, help="Path to the output video file.")

    return parser.parse_args()


def draw_detections(frame, result) -> int:
    """Draw bounding boxes, class names, and confidences onto frame in-place. Returns detection count."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return 0

    height, width = frame.shape[:2]
    scale = max(0.5, min(width, height) / 720.0)
    thickness = max(2, int(round(2 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6 * scale
    text_thickness = max(1, int(round(1.5 * scale)))

    names = result.names or {}
    count = 0

    for box in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in box.xyxy[0].tolist())
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        label = f"{names.get(cls_id, str(cls_id))} {conf:.2f}"
        color = PALETTE[cls_id % len(PALETTE)]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)
        pad = max(4, int(round(4 * scale)))
        box_h = text_h + baseline + 2 * pad
        # Place label above the box when space allows, otherwise inside the top of the box.
        bg_y1 = y1 - box_h if y1 - box_h >= 0 else y1
        bg_y2 = bg_y1 + box_h
        bg_x1 = x1
        bg_x2 = min(width, x1 + text_w + 2 * pad)

        cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), color, cv2.FILLED)
        text_y = bg_y1 + pad + text_h
        cv2.putText(
            frame,
            label,
            (bg_x1 + pad, text_y),
            font,
            font_scale,
            (0, 0, 0),
            text_thickness,
            cv2.LINE_AA,
        )
        count += 1

    return count


def render_video(model: YOLO, video_path: str, output_path: str) -> None:
    """Run YOLO detection on every frame of video_path and save annotated frames to output_path."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {video_path}")

    writer: cv2.VideoWriter | None = None
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 30.0

        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fourcc_str = "XVID" if out_file.suffix.lower() == ".avi" else "mp4v"
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = cv2.VideoWriter(str(out_file), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open output video writer for: {output_path}")

        frame_count = 0
        total_detections = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(frame, verbose=False)
            total_detections += draw_detections(frame, results[0])
            writer.write(frame)
            frame_count += 1

        print(
            f"Rendered {frame_count} frames ({width}x{height} @ {fps:.2f} FPS, "
            f"{total_detections} detections) -> {output_path}"
        )
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def main():
    args = parse_arguments()

    model = YOLO(args.model)

    render_video(
        model=model,
        video_path=args.video,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
