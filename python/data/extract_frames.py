"""Extract representative video frames with adaptive sampling rates for motion vs. static segments."""

from __future__ import annotations

import argparse
import bisect
import csv
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class SelectedFrame:
    """Metadata for a single exported video frame."""

    frame_index: int
    pts_sec: float
    segment: str
    target_fps: float
    filename: str


def probe_packet_timestamps(video_path: Path) -> list[float]:
    """Return sorted presentation timestamps (seconds) for all video frames using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "packet=pts_time",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    timestamps = sorted(float(line.strip()) for line in proc.stdout.splitlines() if line.strip())
    if not timestamps:
        raise RuntimeError(f"No video timestamps found in {video_path}")
    return timestamps


def nearest_frame_index(timestamps: list[float], target_sec: float) -> int:
    """Find the index of the frame whose PTS is closest to target_sec."""
    pos = bisect.bisect_left(timestamps, target_sec)
    if pos == 0:
        return 0
    if pos == len(timestamps):
        return len(timestamps) - 1
    before = pos - 1
    return pos if (timestamps[pos] - target_sec) < (target_sec - timestamps[before]) else before


def build_sampling_plan(
    timestamps: list[float],
    motion_start: float,
    motion_end: float,
    motion_fps: float,
    static_fps: float,
    prefix: str,
) -> list[SelectedFrame]:
    """Select unique native frames across pre-motion, motion, and post-motion segments."""
    if motion_start < 0 or motion_end <= motion_start:
        raise ValueError("Invalid motion window: require 0 <= motion_start < motion_end")
    if motion_fps <= 0 or static_fps <= 0:
        raise ValueError("Sampling frequencies must be positive")

    duration = timestamps[-1]
    static_step = 1.0 / static_fps
    motion_step = 1.0 / motion_fps

    targets: list[tuple[float, str, float]] = []

    t = timestamps[0]
    while t < motion_start - 1e-6:
        targets.append((t, "pre_motion", static_fps))
        t += static_step

    t = motion_start
    while t <= motion_end + 1e-6 and t <= duration + 1e-6:
        targets.append((t, "motion", motion_fps))
        t += motion_step

    # Resume static sampling cleanly on the next grid step after motion_end.
    next_static = motion_end + static_step
    t = next_static
    while t <= duration + 1e-6:
        targets.append((t, "post_motion", static_fps))
        t += static_step

    seen_indices: set[int] = set()
    plan: list[SelectedFrame] = []
    for target_sec, segment, fps in targets:
        idx = nearest_frame_index(timestamps, target_sec)
        if idx in seen_indices:
            continue
        seen_indices.add(idx)
        pts = timestamps[idx]
        filename = f"{prefix}_f{idx:04d}_t{pts:06.2f}s.jpg"
        plan.append(
            SelectedFrame(
                frame_index=idx,
                pts_sec=pts,
                segment=segment,
                target_fps=fps,
                filename=filename,
            )
        )

    plan.sort(key=lambda item: item.frame_index)
    return plan


def export_frames(video_path: Path, out_dir: Path, plan: list[SelectedFrame], quality: int) -> None:
    """Decode and save all planned native frames via batched ffmpeg select filters, plus manifest.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for existing in out_dir.glob("*.jpg"):
        existing.unlink()

    batch_size = 35
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for batch_idx in range(0, len(plan), batch_size):
            batch = plan[batch_idx : batch_idx + batch_size]
            select_expr = "+".join(rf"eq(n\,{item.frame_index})" for item in batch)
            tmp_pattern = str(tmp_dir / f"b{batch_idx:04d}_%06d.jpg")
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-vf",
                f"select={select_expr}",
                "-fps_mode",
                "passthrough",
                "-frames:v",
                str(len(batch)),
                "-q:v",
                str(quality),
                tmp_pattern,
            ]
            subprocess.run(cmd, check=True)

            extracted = sorted(tmp_dir.glob(f"b{batch_idx:04d}_*.jpg"))
            if len(extracted) != len(batch):
                raise RuntimeError(
                    f"Batch {batch_idx}: expected {len(batch)} extracted frames, got {len(extracted)}"
                )

            for src_path, item in zip(extracted, batch, strict=True):
                src_path.replace(out_dir / item.filename)

    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["filename", "frame_index", "pts_sec", "segment", "target_fps"])
        for item in plan:
            writer.writerow(
                [item.filename, item.frame_index, f"{item.pts_sec:.3f}", item.segment, item.target_fps]
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export frames from enclosure video with higher FPS during motion."
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=REPO_ROOT / "photo" / "videos" / "hiv00057_opraveno.mp4",
        help="Input video path.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "enclosure" / "hiv00057_frames",
        help="Directory to write exported JPG frames and manifest.csv.",
    )
    parser.add_argument("--motion-start", type=float, default=70.0, help="Motion window start (sec).")
    parser.add_argument("--motion-end", type=float, default=150.0, help="Motion window end (sec).")
    parser.add_argument("--motion-fps", type=float, default=1.0, help="Sampling rate in motion window.")
    parser.add_argument("--static-fps", type=float, default=0.1, help="Sampling rate outside motion.")
    parser.add_argument("--prefix", type=str, default="v57", help="Output filename prefix.")
    parser.add_argument("--quality", type=int, default=2, help="FFmpeg JPEG quality (2 = high).")
    args = parser.parse_args()

    timestamps = probe_packet_timestamps(args.video)
    plan = build_sampling_plan(
        timestamps=timestamps,
        motion_start=args.motion_start,
        motion_end=args.motion_end,
        motion_fps=args.motion_fps,
        static_fps=args.static_fps,
        prefix=args.prefix,
    )
    export_frames(args.video, args.out_dir, plan, quality=args.quality)

    counts: dict[str, int] = {}
    for item in plan:
        counts[item.segment] = counts.get(item.segment, 0) + 1

    print(
        f"Exported {len(plan)} frames from {args.video.name} "
        f"(total native frames: {len(timestamps)}, duration: {timestamps[-1]:.2f}s) -> {args.out_dir}"
    )
    for seg in ("pre_motion", "motion", "post_motion"):
        print(f"  {seg}: {counts.get(seg, 0)} frames")


if __name__ == "__main__":
    main()
