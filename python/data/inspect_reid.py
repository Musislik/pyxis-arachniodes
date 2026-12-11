"""Inspect raw Re-ID and gallery image datasets and render preview contact sheets."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

try:
    from _reid_utils import (
        REPO_ROOT,
        discover_identities,
        read_exif_timestamp,
        render_contact_sheet,
        select_evenly_spaced,
    )
except ImportError:
    from python.data._reid_utils import (
        REPO_ROOT,
        discover_identities,
        read_exif_timestamp,
        render_contact_sheet,
        select_evenly_spaced,
    )


def _read_image_size(image_path: Path) -> str:
    """Read (width, height) lazily via PIL header without decoding pixel data."""
    try:
        with Image.open(image_path) as img:
            w, h = img.size
        return f"{w}x{h}"
    except Exception:
        return "unreadable"


def inspect_source(
    source_name: str,
    root_dir: Path,
    samples_per_id: int,
    tile_size: int,
) -> tuple[list[dict[str, str | int]], np.ndarray | None]:
    """Collect per-identity metadata and build a contact sheet for one dataset root."""
    identities = discover_identities(root_dir)
    if not identities:
        return [], None

    rows: list[dict[str, str | int]] = []
    tiles: list[tuple[np.ndarray, str]] = []

    for identity, paths in identities.items():
        extensions = sorted({p.suffix.lower() for p in paths})
        resolutions: set[str] = set()
        exif_timestamps: list[str] = []

        for path in paths:
            resolutions.add(_read_image_size(path))
            ts = read_exif_timestamp(path)
            if ts is not None:
                exif_timestamps.append(ts)

        exif_sorted = sorted(exif_timestamps)
        first_exif = exif_sorted[0] if exif_sorted else ""
        last_exif = exif_sorted[-1] if exif_sorted else ""

        rows.append(
            {
                "source": source_name,
                "identity": identity,
                "num_images": len(paths),
                "extensions": ";".join(extensions),
                "resolutions": ";".join(sorted(resolutions)),
                "exif_count": len(exif_timestamps),
                "first_exif": first_exif,
                "last_exif": last_exif,
                "sample_path": str(paths[0]),
            }
        )

        chosen = select_evenly_spaced(paths, samples_per_id)
        for sample_idx, sample_path in enumerate(chosen):
            img = cv2.imread(str(sample_path))
            caption = f"{identity} ({sample_idx + 1}/{len(chosen)}) {sample_path.stem}"
            tiles.append((img, caption))

    cols = max(1, min(samples_per_id * 2, 6)) if samples_per_id > 0 else 5
    sheet = render_contact_sheet(tiles, cols=cols, tile_size=(tile_size, tile_size))
    return rows, sheet


def print_summary_table(rows: list[dict[str, str | int]]) -> None:
    """Print a compact summary table to stdout."""
    header = (
        f"{'Source':<10} {'Identity':<20} {'Count':>6} {'EXIF':>6} "
        f"{'Exts':<12} {'Resolutions'}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{str(row['source']):<10} "
            f"{str(row['identity']):<20} "
            f"{int(row['num_images']):>6} "
            f"{int(row['exif_count']):>6} "
            f"{str(row['extensions']):<12} "
            f"{row['resolutions']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect raw Re-ID and gallery datasets and render contact sheets."
    )
    parser.add_argument(
        "--reid-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id",
        help="Path to raw SOPTOM Re-ID dataset root.",
    )
    parser.add_argument(
        "--gallery-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "gallery",
        help="Optional path to enclosure reference gallery root.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "00_inspect",
        help="Output directory for summary.csv and contact sheets.",
    )
    parser.add_argument(
        "--samples-per-id",
        type=int,
        default=3,
        help="Number of evenly spaced sample thumbnails per identity.",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=256,
        help="Square thumbnail size in pixels for contact sheets.",
    )
    args = parser.parse_args()

    if not args.reid_dir.is_dir():
        raise FileNotFoundError(f"Re-ID directory not found: {args.reid_dir}")

    all_rows: list[dict[str, str | int]] = []
    reid_rows, reid_sheet = inspect_source(
        source_name="re-id",
        root_dir=args.reid_dir,
        samples_per_id=args.samples_per_id,
        tile_size=args.tile_size,
    )
    if not reid_rows:
        raise RuntimeError(f"No images discovered under Re-ID directory: {args.reid_dir}")
    all_rows.extend(reid_rows)

    gallery_sheet: np.ndarray | None = None
    if args.gallery_dir.is_dir():
        gal_rows, gallery_sheet = inspect_source(
            source_name="gallery",
            root_dir=args.gallery_dir,
            samples_per_id=args.samples_per_id,
            tile_size=args.tile_size,
        )
        if gal_rows:
            all_rows.extend(gal_rows)
        else:
            print(f"Note: gallery directory exists but contains no images: {args.gallery_dir}")
    else:
        print(f"Note: gallery directory not found (skipping): {args.gallery_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary.csv"
    fieldnames = [
        "source",
        "identity",
        "num_images",
        "extensions",
        "resolutions",
        "exif_count",
        "first_exif",
        "last_exif",
        "sample_path",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    if reid_sheet is not None:
        reid_sheet_path = args.out_dir / "contact_sheet_reid.jpg"
        cv2.imwrite(str(reid_sheet_path), reid_sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"Saved Re-ID contact sheet -> {reid_sheet_path}")

    if gallery_sheet is not None:
        gal_sheet_path = args.out_dir / "contact_sheet_gallery.jpg"
        cv2.imwrite(str(gal_sheet_path), gallery_sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"Saved gallery contact sheet -> {gal_sheet_path}")

    print_summary_table(all_rows)
    print(f"\nSaved inspection summary ({len(all_rows)} identities) -> {summary_path}")


if __name__ == "__main__":
    main()
