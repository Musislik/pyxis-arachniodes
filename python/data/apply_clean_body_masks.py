"""Combine 04_sanitized images with cleaned body masks into a self-contained 06_final dataset."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import os
import re
import shutil
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_DIGIT_RE = re.compile(r"(\d+)")


def _natural_sort_key(text: str) -> list[int | str]:
    return [int(p) if p.isdigit() else p.lower() for p in _DIGIT_RE.split(text) if p]


def _clear_dir(directory: Path) -> None:
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)


def _apply_mask_pil(img_path: Path, mask_path: Path, out_path: Path) -> tuple[int, int]:
    """Zero out pixels outside binary mask_path and save PNG to out_path; return (width, height)."""
    with Image.open(img_path) as im_raw, Image.open(mask_path) as m_raw:
        img = im_raw.convert("RGB")
        mask = m_raw.convert("L")
        if mask.size != img.size:
            mask = mask.resize(img.size, Image.Resampling.NEAREST)
        binary_mask = mask.point(lambda v: 255 if v > 0 else 0, mode="L")
        black = Image.new("RGB", img.size, (0, 0, 0))
        masked = Image.composite(img, black, binary_mask)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        masked.save(out_path, format="PNG", compress_level=1)
        return img.size


def _process_one(job: tuple[Path, Path, Path, Path, Path, Path, Path]) -> None:
    """Worker: apply body mask to sanitized & unmasked images and copy body/tag masks."""
    img_path, mask_path, dst_img, dst_bm, src_tm, dst_tm, src_un, dst_un = (
        job[0],
        job[1],
        job[2],
        job[3],
        job[4],
        job[5],
        job[6],
        job[7],
    )
    _apply_mask_pil(img_path, mask_path, dst_img)
    dst_bm.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(mask_path, dst_bm)
    if src_tm.is_file():
        dst_tm.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_tm, dst_tm)
    if src_un.is_file():
        _apply_mask_pil(src_un, mask_path, dst_un)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply cleaned body masks (05_clean_masks_auto) to 04_sanitized images into 06_final."
    )
    parser.add_argument(
        "--sanitized-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "04_sanitized" / "sanitized",
    )
    parser.add_argument(
        "--sanitized-manifest",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "04_sanitized" / "manifest.csv",
    )
    parser.add_argument(
        "--tag-masks-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "04_sanitized" / "reviewed_masks",
    )
    parser.add_argument(
        "--unmasked-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "02_dedup" / "cropped",
    )
    parser.add_argument(
        "--body-masks-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "05_clean_masks_auto" / "body_masks",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "06_final",
    )
    args = parser.parse_args()

    if not args.sanitized_dir.is_dir():
        raise FileNotFoundError(f"Sanitized directory not found: {args.sanitized_dir}")
    if not args.body_masks_dir.is_dir():
        raise FileNotFoundError(f"Body masks directory not found: {args.body_masks_dir}")

    # Load manifest metadata keyed by (identity, filename) if present.
    manifest_meta: dict[tuple[str, str], dict[str, str]] = {}
    manifest_fields: list[str] = ["identity", "filename", "num_bboxes", "masked_area_ratio", "bboxes_json"]
    if args.sanitized_manifest.is_file():
        with args.sanitized_manifest.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames:
                manifest_fields = list(reader.fieldnames)
            for row in reader:
                manifest_meta[(row["identity"], row["filename"])] = row

    images_out = args.out_dir / "images"
    unmasked_out = args.out_dir / "unmasked"
    body_masks_out = args.out_dir / "body_masks"
    tag_masks_out = args.out_dir / "tag_masks"
    for d in (images_out, unmasked_out, body_masks_out, tag_masks_out):
        _clear_dir(d)

    kept_rows: list[dict[str, str]] = []
    skipped: list[tuple[str, str]] = []
    jobs: list[tuple[Path, Path, Path, Path, Path, Path, Path, Path]] = []

    identities = sorted(
        (d.name for d in args.sanitized_dir.iterdir() if d.is_dir() and not d.name.startswith(".")),
        key=_natural_sort_key,
    )

    for ident in identities:
        id_dir = args.sanitized_dir / ident
        img_files = sorted(
            (p for p in id_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
            key=lambda p: _natural_sort_key(p.name),
        )
        for img_path in img_files:
            stem = img_path.stem
            mask_path = args.body_masks_dir / ident / f"{stem}.png"
            if not mask_path.is_file():
                skipped.append((ident, img_path.name))
                continue

            jobs.append(
                (
                    img_path,
                    mask_path,
                    images_out / ident / f"{stem}.png",
                    body_masks_out / ident / f"{stem}.png",
                    args.tag_masks_dir / ident / f"{stem}.png",
                    tag_masks_out / ident / f"{stem}.png",
                    args.unmasked_dir / ident / img_path.name,
                    unmasked_out / ident / f"{stem}.png",
                )
            )

            row = manifest_meta.get(
                (ident, img_path.name),
                {
                    "identity": ident,
                    "filename": img_path.name,
                    "num_bboxes": "0",
                    "masked_area_ratio": "0.0000",
                    "bboxes_json": "[]",
                },
            )
            kept_rows.append(row)

    workers = max(1, min(8, os.cpu_count() or 4))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_process_one, jobs))

    manifest_out = args.out_dir / "manifest.csv"
    with manifest_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerows(kept_rows)

    skipped_out = args.out_dir / "skipped_missing_mask.csv"
    with skipped_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["identity", "filename"])
        writer.writeheader()
        for ident, fname in skipped:
            writer.writerow({"identity": ident, "filename": fname})

    print(f"Transferred: {len(kept_rows)} images across {len({r['identity'] for r in kept_rows})} identities -> {args.out_dir}")
    print(f"Skipped (missing body mask): {len(skipped)}")
    for ident, fname in skipped:
        print(f"  - {ident}/{fname}")


if __name__ == "__main__":
    main()
