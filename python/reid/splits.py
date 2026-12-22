"""Dataset discovery, manual gallery/query session splits, and 5-fold open-set CV."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_DIGIT_RE = re.compile(r"(\d+)")


def natural_sort_key(path: Path | str) -> list[int | str]:
    """Natural sort key splitting on digit runs (e.g., img_2 < img_10)."""
    text = path.as_posix().lower() if isinstance(path, Path) else str(path).lower()
    return [int(part) if part.isdigit() else part for part in _DIGIT_RE.split(text) if part]


@dataclass(frozen=True)
class SessionSplitRule:
    """Manual gallery/query boundary parsed from docs/reid-gallery-query-splits.md."""

    identity: str
    expected_count: int
    midpoint_frame: str
    first_query_frame: str | None
    notes: str = ""

    @property
    def boundary_frame(self) -> str:
        """Return manual First Query Frame, falling back to midpoint if blank/auto."""
        if self.first_query_frame and self.first_query_frame.lower() != "auto":
            return self.first_query_frame
        return self.midpoint_frame


@dataclass(frozen=True)
class SampleRecord:
    """Single image entry with optional paired training assets."""

    identity: str
    filename: str
    image_path: Path
    unmasked_path: Path | None = None
    body_mask_path: Path | None = None
    tag_mask_path: Path | None = None


def list_identity_images(root_dir: Path) -> dict[str, list[Path]]:
    """Return {identity: sorted_image_paths} from a directory of per-identity subfolders."""
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Identity image directory not found: {root_dir}")

    identities: dict[str, list[Path]] = {}
    for sub in sorted(root_dir.iterdir(), key=natural_sort_key):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        imgs = sorted(
            (p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
            key=natural_sort_key,
        )
        if imgs:
            identities[sub.name] = imgs
    return identities


def load_soptom_records(final_dir: Path) -> dict[str, list[SampleRecord]]:
    """Load sanitized SOPTOM records paired with unmasked images, body masks, and tag masks."""
    images_root = final_dir / "images"
    unmasked_root = final_dir / "unmasked"
    body_root = final_dir / "body_masks"
    tag_root = final_dir / "tag_masks"

    grouped: dict[str, list[SampleRecord]] = {}
    for identity, paths in list_identity_images(images_root).items():
        records: list[SampleRecord] = []
        for img_path in paths:
            unmasked = unmasked_root / identity / img_path.name
            body = body_root / identity / img_path.name
            tag = tag_root / identity / img_path.name
            records.append(
                SampleRecord(
                    identity=identity,
                    filename=img_path.name,
                    image_path=img_path,
                    unmasked_path=unmasked if unmasked.is_file() else None,
                    body_mask_path=body if body.is_file() else None,
                    tag_mask_path=tag if tag.is_file() else None,
                )
            )
        grouped[identity] = records
    return grouped


def load_flat_identity_records(image_dir: Path, identity: str) -> list[SampleRecord]:
    """Load all images from a flat directory under a single identity label (e.g., tortoise_A)."""
    if not image_dir.is_dir():
        return []
    paths = sorted(
        (p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=natural_sort_key,
    )
    return [
        SampleRecord(identity=identity, filename=p.name, image_path=p)
        for p in paths
    ]


def parse_session_splits_md(splits_doc: Path) -> dict[str, SessionSplitRule]:
    """Parse manual session split tables from docs/reid-gallery-query-splits.md."""
    if not splits_doc.is_file():
        raise FileNotFoundError(f"Splits markdown not found: {splits_doc}")

    rules: dict[str, SessionSplitRule] = {}
    for raw_line in splits_doc.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip().strip("`") for c in line.strip("|").split("|")]
        if len(cells) < 6:
            continue
        ident = cells[0]
        if not ident or ident.lower() == "identity" or set(ident) <= {":", "-", " "}:
            continue
        try:
            count = int(cells[1])
        except ValueError:
            continue
        midpoint = cells[4]
        first_query = cells[5] or None
        notes = cells[6] if len(cells) > 6 else ""
        rules[ident] = SessionSplitRule(
            identity=ident,
            expected_count=count,
            midpoint_frame=midpoint,
            first_query_frame=first_query,
            notes=notes,
        )
    return rules


def split_identity_sections(
    records: list[SampleRecord],
    rule: SessionSplitRule | None = None,
) -> tuple[list[SampleRecord], list[SampleRecord]]:
    """Partition an identity's sorted frames into (section_1, section_2).

    Uses rule.boundary_frame when present in records; otherwise falls back to 50/50 split.
    """
    ordered = sorted(records, key=lambda r: natural_sort_key(r.filename))
    if len(ordered) < 2:
        raise ValueError(
            f"Identity '{ordered[0].identity if ordered else '?'}' needs >=2 frames to split."
        )

    split_idx: int | None = None
    if rule is not None:
        target = rule.boundary_frame
        for idx, rec in enumerate(ordered):
            if rec.filename == target:
                split_idx = idx
                break

    if split_idx is None or split_idx <= 0 or split_idx >= len(ordered):
        split_idx = len(ordered) // 2

    return ordered[:split_idx], ordered[split_idx:]


def make_open_set_folds(
    identities: list[str],
    num_folds: int = 5,
    seed: int = 42,
) -> list[tuple[list[str], list[str]]]:
    """Build deterministic identity-disjoint (train_ids, test_ids) folds."""
    ids = sorted(identities)
    if num_folds < 2 or num_folds > len(ids):
        raise ValueError(f"num_folds={num_folds} invalid for {len(ids)} identities.")

    rng = random.Random(seed)
    shuffled = list(ids)
    rng.shuffle(shuffled)

    # Distribute remainder across the first folds (e.g., 21 ids -> 5, 4, 4, 4, 4).
    buckets: list[list[str]] = [[] for _ in range(num_folds)]
    for idx, ident in enumerate(shuffled):
        buckets[idx % num_folds].append(ident)

    folds: list[tuple[list[str], list[str]]] = []
    for f in range(num_folds):
        test_ids = sorted(buckets[f])
        test_set = set(test_ids)
        train_ids = sorted(i for i in ids if i not in test_set)
        folds.append((train_ids, test_ids))
    return folds
