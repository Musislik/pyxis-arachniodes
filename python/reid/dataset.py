"""Online-augmented PyTorch Dataset, adaptive occlusion, letterbox, and P x K sampler."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from python.reid.splits import IMAGE_EXTS, SampleRecord, natural_sort_key

# Prevent OpenCV thread pool deadlocks when PyTorch initializes.
cv2.setNumThreads(0)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
NEUTRAL_FILL_RGB = (124, 116, 104)


def letterbox_rgb(
    img_rgb: np.ndarray,
    size: int,
    fill_rgb: tuple[int, int, int] = NEUTRAL_FILL_RGB,
) -> np.ndarray:
    """Pad RGB image to a square canvas (no aspect distortion) and resize to (size, size)."""
    h, w = img_rgb.shape[:2]
    side = max(h, w)
    canvas = np.empty((side, side, 3), dtype=np.uint8)
    canvas[:] = fill_rgb
    ox = (side - w) // 2
    oy = (side - h) // 2
    canvas[oy : oy + h, ox : ox + w] = img_rgb
    if side == size:
        return canvas
    interp = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(canvas, (size, size), interpolation=interp)


def letterbox_mask(mask: np.ndarray, size: int, fill_val: int = 0) -> np.ndarray:
    """Pad single-channel mask to a square canvas (no aspect distortion) and resize to (size, size)."""
    h, w = mask.shape[:2]
    side = max(h, w)
    canvas = np.full((side, side), fill_val, dtype=mask.dtype)
    ox = (side - w) // 2
    oy = (side - h) // 2
    canvas[oy : oy + h, ox : ox + w] = mask
    if side == size:
        return canvas
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_NEAREST)


def downscale_upscale_rgb(img_rgb: np.ndarray, low_px: int | None) -> np.ndarray:
    """Downscale RGB image to (low_px, low_px) with INTER_AREA and upscale back with INTER_LINEAR."""
    if low_px is None or low_px <= 0:
        return img_rgb
    h, w = img_rgb.shape[:2]
    if low_px >= h and low_px >= w:
        return img_rgb
    small = cv2.resize(img_rgb, (low_px, low_px), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def rgb_to_tensor(img_rgb: np.ndarray) -> torch.Tensor:
    """Convert uint8 (H, W, 3) RGB image to ImageNet-normalized float32 (3, H, W) tensor."""
    arr = img_rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def compute_mask_bboxes(
    mask: np.ndarray,
    pad_px: int = 4,
    min_area: int = 16,
) -> list[tuple[int, int, int, int]]:
    """Return padded (x1, y1, x2, y2) bounding boxes for connected mask components."""
    if mask is None or mask.size == 0:
        return []
    h, w = mask.shape[:2]
    binary = (mask > 0).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    bboxes: list[tuple[int, int, int, int]] = []
    for label_idx in range(1, num_labels):
        if int(stats[label_idx, cv2.CC_STAT_AREA]) < min_area:
            continue
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        bw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        x1 = max(0, x - pad_px)
        y1 = max(0, y - pad_px)
        x2 = min(w, x + bw + pad_px)
        y2 = min(h, y + bh + pad_px)
        if x2 > x1 and y2 > y1:
            bboxes.append((x1, y1, x2, y2))
    return bboxes


def _scale_bboxes(
    bboxes: list[tuple[int, int, int, int]],
    sx: float,
    sy: float,
    new_w: int,
    new_h: int,
) -> list[tuple[int, int, int, int]]:
    """Scale (x1, y1, x2, y2) boxes into resized coordinates without losing small marks."""
    scaled: list[tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in bboxes:
        nx1 = max(0, min(new_w - 1, int(math.floor(x1 * sx))))
        ny1 = max(0, min(new_h - 1, int(math.floor(y1 * sy))))
        nx2 = max(nx1 + 1, min(new_w, int(math.ceil(x2 * sx))))
        ny2 = max(ny1 + 1, min(new_h, int(math.ceil(y2 * sy))))
        scaled.append((nx1, ny1, nx2, ny2))
    return scaled


def load_background_pool(bg_pool_dir: Path | None) -> list[np.ndarray]:
    """Load RGB enclosure background patches into RAM for online randomization."""
    if bg_pool_dir is None or not bg_pool_dir.is_dir():
        return []
    paths = sorted(
        (
            p
            for p in bg_pool_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ),
        key=natural_sort_key,
    )
    patches: list[np.ndarray] = []
    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is not None and bgr.size > 0:
            patches.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return patches


def apply_adaptive_occlusion(
    img_rgb: np.ndarray,
    body_mask: np.ndarray,
    real_boxes: list[tuple[int, int, int, int]],
    rng: np.random.Generator,
    max_expand_ratio: float = 0.01,
    max_occ_cap: float = 0.12,
    n_target_min: int = 4,
    n_target_max: int = 12,
    a_target_min: float = 0.04,
    a_target_max: float = 0.12,
    box_area_min: float = 0.005,
    box_area_max: float = 0.030,
    fill_rgb: tuple[int, int, int] = NEUTRAL_FILL_RGB,
) -> np.ndarray:
    """Apply outward-only real tag jitter + area-driven budget-aware RandomErasing.

    Samples an identity-independent target count and occluded carapace area ratio,
    expands real tag boxes strictly outward, and fills both count *and* residual
    area deficits up to max_occ_cap (preventing low-area multi-dot tortoises such
    as 10530413 from remaining separable by total area or max box size).
    """
    h, w = img_rgb.shape[:2]
    body = body_mask > 0
    body_ys, body_xs = np.where(body)
    s_body = max(1, len(body_xs))

    max_extra = int(round(max_expand_ratio * max(h, w)))
    occ = np.zeros((h, w), dtype=bool)
    out = img_rgb.copy()

    # 1. Real tag boxes expanded strictly outward.
    for x1, y1, x2, y2 in real_boxes:
        nx1 = max(0, x1 - int(rng.integers(0, max_extra + 1)))
        ny1 = max(0, y1 - int(rng.integers(0, max_extra + 1)))
        nx2 = min(w, x2 + int(rng.integers(0, max_extra + 1)))
        ny2 = min(h, y2 + int(rng.integers(0, max_extra + 1)))
        out[ny1:ny2, nx1:nx2] = fill_rgb
        occ[ny1:ny2, nx1:nx2] = True

    n0 = len(real_boxes)
    a0 = float((occ & body).sum()) / s_body

    # 2. Sample identity-independent target box count and carapace area ratio.
    n_lo = max(1, int(n_target_min))
    n_hi = max(n_lo, int(n_target_max))
    n_target = int(rng.integers(n_lo, n_hi + 1))

    a_hi = min(float(a_target_max), float(max_occ_cap))
    a_lo = min(float(a_target_min), a_hi)
    a_goal = float(rng.uniform(a_lo, a_hi)) if a_hi > a_lo else a_hi
    delta_n = max(0, n_target - n0)

    # Anti-memorization decoy when real count already meets/exceeds target and headroom exists.
    if delta_n == 0 and a0 <= max_occ_cap - 0.015 and float(rng.random()) < 0.25:
        delta_n = 1
        a_goal = max(a_goal, min(max_occ_cap, a0 + 0.015))

    def _place_box(rem_frac: float) -> bool:
        if rem_frac < 0.002 or len(body_xs) == 0:
            return False
        free_mask = ~occ[body_ys, body_xs]
        if not free_mask.any():
            return False
        free_idx = np.flatnonzero(free_mask)
        pick = int(free_idx[int(rng.integers(0, len(free_idx)))])
        cx, cy = int(body_xs[pick]), int(body_ys[pick])

        target_area = min(float(rng.uniform(box_area_min, box_area_max)), rem_frac) * s_body
        aspect = float(np.exp(rng.uniform(np.log(0.55), np.log(1.80))))
        bw = max(4, int(round(math.sqrt(target_area * aspect))))
        bh = max(4, int(round(math.sqrt(target_area / aspect))))
        x1 = max(0, cx - bw // 2)
        y1 = max(0, cy - bh // 2)
        x2 = min(w, x1 + bw)
        y2 = min(h, y1 + bh)
        out[y1:y2, x1:x2] = fill_rgb
        occ[y1:y2, x1:x2] = True
        return True

    # 3a. Fill count deficit up to residual area budget.
    for _ in range(delta_n):
        a_curr = float((occ & body).sum()) / s_body
        rem = min(a_goal, max_occ_cap) - a_curr
        if not _place_box(rem):
            break

    # 3b. Area-driven top-up: if real dots met n_target but left a substantial area deficit
    # (e.g., 10530413 with many tiny marks), keep adding boxes until area approaches a_goal.
    max_area_topup_boxes = 6
    for _ in range(max_area_topup_boxes):
        a_curr = float((occ & body).sum()) / s_body
        rem = min(a_goal, max_occ_cap) - a_curr
        if rem < 0.004:
            break
        if not _place_box(rem):
            break

    return out


def _apply_background_randomization(
    img_rgb: np.ndarray,
    body_mask: np.ndarray,
    bg_pool: list[np.ndarray],
    rng: np.random.Generator,
    bg_pool_prob: float = 0.50,
    bg_solid_prob: float = 0.25,
) -> np.ndarray:
    """Replace pixels outside body_mask with enclosure crop, neutral/earth fill, or keep black."""
    h, w = img_rgb.shape[:2]
    fg = body_mask > 0
    u = float(rng.random())

    if u < bg_pool_prob and bg_pool:
        patch = bg_pool[int(rng.integers(0, len(bg_pool)))]
        # Random sub-crop of the 256x256 patch (scaled to match target aspect), then resize.
        ph, pw = patch.shape[:2]
        crop_frac = float(rng.uniform(0.55, 1.0))
        ch = max(16, int(round(ph * crop_frac)))
        cw = max(16, int(round(pw * crop_frac)))
        y0 = int(rng.integers(0, ph - ch + 1)) if ph > ch else 0
        x0 = int(rng.integers(0, pw - cw + 1)) if pw > cw else 0
        bg = cv2.resize(patch[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
        # Random 90-degree rotation on background patch only for extra diversity.
        k = int(rng.integers(0, 4))
        if k == 1:
            bg = cv2.rotate(bg, cv2.ROTATE_90_CLOCKWISE)
        elif k == 2:
            bg = cv2.rotate(bg, cv2.ROTATE_180)
        elif k == 3:
            bg = cv2.rotate(bg, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if bg.shape[:2] != (h, w):
            bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    elif u < bg_pool_prob + bg_solid_prob:
        # Neutral / earth-like random color + subtle noise.
        r = int(rng.integers(45, 165))
        g = int(rng.integers(45, 160))
        b = int(rng.integers(35, 130))
        bg = np.empty((h, w, 3), dtype=np.uint8)
        bg[:] = (r, g, b)
        noise = rng.normal(0.0, 6.0, size=(h, w, 3))
        bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    else:
        bg = np.zeros((h, w, 3), dtype=np.uint8)

    out = bg
    out[fg] = img_rgb[fg]
    return out


def _apply_geometry(
    img_rgb: np.ndarray,
    body_mask: np.ndarray,
    rng: np.random.Generator,
    aug_cfg: dict,
    fill_rgb: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply full 0-360° rotation, mild scale/translate jitter, and optional perspective warp.

    Horizontal and vertical flips are strictly forbidden (carapace patterns are asymmetric).
    """
    h, w = img_rgb.shape[:2]
    angle = float(rng.uniform(0.0, 360.0))
    scale_min = float(aug_cfg.get("scale_min", 0.82))
    scale_max = float(aug_cfg.get("scale_max", 1.05))
    scale = float(rng.uniform(scale_min, scale_max))
    tx_frac = float(aug_cfg.get("translate_frac", 0.08))
    tx = float(rng.uniform(-tx_frac, tx_frac)) * w
    ty = float(rng.uniform(-tx_frac, tx_frac)) * h

    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    out = cv2.warpAffine(
        img_rgb,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill_rgb,
    )
    out_mask = cv2.warpAffine(
        body_mask,
        mat,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    if float(rng.random()) < float(aug_cfg.get("perspective_prob", 0.30)):
        dist = float(aug_cfg.get("perspective_distortion", 0.15))
        half_d = dist * 0.5
        src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        jitter = rng.uniform(-half_d, half_d, size=(4, 2)).astype(np.float32)
        jitter[:, 0] *= w
        jitter[:, 1] *= h
        dst = src + jitter
        hmat = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(
            out,
            hmat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=fill_rgb,
        )
        out_mask = cv2.warpPerspective(
            out_mask,
            hmat,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return out, out_mask


def _apply_photometry_and_degradation(
    img_rgb: np.ndarray,
    rng: np.random.Generator,
    aug_cfg: dict,
) -> np.ndarray:
    """Apply ColorJitter (narrow hue), directional shadow gradient, downscale, blur, and JPEG."""
    out = img_rgb
    h, w = out.shape[:2]

    # ColorJitter in float/HSV space (matching brightness/contrast/saturation/hue).
    if float(rng.random()) < float(aug_cfg.get("color_jitter_prob", 0.80)):
        f = out.astype(np.float32)
        b_j = float(aug_cfg.get("brightness", 0.25))
        c_j = float(aug_cfg.get("contrast", 0.35))
        s_j = float(aug_cfg.get("saturation", 0.30))
        h_j = float(aug_cfg.get("hue", 0.04))

        b_factor = float(rng.uniform(max(0.1, 1.0 - b_j), 1.0 + b_j))
        c_factor = float(rng.uniform(max(0.1, 1.0 - c_j), 1.0 + c_j))
        f = f * b_factor
        mean_val = f.mean(axis=(0, 1), keepdims=True)
        f = (f - mean_val) * c_factor + mean_val
        out = np.clip(f, 0, 255).astype(np.uint8)

        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
        s_factor = float(rng.uniform(max(0.1, 1.0 - s_j), 1.0 + s_j))
        # OpenCV hue spans [0, 179]; hue_j=0.04 maps to ~±7.2 degrees/units.
        h_shift = float(rng.uniform(-h_j, h_j)) * 180.0
        hsv[:, :, 0] = (hsv[:, :, 0] + h_shift) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * s_factor, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    # Directional darken-only shadow gradient (mimics partial sun / shelter shadow without clipping highlights).
    if float(rng.random()) < float(aug_cfg.get("shadow_prob", 0.40)):
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys)
        proj = xx * math.cos(theta) + yy * math.sin(theta)
        strength = float(rng.uniform(0.20, 0.55))
        # Map proj from [-1, 1] -> [0, 1] so multiplier stays in [1 - strength, 1.0].
        grad = 1.0 - strength * np.clip(0.5 * (proj + 1.0), 0.0, 1.0)
        out = np.clip(out.astype(np.float32) * grad[:, :, None], 0, 255).astype(np.uint8)

    # Resolution degradation (bridge ~1800px SOPTOM -> 48-128px enclosure detections).
    if float(rng.random()) < float(aug_cfg.get("downscale_prob", 0.50)):
        min_px = int(aug_cfg.get("downscale_min_px", 48))
        max_px = int(aug_cfg.get("downscale_max_px", 128))
        low = int(rng.integers(min_px, max(min_px + 1, max_px + 1)))
        out = downscale_upscale_rgb(out, low)

    # Gaussian blur.
    if float(rng.random()) < float(aug_cfg.get("blur_prob", 0.30)):
        ksize = int(rng.choice([3, 5]))
        sigma = float(rng.uniform(0.3, 1.4))
        out = cv2.GaussianBlur(out, (ksize, ksize), sigmaX=sigma)

    # JPEG compression artifacts.
    if float(rng.random()) < float(aug_cfg.get("jpeg_prob", 0.40)):
        q_min = int(aug_cfg.get("jpeg_quality_min", 40))
        q_max = int(aug_cfg.get("jpeg_quality_max", 90))
        quality = int(rng.integers(q_min, max(q_min + 1, q_max + 1)))
        bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is not None:
                out = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    return out


class _CachedTrainItem:
    """Pre-decoded RGB crop, binary body mask, and scaled real tag boxes."""

    __slots__ = ("img_rgb", "body_mask", "real_boxes")

    def __init__(
        self,
        img_rgb: np.ndarray,
        body_mask: np.ndarray,
        real_boxes: list[tuple[int, int, int, int]],
    ) -> None:
        self.img_rgb = img_rgb
        self.body_mask = body_mask
        self.real_boxes = real_boxes


class TortoiseTrainDataset(Dataset[tuple[torch.Tensor, int]]):
    """Training dataset with online adaptive occlusion, bg randomization, and domain-bridge aug."""

    def __init__(
        self,
        records: list[SampleRecord],
        label_to_idx: dict[str, int],
        img_size: int = 224,
        letterbox_fill_rgb: tuple[int, int, int] = NEUTRAL_FILL_RGB,
        bg_pool: list[np.ndarray] | None = None,
        aug_cfg: dict | None = None,
        cache_max_side: int = 512,
        seed: int = 42,
    ) -> None:
        self.records = list(records)
        self.label_to_idx = dict(label_to_idx)
        self.labels = [self.label_to_idx[r.identity] for r in self.records]
        self.img_size = int(img_size)
        self.fill_rgb = tuple(int(v) for v in letterbox_fill_rgb)
        self.bg_pool = bg_pool or []
        self.aug_cfg = aug_cfg or {}
        self.cache_max_side = int(cache_max_side)
        self._base_seed = int(seed)
        self._rng_counter = 0

        self._cache: list[_CachedTrainItem] | None = None
        if self.cache_max_side > 0:
            self._cache = [self._load_item(rec) for rec in self.records]

    def _load_item(self, rec: SampleRecord) -> _CachedTrainItem:
        use_adaptive = bool(self.aug_cfg.get("adaptive_occlusion", True))
        src_path = rec.unmasked_path if (use_adaptive and rec.unmasked_path is not None) else rec.image_path
        bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {src_path}")
        img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        if rec.body_mask_path is not None and rec.body_mask_path.is_file():
            body_mask = cv2.imread(str(rec.body_mask_path), cv2.IMREAD_GRAYSCALE)
            if body_mask is None or body_mask.shape[:2] != (h, w):
                body_mask = np.full((h, w), 255, dtype=np.uint8)
        else:
            body_mask = np.full((h, w), 255, dtype=np.uint8)

        real_boxes: list[tuple[int, int, int, int]] = []
        if use_adaptive and rec.tag_mask_path is not None and rec.tag_mask_path.is_file():
            tag_mask = cv2.imread(str(rec.tag_mask_path), cv2.IMREAD_GRAYSCALE)
            if tag_mask is not None:
                if tag_mask.shape[:2] != (h, w):
                    tag_mask = cv2.resize(tag_mask, (w, h), interpolation=cv2.INTER_NEAREST)
                base_pad_px = int(self.aug_cfg.get("base_pad_px", 4))
                real_boxes = compute_mask_bboxes(tag_mask, pad_px=base_pad_px, min_area=16)

        if self.cache_max_side > 0 and max(h, w) > self.cache_max_side:
            scale = self.cache_max_side / float(max(h, w))
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            img_rgb = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            body_mask = cv2.resize(body_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
            real_boxes = _scale_bboxes(real_boxes, nw / float(w), nh / float(h), nw, nh)

        return _CachedTrainItem(img_rgb=img_rgb, body_mask=body_mask, real_boxes=real_boxes)

    def _next_rng(self, idx: int) -> np.random.Generator:
        worker_info = torch.utils.data.get_worker_info()
        wid = worker_info.id if worker_info is not None else 0
        self._rng_counter += 1
        return np.random.default_rng(self._base_seed + wid * 1_000_003 + idx * 97 + self._rng_counter * 17)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        item = self._cache[idx] if self._cache is not None else self._load_item(self.records[idx])
        rng = self._next_rng(idx)
        img_rgb = item.img_rgb
        body_mask = item.body_mask

        if bool(self.aug_cfg.get("adaptive_occlusion", True)):
            img_rgb = apply_adaptive_occlusion(
                img_rgb=img_rgb,
                body_mask=body_mask,
                real_boxes=item.real_boxes,
                rng=rng,
                max_expand_ratio=float(self.aug_cfg.get("max_expand_ratio", 0.01)),
                max_occ_cap=float(self.aug_cfg.get("max_occ_cap", 0.12)),
                n_target_min=int(self.aug_cfg.get("n_target_min", 4)),
                n_target_max=int(self.aug_cfg.get("n_target_max", 12)),
                a_target_min=float(self.aug_cfg.get("a_target_min", 0.04)),
                a_target_max=float(self.aug_cfg.get("a_target_max", 0.12)),
                box_area_min=float(self.aug_cfg.get("box_area_min", 0.005)),
                box_area_max=float(self.aug_cfg.get("box_area_max", 0.030)),
                fill_rgb=self.fill_rgb,
            )

        img_rgb = letterbox_rgb(img_rgb, size=self.img_size, fill_rgb=self.fill_rgb)
        body_mask = letterbox_mask(body_mask, size=self.img_size)
        img_rgb, body_mask = _apply_geometry(
            img_rgb, body_mask, rng=rng, aug_cfg=self.aug_cfg, fill_rgb=self.fill_rgb
        )

        if bool(self.aug_cfg.get("bg_randomization", True)):
            img_rgb = _apply_background_randomization(
                img_rgb=img_rgb,
                body_mask=body_mask,
                bg_pool=self.bg_pool,
                rng=rng,
                bg_pool_prob=float(self.aug_cfg.get("bg_pool_prob", 0.50)),
                bg_solid_prob=float(self.aug_cfg.get("bg_solid_prob", 0.25)),
            )

        img_rgb = _apply_photometry_and_degradation(img_rgb, rng=rng, aug_cfg=self.aug_cfg)

        return rgb_to_tensor(img_rgb), self.labels[idx]


class TortoiseEvalDataset(Dataset[tuple[torch.Tensor, int]]):
    """Deterministic evaluation dataset: square letterbox + resize + ImageNet normalize.

    Uses black padding (0, 0, 0) for studio-segmented SOPTOM records (paired with
    body_mask / unmasked assets) so letterbox bars blend seamlessly into the black
    background instead of creating >2-sigma edges or aspect-ratio cues. Keeps
    letterbox_fill_rgb (neutral grey) for unsegmented enclosure crops (e.g. tortoise_A).
    """

    def __init__(
        self,
        records: list[SampleRecord],
        label_to_idx: dict[str, int] | None = None,
        img_size: int = 224,
        letterbox_fill_rgb: tuple[int, int, int] = NEUTRAL_FILL_RGB,
        studio_fill_rgb: tuple[int, int, int] = (0, 0, 0),
        downscale_px: int | None = None,
    ) -> None:
        self.records = list(records)
        if label_to_idx is None:
            unique_ids = sorted({r.identity for r in self.records})
            self.label_to_idx = {ident: i for i, ident in enumerate(unique_ids)}
        else:
            self.label_to_idx = dict(label_to_idx)
        self.img_size = int(img_size)
        self.fill_rgb = tuple(int(v) for v in letterbox_fill_rgb)
        self.studio_fill_rgb = tuple(int(v) for v in studio_fill_rgb)
        self.downscale_px = int(downscale_px) if downscale_px is not None and downscale_px > 0 else None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        bgr = cv2.imread(str(rec.image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {rec.image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pad_fill = (
            self.studio_fill_rgb
            if (rec.body_mask_path is not None or rec.unmasked_path is not None)
            else self.fill_rgb
        )
        rgb = letterbox_rgb(rgb, size=self.img_size, fill_rgb=pad_fill)
        rgb = downscale_upscale_rgb(rgb, self.downscale_px)
        return rgb_to_tensor(rgb), self.label_to_idx[rec.identity]


class PKSampler(Sampler[list[int]]):
    """Batch sampler yielding P identities x K images per batch."""

    def __init__(
        self,
        labels: list[int],
        p: int = 8,
        k: int = 4,
        steps_per_epoch: int = 30,
        seed: int = 42,
    ) -> None:
        self.p = int(p)
        self.k = int(k)
        self.steps_per_epoch = int(steps_per_epoch)
        self._rng = random.Random(seed)

        self.by_label: dict[int, list[int]] = {}
        for idx, lbl in enumerate(labels):
            self.by_label.setdefault(int(lbl), []).append(idx)
        self.classes = sorted(self.by_label.keys())
        if self.p > len(self.classes):
            raise ValueError(f"P={self.p} exceeds available identities ({len(self.classes)}).")

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(self.steps_per_epoch):
            chosen_classes = self._rng.sample(self.classes, self.p)
            batch: list[int] = []
            for cls in chosen_classes:
                pool = self.by_label[cls]
                if len(pool) >= self.k:
                    batch.extend(self._rng.sample(pool, self.k))
                else:
                    batch.extend(self._rng.choices(pool, k=self.k))
            yield batch
