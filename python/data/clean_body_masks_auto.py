"""Automatically remove residual studio shadows, paper, hands, and stray sticks from SOPTOM body masks.

Uses a subtractive Texture+Color+SAM2.1 pipeline starting from existing body_masks so that
clean frames stay untouched and tortoise heads, limbs, and glossy carapaces are preserved.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Prevent OpenCV thread pool deadlocks when PyTorch/Ultralytics initializes.
cv2.setNumThreads(0)

try:
    from _reid_utils import (
        REPO_ROOT,
        natural_sort_key,
        render_contact_sheet,
    )
except ImportError:
    from python.data._reid_utils import (
        REPO_ROOT,
        natural_sort_key,
        render_contact_sheet,
    )


@dataclass
class AutoMaskParams:
    work_side: int = 512
    sam_imgsz: int = 768
    tex_thresh: float = 5.0
    rel_tex_frac: float = 0.32
    min_blob_area_frac: float = 0.0025
    min_blob_radius: float = 3.5
    max_sub_iters: int = 6
    max_single_sub_frac: float = 0.68
    max_total_drop_frac: float = 0.68
    max_cand_tex: float = 4.9
    max_cand_rel_tex: float = 0.36
    max_hi_overlap: float = 0.19
    max_hi_overlap_ultra_smooth: float = 0.24
    ultra_smooth_tex: float = 3.3
    min_ext_border_ratio: float = 0.24
    skin_a_min: float = 136.0
    skin_b_min: float = 126.0
    skin_l_min: float = 85.0
    stick_erode_radius: int = 4
    stick_min_protrusion_px: float = 16.0
    straw_erode_radius: int = 6
    straw_min_protrusion_px: float = 42.0


def _resolve_model_ref(model_arg: str) -> str:
    candidate = Path(model_arg)
    if candidate.is_file():
        return str(candidate)
    repo_candidate = REPO_ROOT / model_arg
    if repo_candidate.is_file():
        return str(repo_candidate)
    return model_arg


def _masked_local_std(ch: np.ndarray, mask_f: np.ndarray, ksize: int) -> np.ndarray:
    """Compute local standard deviation strictly inside mask_f (no artificial edge spikes)."""
    k = (ksize, ksize)
    m_sum = cv2.GaussianBlur(mask_f, k, 0)
    valid = m_sum > 1e-4
    c_sum = cv2.GaussianBlur(ch * mask_f, k, 0)
    c2_sum = cv2.GaussianBlur((ch * ch) * mask_f, k, 0)
    mean = np.zeros_like(ch)
    var = np.zeros_like(ch)
    mean[valid] = c_sum[valid] / m_sum[valid]
    var[valid] = np.maximum(0.0, c2_sum[valid] / m_sum[valid] - mean[valid] * mean[valid])
    return np.sqrt(var)


def _compute_features(img_bgr: np.ndarray, mask: np.ndarray, work_side: int) -> dict[str, object]:
    """Compute scale-normalized Lab/HSV color and local texture maps."""
    h, w = img_bgr.shape[:2]
    sc = min(1.0, work_side / float(max(h, w)))
    ww, wh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    small = cv2.resize(img_bgr, (ww, wh), interpolation=cv2.INTER_AREA)
    ms = cv2.resize((mask > 0).astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST)

    # Erode 2px when estimating texture so 1-2px dark matte fringes at old_mask rim don't spike std.
    ms_inner = cv2.erode(ms, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask_f = (ms_inner if np.count_nonzero(ms_inner) > 100 else ms).astype(np.float32)

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    std_L5 = _masked_local_std(L, mask_f, 5)
    std_L9 = _masked_local_std(L, mask_f, 9)
    std_a7 = _masked_local_std(a, mask_f, 7)
    std_b7 = _masked_local_std(b, mask_f, 7)
    std_c = np.sqrt(std_a7 * std_a7 + std_b7 * std_b7)
    fine_tex = 0.65 * std_L5 + 0.35 * std_L9 + 0.80 * std_c

    return {
        "small": small,
        "ms": ms,
        "sc": sc,
        "wh": wh,
        "ww": ww,
        "L": L,
        "a": a,
        "b": b,
        "S": hsv[:, :, 1],
        "V": hsv[:, :, 2],
        "fine_tex": fine_tex,
    }


def _strip_thin_filaments(mask_bin: np.ndarray, radius: int) -> np.ndarray:
    """Remove hairline rims <= 2*radius px wide while keeping exact boundaries of thicker parts."""
    if not np.any(mask_bin):
        return mask_bin
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    k_di = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 3, 2 * radius + 3))
    eroded = cv2.erode(mask_bin.astype(np.uint8), k_er)
    if not np.any(eroded):
        return mask_bin
    return (cv2.dilate(eroded, k_di) & (mask_bin > 0).astype(np.uint8)).astype(np.uint8)


def _remove_long_thin_sticks(mask_bin: np.ndarray, radius: int = 4, min_protrusion_px: float = 16.0) -> np.ndarray:
    """Delete long thin stray sticks/wires sticking out of the mask without touching claws/legs/heads."""
    if not np.any(mask_bin):
        return mask_bin
    binary = (mask_bin > 0).astype(np.uint8)
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    core = cv2.erode(binary, k_er)
    if not np.any(core):
        return binary

    # Distance from the eroded solid core
    dist_from_core = cv2.distanceTransform((core == 0).astype(np.uint8), cv2.DIST_L2, 5)
    # Candidate thin protrusions = pixels that disappeared under erosion and are outside core+radius
    k_di = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 3, 2 * radius + 3))
    recon = cv2.dilate(core, k_di) & binary
    protrusions = (binary > 0) & (recon == 0)
    if not np.any(protrusions):
        return binary

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(protrusions.astype(np.uint8), connectivity=8)
    out = binary.copy()
    for lbl in range(1, num_l):
        comp = labels == lbl
        max_reach = float(dist_from_core[comp].max())
        # Claws/toes reach <= ~12px; stray sticks/wires reach > 16px while staying thin (<= 2*radius px)
        if max_reach >= min_protrusion_px:
            # Also clean the small base junction within radius+2 px where the stick joined the shell
            comp_dil = cv2.dilate(comp.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
            out[comp | (comp_dil & (core == 0))] = 0
    return out


def _find_smooth_exterior_blobs(
    feats: dict[str, object],
    curr_ms: np.ndarray,
    params: AutoMaskParams,
) -> tuple[list[dict[str, object]], np.ndarray]:
    """Detect smooth exterior background regions (shadows, studio table/paper, pink hands)."""
    fine_tex: np.ndarray = feats["fine_tex"]  # type: ignore[assignment]
    L: np.ndarray = feats["L"]  # type: ignore[assignment]
    a: np.ndarray = feats["a"]  # type: ignore[assignment]
    b: np.ndarray = feats["b"]  # type: ignore[assignment]
    S: np.ndarray = feats["S"]  # type: ignore[assignment]
    V: np.ndarray = feats["V"]  # type: ignore[assignment]

    active = curr_ms > 0
    if not np.any(active):
        return [], np.zeros_like(curr_ms)

    ref_tex = float(np.percentile(fine_tex[active], 75))
    eff_thresh = min(params.tex_thresh, max(2.0, params.rel_tex_frac * ref_tex))

    is_smooth = (fine_tex < eff_thresh) & active
    is_skin = (
        (a >= params.skin_a_min)
        & (b >= params.skin_b_min)
        & (L >= params.skin_l_min)
        & (fine_tex < min(8.0, 0.60 * ref_tex))
        & active
    )
    cand = (is_smooth | is_skin).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    outside = (curr_ms == 0).astype(np.uint8)
    ext_ring = cv2.dilate(outside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))) > 0

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    blobs: list[dict[str, object]] = []
    valid_map = np.zeros_like(curr_ms)
    total_area = max(1, int(active.sum()))

    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < max(30, int(params.min_blob_area_frac * total_area)):
            continue
        comp = labels == lbl
        if int(np.count_nonzero(comp & ext_ring)) < 8:
            continue
        dist = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5)
        max_r = float(dist.max())
        if max_r < params.min_blob_radius:
            continue
        sy, sx = np.unravel_index(int(np.argmax(dist)), dist.shape)
        blobs.append(
            {
                "area": area,
                "max_r": max_r,
                "seed_xy": (int(sx), int(sy)),
                "skin_frac": float(np.count_nonzero(comp & is_skin)) / float(area),
                "med_v": float(np.median(V[comp])),
                "med_s": float(np.median(S[comp])),
                "med_tex": float(np.median(fine_tex[comp])),
            }
        )
        valid_map[comp] = 255

    blobs.sort(key=lambda d: int(d["area"]), reverse=True)  # type: ignore[arg-type]
    return blobs, valid_map


def _sample_tortoise_neg_points(
    feats: dict[str, object],
    curr_ms: np.ndarray,
    seed_xy: tuple[int, int],
    smooth_map: np.ndarray,
    n_pts: int = 8,
) -> list[tuple[int, int]]:
    """Sample well-spaced negative points on textured tortoise carapace/limbs."""
    fine_tex: np.ndarray = feats["fine_tex"]  # type: ignore[assignment]
    active = (curr_ms > 0) & (smooth_map == 0)
    if not np.any(active):
        return []

    thresh = float(np.percentile(fine_tex[active], 40))
    hi_tex = active & (fine_tex >= max(4.5, thresh))
    if np.count_nonzero(hi_tex) < 20:
        hi_tex = active
    hi_er = cv2.erode(hi_tex.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    if np.count_nonzero(hi_er) >= 20:
        hi_tex = hi_er

    ys, xs = np.where(hi_tex)
    coords = np.stack([xs, ys], axis=1).astype(np.float32)

    dist = cv2.distanceTransform(hi_tex.astype(np.uint8), cv2.DIST_L2, 5)
    cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
    chosen: list[tuple[int, int]] = [(int(cx), int(cy))]

    sx, sy = seed_xy
    d_seed = np.hypot(coords[:, 0] - sx, coords[:, 1] - sy)
    near_mask = d_seed >= 10.0
    if np.any(near_mask):
        near_idx = np.where(near_mask)[0]
        best_near = near_idx[int(np.argmin(d_seed[near_idx]))]
        chosen.append((int(coords[best_near, 0]), int(coords[best_near, 1])))

    sub = coords[:: max(1, len(coords) // 2000)]
    while len(chosen) < n_pts and len(sub) > 0:
        dists = np.min([np.hypot(sub[:, 0] - px, sub[:, 1] - py) for (px, py) in chosen], axis=0)
        far_i = int(np.argmax(dists))
        if dists[far_i] < 22.0:
            break
        chosen.append((int(sub[far_i, 0]), int(sub[far_i, 1])))
    return chosen


def _compute_exterior_border_ratio(cand_m: np.ndarray, curr_ms: np.ndarray) -> float:
    """Fraction of candidate's perimeter adjacent to outside (curr_ms == 0) vs interior tortoise."""
    c_u8 = cand_m.astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    border = (c_u8 > 0) & (cv2.erode(c_u8, k3) == 0)
    total_b = int(np.count_nonzero(border))
    if total_b == 0:
        return 0.0
    # Outside includes curr_ms == 0; dilate outside by 4px to bridge anti-aliased matte rim.
    outside = (curr_ms == 0).astype(np.uint8)
    near_out = cv2.dilate(outside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    # Also treat image borders as exterior only if the candidate already touches near_out elsewhere
    ext_b = int(np.count_nonzero(border & near_out))
    return float(ext_b) / float(total_b)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros_like(mask)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
    return filled


def segment_clean_mask(
    img_bgr: np.ndarray,
    old_mask: np.ndarray,
    predictor: object,
    params: AutoMaskParams,
) -> tuple[np.ndarray, int, str]:
    """Clean residual background from old_mask while preserving carapace, head, and limbs."""
    h, w = img_bgr.shape[:2]
    feats = _compute_features(img_bgr, old_mask, work_side=params.work_side)
    wh = int(feats["wh"])  # type: ignore[arg-type]
    ww = int(feats["ww"])  # type: ignore[arg-type]
    curr_ms: np.ndarray = feats["ms"].copy()  # type: ignore[union-attr]
    fine_tex: np.ndarray = feats["fine_tex"]  # type: ignore[assignment]

    active0 = curr_ms > 0
    orig_area = int(np.count_nonzero(active0))
    if orig_area < 50:
        return old_mask.copy(), 0, "empty"

    ref_tex = float(np.percentile(fine_tex[active0], 75))
    blobs0, _ = _find_smooth_exterior_blobs(feats, curr_ms, params)

    n_sub = 0
    if blobs0:
        predictor.reset_image()  # type: ignore[attr-defined]
        predictor.set_image(feats["small"])  # type: ignore[attr-defined]
        tried_seeds: list[tuple[int, int]] = []

        for _it in range(params.max_sub_iters):
            blobs, smooth_map = _find_smooth_exterior_blobs(feats, curr_ms, params)
            next_blob = None
            for b in blobs:
                sx, sy = b["seed_xy"]  # type: ignore[misc]
                if all(np.hypot(sx - tx, sy - ty) > 12.0 for (tx, ty) in tried_seeds):
                    next_blob = b
                    break
            if next_blob is None:
                break

            sx, sy = next_blob["seed_xy"]  # type: ignore[misc]
            tried_seeds.append((sx, sy))
            neg_pts = _sample_tortoise_neg_points(feats, curr_ms, (sx, sy), smooth_map, n_pts=8)
            pts = [[sx, sy]] + [[px, py] for (px, py) in neg_pts]
            lbls = [1] + [0] * len(neg_pts)

            res = predictor(points=pts, labels=lbls, multimask_output=True)  # type: ignore[operator]
            if not res or res[0].masks is None or len(res[0].masks.data) == 0:
                continue

            masks_data = res[0].masks.data.detach().cpu().numpy()
            outside = (curr_ms == 0).astype(np.uint8)
            ext_ring = cv2.dilate(outside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
            hi_core = (curr_ms > 0) & (fine_tex >= max(6.5, 0.45 * ref_tex))
            curr_area = max(1, int(np.count_nonzero(curr_ms > 0)))

            best_cand: np.ndarray | None = None
            best_score = -1.0
            for mi in range(len(masks_data)):
                cand_m = (masks_data[mi] > 0.5).astype(np.uint8)
                if cand_m.shape != (wh, ww):
                    cand_m = cv2.resize(cand_m, (ww, wh), interpolation=cv2.INTER_NEAREST)
                cand_m = (cand_m > 0) & (curr_ms > 0)
                c_area = int(np.count_nonzero(cand_m))
                if c_area < 30:
                    continue

                # Prevent catastrophic over-subtraction
                if c_area > params.max_single_sub_frac * curr_area:
                    continue
                if (curr_area - c_area) < (1.0 - params.max_total_drop_frac) * orig_area:
                    continue
                if int(np.count_nonzero(cand_m & ext_ring)) < 8:
                    continue

                # Protect rim specular highlights surrounded mostly by tortoise
                ext_b_ratio = _compute_exterior_border_ratio(cand_m, curr_ms)
                if ext_b_ratio < params.min_ext_border_ratio:
                    continue

                # Erode candidate by 4px (fallback 2px) so sharp crease/tortoise-edge bands don't inflate hi_overlap
                cand_er4 = cv2.erode(
                    cand_m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                ) > 0
                cand_er2 = cv2.erode(
                    cand_m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                ) > 0
                if np.count_nonzero(cand_er4) >= 40:
                    eval_region = cand_er4
                elif np.count_nonzero(cand_er2) >= 25:
                    eval_region = cand_er2
                else:
                    eval_region = cand_m
                med_tex = float(np.median(fine_tex[eval_region]))
                hi_overlap = float(np.count_nonzero(eval_region & hi_core)) / float(
                    max(1, np.count_nonzero(eval_region))
                )

                is_skin_blob = float(next_blob["skin_frac"]) > 0.45  # type: ignore[arg-type]
                max_med_tex = 7.5 if is_skin_blob else min(params.max_cand_tex, params.max_cand_rel_tex * ref_tex)
                if is_skin_blob:
                    max_hi_ov = 0.25
                elif med_tex <= params.ultra_smooth_tex:
                    max_hi_ov = params.max_hi_overlap_ultra_smooth
                else:
                    max_hi_ov = params.max_hi_overlap

                if med_tex <= max_med_tex and hi_overlap <= max_hi_ov:
                    score = float(c_area) * max(0.1, 1.0 - 3.5 * hi_overlap)
                    if score > best_score:
                        best_score = score
                        best_cand = cand_m

            if best_cand is not None:
                # Expand into outer matte rim (away from high-texture tortoise) to eliminate 1-2px hairline rims
                cand_dil = cv2.dilate(
                    best_cand.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                ) > 0
                rim_cleanup = cand_dil & ext_ring & (~hi_core)
                curr_ms[best_cand | rim_cleanup] = 0
                curr_ms = _strip_thin_filaments(curr_ms, radius=3)
                n_sub += 1

    # Strip any residual thin hairline rims and long thin stray sticks/wires
    curr_ms = _strip_thin_filaments(curr_ms, radius=3 if n_sub > 0 else 2)
    curr_ms = _remove_long_thin_sticks(
        curr_ms,
        radius=params.stick_erode_radius,
        min_protrusion_px=params.stick_min_protrusion_px,
    )
    curr_ms = _remove_long_thin_sticks(
        curr_ms,
        radius=params.straw_erode_radius,
        min_protrusion_px=params.straw_min_protrusion_px,
    )

    # Keep main tortoise component + only genuinely thick, nearby textured limb/head components
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats((curr_ms > 0).astype(np.uint8), connectivity=8)
    if num_l > 1:
        largest = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        largest_area = int(stats[largest, cv2.CC_STAT_AREA])
        main_mask = labels == largest
        main_near = cv2.dilate(
            main_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
        ) > 0
        keep = main_mask.copy()
        for lbl in range(1, num_l):
            if lbl == largest:
                continue
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < max(300, int(0.008 * largest_area)):
                continue
            comp = labels == lbl
            if not np.any(comp & main_near):
                continue
            c_dist = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5)
            if float(c_dist.max()) >= 6.5 and float(np.median(fine_tex[comp])) >= 6.5:
                keep |= comp
        curr_ms = np.where(keep, np.uint8(255), np.uint8(0))

    curr_ms = _fill_holes(curr_ms)

    # Upscale back and intersect with old_mask (strict subset of original foreground)
    pred_full = cv2.resize(curr_ms, (w, h), interpolation=cv2.INTER_NEAREST)
    pred_full = cv2.bitwise_and(pred_full, old_mask)
    status = "cleaned" if n_sub > 0 else "kept_clean"
    return pred_full, n_sub, status


def _count_heavy_edge_touches(mask: np.ndarray, edge_margin: int = 3, frac_thresh: float = 0.25) -> int:
    b = mask > 0
    touches = 0
    if b[:edge_margin, :].any(axis=0).mean() >= frac_thresh:
        touches += 1
    if b[-edge_margin:, :].any(axis=0).mean() >= frac_thresh:
        touches += 1
    if b[:, :edge_margin].any(axis=1).mean() >= frac_thresh:
        touches += 1
    if b[:, -edge_margin:].any(axis=1).mean() >= frac_thresh:
        touches += 1
    return touches


def _render_compare_tile(img_bgr: np.ndarray, old_mask: np.ndarray, new_mask: np.ndarray) -> np.ndarray:
    """Side-by-side comparison: left=old(red)+new(green) contours, right=clean cutout on magenta."""
    left = img_bgr.copy()
    old_cnts, _ = cv2.findContours((old_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    new_cnts, _ = cv2.findContours((new_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(left, old_cnts, -1, (0, 0, 255), 4, cv2.LINE_AA)
    cv2.drawContours(left, new_cnts, -1, (0, 255, 0), 4, cv2.LINE_AA)

    right = np.full_like(img_bgr, (255, 0, 255), dtype=np.uint8)
    right[new_mask > 0] = img_bgr[new_mask > 0]

    h, w = img_bgr.shape[:2]
    target_h = 240
    scale = target_h / float(max(1, h))
    tw = max(1, int(round(w * scale)))
    l_small = cv2.resize(left, (tw, target_h), interpolation=cv2.INTER_AREA)
    r_small = cv2.resize(right, (tw, target_h), interpolation=cv2.INTER_AREA)
    sep = np.full((target_h, 3, 3), 80, dtype=np.uint8)
    return np.hstack((l_small, sep, r_small))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automatically clean tortoise body masks (Subtractive Texture+Color+SAM2.1)."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "04_sanitized" / "manifest.csv",
    )
    parser.add_argument(
        "--cropped-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "02_dedup" / "cropped",
    )
    parser.add_argument(
        "--old-masks-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "02_dedup" / "body_masks",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "photo" / "re-id_work" / "05_clean_masks_auto",
    )
    parser.add_argument("--sam-model", type=str, default="sam2.1_t.pt")
    parser.add_argument("--work-side", type=int, default=512)
    parser.add_argument("--sam-imgsz", type=int, default=768)
    parser.add_argument("--tex-thresh", type=float, default=5.0)
    parser.add_argument("--max-cand-tex", type=float, default=4.9)
    parser.add_argument("--max-hi-overlap", type=float, default=0.19)
    parser.add_argument("--min-ext-border-ratio", type=float, default=0.24)
    parser.add_argument("--dark-mean-v", type=float, default=42.0)
    parser.add_argument("--identity", type=str, default=None, help="Process only one identity.")
    args = parser.parse_args()

    if not args.manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")

    rows_by_id: dict[str, list[str]] = defaultdict(list)
    with args.manifest.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if args.identity and row["identity"] != args.identity:
                continue
            rows_by_id[row["identity"]].append(row["filename"])

    ordered_ids = sorted(rows_by_id.keys(), key=natural_sort_key)
    for ident in ordered_ids:
        rows_by_id[ident] = sorted(rows_by_id[ident], key=natural_sort_key)

    params = AutoMaskParams(
        work_side=args.work_side,
        sam_imgsz=args.sam_imgsz,
        tex_thresh=args.tex_thresh,
        max_cand_tex=args.max_cand_tex,
        max_hi_overlap=args.max_hi_overlap,
        min_ext_border_ratio=args.min_ext_border_ratio,
    )

    from ultralytics.models.sam import SAM2Predictor

    predictor = SAM2Predictor(
        overrides={
            "model": _resolve_model_ref(args.sam_model),
            "task": "segment",
            "mode": "predict",
            "imgsz": params.sam_imgsz,
            "verbose": False,
            "save": False,
        }
    )

    masks_out_root = args.out_dir / "body_masks"
    previews_dir = args.out_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, object]] = []
    outlier_rows: list[dict[str, object]] = []
    outlier_tiles: list[tuple[np.ndarray, str]] = []

    total = 0
    cleaned_count = 0
    t0 = time.time()

    for ident in ordered_ids:
        out_id_dir = masks_out_root / ident
        out_id_dir.mkdir(parents=True, exist_ok=True)
        compare_tiles: list[tuple[np.ndarray, str]] = []
        id_t0 = time.time()

        for filename in rows_by_id[ident]:
            total += 1
            img_path = args.cropped_dir / ident / filename
            img = cv2.imread(str(img_path))
            if img is None:
                raise RuntimeError(f"Could not read image: {img_path}")
            h, w = img.shape[:2]
            img_area = float(h * w)

            old_mask_path = args.old_masks_dir / ident / f"{Path(filename).stem}.png"
            old_mask = cv2.imread(str(old_mask_path), cv2.IMREAD_GRAYSCALE) if old_mask_path.is_file() else None
            if old_mask is None or old_mask.shape[:2] != (h, w):
                old_mask = (np.max(img, axis=2) > 15).astype(np.uint8) * 255
            else:
                old_mask = (old_mask > 0).astype(np.uint8) * 255

            old_pixels = max(1, int(np.count_nonzero(old_mask > 0)))
            new_mask, n_sub, status = segment_clean_mask(img, old_mask, predictor, params)
            if n_sub > 0:
                cleaned_count += 1

            new_pixels = int(np.count_nonzero(new_mask > 0))
            keep_ratio = float(new_pixels) / float(old_pixels)
            old_area_ratio = float(old_pixels) / img_area
            new_area_ratio = float(new_pixels) / img_area

            hsv_v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
            active_v = hsv_v[new_mask > 0]
            mean_v = float(active_v.mean()) if active_v.size > 0 else 0.0
            p90_v = float(np.percentile(active_v, 90)) if active_v.size > 0 else 0.0

            flags: list[str] = []
            if mean_v < args.dark_mean_v or p90_v < 65.0:
                flags.append("dark_or_empty")
            if keep_ratio < 0.55:
                flags.append("large_area_drop")
            edge_touches = _count_heavy_edge_touches(new_mask)
            if edge_touches >= 2:
                flags.append(f"edge_clipped_{edge_touches}")

            cv2.imwrite(str(out_id_dir / f"{Path(filename).stem}.png"), new_mask)

            tile = _render_compare_tile(img, old_mask, new_mask)
            label = f"{Path(filename).stem} s={n_sub} k={keep_ratio:.2f}"
            compare_tiles.append((tile, label))

            rec: dict[str, object] = {
                "identity": ident,
                "filename": filename,
                "status": status,
                "n_subtractions": n_sub,
                "old_area_ratio": f"{old_area_ratio:.4f}",
                "new_area_ratio": f"{new_area_ratio:.4f}",
                "area_keep_ratio": f"{keep_ratio:.4f}",
                "mean_v": f"{mean_v:.1f}",
                "p90_v": f"{p90_v:.1f}",
                "edge_touches": edge_touches,
                "flags": ";".join(flags),
            }
            manifest_rows.append(rec)
            if flags:
                outlier_rows.append(rec)
                outlier_tiles.append((tile, f"{Path(filename).stem} [{','.join(flags)}]"))

        cv2.imwrite(
            str(previews_dir / f"{ident}_compare.jpg"),
            render_contact_sheet(compare_tiles, cols=3, tile_size=(460, 240)),
            [int(cv2.IMWRITE_JPEG_QUALITY), 86],
        )
        print(
            f"[{ident}] {len(rows_by_id[ident])} frames in {time.time() - id_t0:.1f}s "
            f"(running total={total})",
            flush=True,
        )

    if manifest_rows:
        fieldnames = list(manifest_rows[0].keys())
        with (args.out_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(manifest_rows)

        with (args.out_dir / "outliers.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(outlier_rows)

    cv2.imwrite(
        str(previews_dir / "_outliers_grid.jpg"),
        render_contact_sheet(outlier_tiles, cols=3, tile_size=(460, 240)),
        [int(cv2.IMWRITE_JPEG_QUALITY), 88],
    )

    print(
        f"Auto clean body masks done in {time.time() - t0:.1f}s: "
        f"total={total}, cleaned={cleaned_count}, kept_clean={total - cleaned_count}, "
        f"flagged_outliers={len(outlier_rows)}"
    )
    print(f"Outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
