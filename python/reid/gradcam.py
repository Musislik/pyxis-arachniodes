"""Metric-learning Grad-CAM attribution and montage generator for Stage-2 Re-ID.

Evaluates spatial attention for trained TortoiseReIDNet checkpoints (and optionally
frozen ZeroShotBackbone) using cosine similarity to the opposite-session identity
centroid:
  - pos:    cos(e_q, c_pos)                      (positive identity attraction)
  - margin: cos(e_q, c_pos) - cos(e_q, c_neg*)   (discriminative vs hardest wrong ID)

Quantifies energy fraction & mean activation density inside:
  - clean_carapace (body_mask & ~tag_mask)
  - tag_box        (tag_mask dilated slightly to match neutral-fill patch borders)
  - background     (~body_mask)
For unsegmented enclosure crops (tortoise_A), quantifies attention on:
  - grass_mask     (HSV green vegetation heuristic inside the unpadded crop)
  - border_ring    (outer 20% ring of the unpadded crop)
  - center_core    (inner 60% box of the unpadded crop)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from python.reid.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NEUTRAL_FILL_RGB,
    letterbox_mask,
    letterbox_rgb,
    rgb_to_tensor,
)
from python.reid.eval import _resolve_device, extract_embeddings
from python.reid.model import TortoiseReIDNet, ZeroShotBackbone
from python.reid.splits import (
    REPO_ROOT,
    SampleRecord,
    load_flat_identity_records,
    load_soptom_records,
    parse_session_splits_md,
    split_identity_sections,
)

STRESS_IDS = ["10030413_paint", "10130413_paint", "12430413"]
MULTI_DOT_IDS = {"10430413", "10530413", "11330413", "12330413"}
STUDIO_FILL_RGB = (0, 0, 0)


def _get_target_layer(model: nn.Module) -> nn.Module:
    name = getattr(model, "backbone_name", "").lower().strip()
    if name == "mobilenet_v2":
        return model.backbone[0][-1]
    if name == "resnet18":
        return model.backbone[7]
    raise ValueError(f"Unsupported backbone for Grad-CAM: {name}")


class MetricGradCAM:
    """Grad-CAM hook wrapper around the last spatial conv block of a Re-ID backbone."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.target_layer = _get_target_layer(model)
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._on_forward)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._on_backward)

    def _on_forward(self, _module: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        self._activations = out

    def _on_backward(self, _module: nn.Module, _grad_in: tuple, grad_out: tuple) -> None:
        self._gradients = grad_out[0]

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def compute(
        self,
        img_tensor: torch.Tensor,
        pos_centroid: torch.Tensor,
        neg_centroid: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, float, float | None]:
        """Return (cam_2d [H,W] in [0,1], pos_sim, neg_sim)."""
        self.model.zero_grad(set_to_none=True)
        self._activations = None
        self._gradients = None

        emb = self.model(img_tensor)  # (1, D), L2-normalized
        emb = F.normalize(emb, p=2, dim=1)
        pos_sim = (emb[0] * pos_centroid).sum()
        if neg_centroid is not None:
            neg_sim = (emb[0] * neg_centroid).sum()
            score = pos_sim - neg_sim
            neg_val: float | None = float(neg_sim.item())
        else:
            score = pos_sim
            neg_val = None

        score.backward()

        assert self._activations is not None and self._gradients is not None
        acts = self._activations.detach()  # (1, C, h, w)
        grads = self._gradients.detach()   # (1, C, h, w)
        weights = grads.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * acts).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=img_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        cam_np = cam.cpu().numpy().astype(np.float32)
        cmax = float(cam_np.max())
        if cmax > 1e-8:
            cam_np = cam_np / cmax
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, float(pos_sim.item()), neg_val


def _preprocess_record(
    rec: SampleRecord, img_size: int = 224
) -> tuple[np.ndarray, torch.Tensor, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Return (rgb_lb, tensor[1,3,H,W], body_mask_lb, tag_mask_lb, valid_crop_mask)."""
    bgr = cv2.imread(str(rec.image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {rec.image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    is_studio = rec.body_mask_path is not None or rec.unmasked_path is not None
    pad_fill = STUDIO_FILL_RGB if is_studio else NEUTRAL_FILL_RGB

    rgb_lb = letterbox_rgb(rgb, size=img_size, fill_rgb=pad_fill)
    tensor = rgb_to_tensor(rgb_lb).unsqueeze(0)

    valid_orig = np.ones((h, w), dtype=np.uint8) * 255
    valid_lb = letterbox_mask(valid_orig, size=img_size, fill_val=0) > 0

    body_lb = None
    tag_lb = None
    if rec.body_mask_path is not None and rec.body_mask_path.is_file():
        bm = cv2.imread(str(rec.body_mask_path), cv2.IMREAD_GRAYSCALE)
        if bm is not None:
            body_lb = letterbox_mask(bm, size=img_size, fill_val=0) > 0
    if rec.tag_mask_path is not None and rec.tag_mask_path.is_file():
        tm = cv2.imread(str(rec.tag_mask_path), cv2.IMREAD_GRAYSCALE)
        if tm is not None:
            tag_lb = letterbox_mask(tm, size=img_size, fill_val=0) > 0
    return rgb_lb, tensor, body_lb, tag_lb, valid_lb


def _soptom_region_stats(
    cam: np.ndarray,
    body_mask: np.ndarray,
    tag_mask: np.ndarray | None,
) -> dict[str, float]:
    """Compute energy fraction and relative mean density in clean_carapace / tag / bg."""
    total_energy = float(cam.sum())
    eps = 1e-12
    global_mean = total_energy / float(cam.size) if cam.size else 0.0

    if tag_mask is not None and tag_mask.any():
        kernel = np.ones((5, 5), dtype=np.uint8)
        tag_dil = cv2.dilate(tag_mask.astype(np.uint8), kernel, iterations=1) > 0
        tag_region = tag_dil & body_mask
    else:
        tag_region = np.zeros_like(body_mask, dtype=bool)

    clean_region = body_mask & (~tag_region)
    bg_region = ~body_mask

    def _stats(mask: np.ndarray) -> tuple[float, float, float]:
        area = float(mask.mean())
        if not mask.any() or total_energy <= eps:
            return 0.0, 0.0, area
        energy = float(cam[mask].sum()) / total_energy
        density = (float(cam[mask].mean()) / max(global_mean, eps))
        return energy, density, area

    c_e, c_d, c_a = _stats(clean_region)
    t_e, t_d, t_a = _stats(tag_region)
    b_e, b_d, b_a = _stats(bg_region)
    return {
        "clean_energy": c_e,
        "clean_density": c_d,
        "clean_area": c_a,
        "tag_energy": t_e,
        "tag_density": t_d,
        "tag_area": t_a,
        "bg_energy": b_e,
        "bg_density": b_d,
        "bg_area": b_a,
    }


def _tortoise_a_region_stats(
    cam: np.ndarray,
    rgb_lb: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, float]:
    """Heuristic background vs. shell attribution for unsegmented outdoor tortoise_A crops."""
    total_energy = float(cam.sum())
    eps = 1e-12
    global_mean = total_energy / float(cam.size) if cam.size else 0.0

    # Inner valid bbox from letterbox
    ys, xs = np.where(valid_mask)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    bh, bw = y2 - y1, x2 - x1
    core = np.zeros_like(valid_mask, dtype=bool)
    cy1 = y1 + int(round(0.20 * bh))
    cy2 = y2 - int(round(0.20 * bh))
    cx1 = x1 + int(round(0.20 * bw))
    cx2 = x2 - int(round(0.20 * bw))
    core[cy1:cy2, cx1:cx2] = True
    border_ring = valid_mask & (~core)
    pad_mask = ~valid_mask

    # Grass / green vegetation mask in HSV inside valid crop
    hsv = cv2.cvtColor(rgb_lb, cv2.COLOR_RGB2HSV)
    # Typical outdoor green grass hue in OpenCV [0..179]: ~28..88 with modest sat & val
    grass = (
        valid_mask
        & (hsv[:, :, 0] >= 28)
        & (hsv[:, :, 0] <= 90)
        & (hsv[:, :, 1] >= 45)
        & (hsv[:, :, 2] >= 35)
    )
    non_grass = valid_mask & (~grass)

    def _stats(mask: np.ndarray) -> tuple[float, float, float]:
        area = float(mask.mean())
        if not mask.any() or total_energy <= eps:
            return 0.0, 0.0, area
        return (
            float(cam[mask].sum()) / total_energy,
            float(cam[mask].mean()) / max(global_mean, eps),
            area,
        )

    co_e, co_d, co_a = _stats(core)
    br_e, br_d, br_a = _stats(border_ring)
    pd_e, pd_d, pd_a = _stats(pad_mask)
    gr_e, gr_d, gr_a = _stats(grass)
    ng_e, ng_d, ng_a = _stats(non_grass)
    return {
        "core_energy": co_e,
        "core_density": co_d,
        "core_area": co_a,
        "border_energy": br_e,
        "border_density": br_d,
        "border_area": br_a,
        "pad_energy": pd_e,
        "pad_density": pd_d,
        "pad_area": pd_a,
        "grass_energy": gr_e,
        "grass_density": gr_d,
        "grass_area": gr_a,
        "nongrass_energy": ng_e,
        "nongrass_density": ng_d,
        "nongrass_area": ng_a,
    }


def _overlay_cam(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat_u8 = np.clip(cam * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb.astype(np.float32) + alpha * heat_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _draw_tile(
    rgb: np.ndarray,
    cam_pos: np.ndarray,
    cam_margin: np.ndarray,
    title: str,
    subtitle: str,
) -> np.ndarray:
    """Create a 3-panel horizontal tile: [Input | CAM-pos | CAM-margin] with header."""
    h, w = rgb.shape[:2]
    p1 = rgb.copy()
    p2 = _overlay_cam(rgb, cam_pos)
    p3 = _overlay_cam(rgb, cam_margin)
    body = np.concatenate([p1, p2, p3], axis=1)
    header_h = 34
    header = np.full((header_h, body.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(
        header, title, (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 240, 240), 1, cv2.LINE_AA
    )
    cv2.putText(
        header, subtitle, (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (190, 215, 255), 1, cv2.LINE_AA
    )
    return np.concatenate([header, body], axis=0)


def _save_montage(tiles: list[np.ndarray], out_path: Path, cols: int = 2) -> None:
    if not tiles:
        return
    th, tw = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    pad = 6
    canvas = np.full(
        (rows * th + (rows + 1) * pad, cols * tw + (cols + 1) * pad, 3), 16, dtype=np.uint8
    )
    for idx, tile in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        y = pad + r * (th + pad)
        x = pad + c * (tw + pad)
        canvas[y : y + th, x : x + tw] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def _load_model_from_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[TortoiseReIDNet, dict]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model = TortoiseReIDNet(
        backbone_name=ckpt["backbone"],
        embedding_dim=int(ckpt.get("embedding_dim", 128)),
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


def _compute_centroids(embs: np.ndarray, lbls: np.ndarray) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for lbl in np.unique(lbls):
        v = embs[lbls == lbl].mean(axis=0)
        v = v / max(float(np.linalg.norm(v)), 1e-12)
        out[int(lbl)] = v
    return out


def analyze_checkpoint(
    model: nn.Module,
    run_label: str,
    fold_label: str,
    eval_records: dict[str, list[SampleRecord]],
    split_rules: dict,
    device: torch.device,
    img_size: int = 224,
    out_dir: Path | None = None,
    save_montages: bool = False,
    max_per_id_montage: int = 2,
    montage_ids: set[str] | None = None,
    directions: tuple[str, ...] = ("1->2", "2->1"),
) -> tuple[list[dict], dict]:
    """Run Grad-CAM across all records in eval_records using opposite-session centroids."""
    identities = sorted(eval_records.keys())
    label_to_idx = {ident: i for i, ident in enumerate(identities)}

    sec1_recs: list[SampleRecord] = []
    sec2_recs: list[SampleRecord] = []
    for ident in identities:
        s1, s2 = split_identity_sections(eval_records[ident], split_rules.get(ident))
        sec1_recs.extend(s1)
        sec2_recs.extend(s2)

    emb1, lbl1 = extract_embeddings(model, sec1_recs, label_to_idx, device, img_size=img_size, batch_size=32)
    emb2, lbl2 = extract_embeddings(model, sec2_recs, label_to_idx, device, img_size=img_size, batch_size=32)
    c1 = _compute_centroids(emb1, lbl1)
    c2 = _compute_centroids(emb2, lbl2)

    # Also track tortoise_A top-1 prototype confusion counts
    confusion_ta: dict[str, int] = {}
    if "tortoise_A" in label_to_idx:
        ta_lbl = label_to_idx["tortoise_A"]
        id_names = {v: k for k, v in label_to_idx.items()}
        for q_emb, q_lbl, g_c in [(emb2, lbl2, c1), (emb1, lbl1, c2)]:
            keys = sorted(g_c.keys())
            c_mat = np.stack([g_c[k] for k in keys], axis=0)
            for idx_q in np.where(q_lbl == ta_lbl)[0]:
                sims = q_emb[idx_q] @ c_mat.T
                pred_name = id_names[keys[int(np.argmax(sims))]]
                confusion_ta[pred_name] = confusion_ta.get(pred_name, 0) + 1

    cam_engine = MetricGradCAM(model)
    rows: list[dict] = []
    tiles_by_group: dict[str, list[np.ndarray]] = {"unseen": [], "stress": [], "tortoise_A": []}

    # Helper to iterate requested directions (default: both 1->2 and 2->1)
    try:
        for direction, q_recs, q_embs, q_lbls, g_cents in [
            ("1->2", sec2_recs, emb2, lbl2, c1),
            ("2->1", sec1_recs, emb1, lbl1, c2),
        ]:
            if direction not in directions:
                continue
            # Track how many montage tiles we took per identity
            seen_montage: dict[str, int] = {}
            for i, rec in enumerate(q_recs):
                is_stress = rec.identity in STRESS_IDS
                is_ta = rec.identity == "tortoise_A"
                if (
                    directions == ("1->2",)
                    and save_montages
                    and (
                        (montage_ids is not None and rec.identity not in montage_ids and not is_ta and not is_stress)
                        or seen_montage.get(rec.identity, 0) >= max_per_id_montage
                    )
                ):
                    continue
                lbl = int(q_lbls[i])
                pos_c_np = g_cents[lbl]
                # Hardest wrong identity centroid
                best_neg_lbl = None
                best_neg_sim = -2.0
                for other_lbl, other_c in g_cents.items():
                    if other_lbl == lbl:
                        continue
                    s = float(q_embs[i] @ other_c)
                    if s > best_neg_sim:
                        best_neg_sim = s
                        best_neg_lbl = other_lbl
                neg_c_np = g_cents[best_neg_lbl] if best_neg_lbl is not None else None
                pos_c = torch.from_numpy(pos_c_np).to(device)
                neg_c = torch.from_numpy(neg_c_np).to(device) if neg_c_np is not None else None

                rgb_lb, tensor, body_lb, tag_lb, valid_lb = _preprocess_record(rec, img_size=img_size)
                tensor = tensor.to(device)
                cam_pos, pos_sim, _ = cam_engine.compute(tensor, pos_c, neg_centroid=None)
                if neg_c is not None:
                    cam_margin, _, neg_sim = cam_engine.compute(tensor, pos_c, neg_centroid=neg_c)
                else:
                    cam_margin, neg_sim = cam_pos, None

                is_stress = rec.identity in STRESS_IDS
                is_ta = rec.identity == "tortoise_A"
                group = "tortoise_A" if is_ta else ("stress" if is_stress else "unseen")
                correct_proto = (neg_sim is None) or (pos_sim >= neg_sim)

                row: dict = {
                    "run": run_label,
                    "fold": fold_label,
                    "direction": direction,
                    "group": group,
                    "identity": rec.identity,
                    "filename": rec.filename,
                    "is_multidot": int(rec.identity in MULTI_DOT_IDS),
                    "pos_sim": round(pos_sim, 5),
                    "neg_sim": round(neg_sim, 5) if neg_sim is not None else None,
                    "correct_proto": int(correct_proto),
                }

                if body_lb is not None:
                    row.update(_soptom_region_stats(cam_pos, body_lb, tag_lb))
                    m_stats = _soptom_region_stats(cam_margin, body_lb, tag_lb)
                    row.update({f"margin_{k}": v for k, v in m_stats.items()})
                elif is_ta:
                    row.update(_tortoise_a_region_stats(cam_pos, rgb_lb, valid_lb))
                    m_stats = _tortoise_a_region_stats(cam_margin, rgb_lb, valid_lb)
                    row.update({f"margin_{k}": v for k, v in m_stats.items()})
                rows.append(row)

                want_montage = (
                    save_montages
                    and out_dir is not None
                    and direction == "1->2"
                    and (montage_ids is None or rec.identity in montage_ids or is_ta or is_stress)
                    and seen_montage.get(rec.identity, 0) < max_per_id_montage
                )
                if want_montage:
                    seen_montage[rec.identity] = seen_montage.get(rec.identity, 0) + 1
                    status = "OK" if correct_proto else "ERR"
                    if body_lb is not None:
                        sub = (
                            f"pos={pos_sim:.2f} neg={neg_sim:.2f} [{status}] | "
                            f"clean={row['clean_energy']*100:.0f}% tag={row['tag_energy']*100:.0f}% "
                            f"bg={row['bg_energy']*100:.0f}% (dens c/t={row['clean_density']:.2f}/{row['tag_density']:.2f})"
                        )
                    else:
                        sub = (
                            f"pos={pos_sim:.2f} neg={neg_sim:.2f} [{status}] | "
                            f"core={row['core_energy']*100:.0f}% border={row['border_energy']*100:.0f}% "
                            f"grass={row['grass_energy']*100:.0f}% (dens g={row['grass_density']:.2f})"
                        )
                    title = f"{run_label} {fold_label} | {rec.identity}/{rec.filename}"
                    tiles_by_group[group].append(_draw_tile(rgb_lb, cam_pos, cam_margin, title, sub))
    finally:
        cam_engine.close()

    if save_montages and out_dir is not None:
        for grp, tiles in tiles_by_group.items():
            if tiles:
                cols = 1 if len(tiles) <= 2 else 2
                _save_montage(tiles, out_dir / f"{run_label}_{fold_label}_{grp}.png", cols=cols)

    return rows, {"tortoise_A_proto_confusion": confusion_ta}


def _summarize_rows(rows: list[dict]) -> dict:
    """Aggregate Grad-CAM attribution metrics by (run, group)."""
    summary: dict = {}
    runs = sorted({r["run"] for r in rows})
    for run in runs:
        run_rows = [r for r in rows if r["run"] == run]
        summary[run] = {}
        for grp in ["unseen", "stress", "tortoise_A"]:
            grows = [r for r in run_rows if r["group"] == grp]
            if not grows:
                continue
            entry: dict = {
                "n_eval_samples": len(grows),
                "proto_acc": float(np.mean([r["correct_proto"] for r in grows])),
                "pos_sim_mean": float(np.mean([r["pos_sim"] for r in grows])),
                "neg_sim_mean": float(
                    np.mean([r["neg_sim"] for r in grows if r["neg_sim"] is not None])
                ),
            }
            if grp in ("unseen", "stress"):
                for k in [
                    "clean_energy", "clean_density", "clean_area",
                    "tag_energy", "tag_density", "tag_area",
                    "bg_energy", "bg_density", "bg_area",
                    "margin_clean_energy", "margin_clean_density",
                    "margin_tag_energy", "margin_tag_density",
                    "margin_bg_energy", "margin_bg_density",
                ]:
                    entry[k] = float(np.mean([r[k] for r in grows]))
                # Subset of images that actually have tag pixels
                with_tag = [r for r in grows if r["tag_area"] > 0]
                if with_tag:
                    entry["tag_only_n"] = len(with_tag)
                    entry["tag_only_tag_density"] = float(np.mean([r["tag_density"] for r in with_tag]))
                    entry["tag_only_clean_density"] = float(np.mean([r["clean_density"] for r in with_tag]))
                    entry["tag_only_tag_energy"] = float(np.mean([r["tag_energy"] for r in with_tag]))
                    entry["tag_only_margin_tag_density"] = float(
                        np.mean([r["margin_tag_density"] for r in with_tag])
                    )
                    entry["tag_only_margin_clean_density"] = float(
                        np.mean([r["margin_clean_density"] for r in with_tag])
                    )
                if grp == "unseen":
                    md = [r for r in grows if r["is_multidot"] == 1]
                    nm = [r for r in grows if r["is_multidot"] == 0]
                    if md and nm:
                        entry["multidot_vs_other"] = {
                            "multidot_n": len(md),
                            "multidot_clean_energy": float(np.mean([r["clean_energy"] for r in md])),
                            "multidot_tag_energy": float(np.mean([r["tag_energy"] for r in md])),
                            "multidot_tag_density": float(np.mean([r["tag_density"] for r in md])),
                            "multidot_clean_density": float(np.mean([r["clean_density"] for r in md])),
                            "other_n": len(nm),
                            "other_clean_energy": float(np.mean([r["clean_energy"] for r in nm])),
                            "other_tag_energy": float(np.mean([r["tag_energy"] for r in nm])),
                            "other_tag_density": float(np.mean([r["tag_density"] for r in nm])),
                            "other_clean_density": float(np.mean([r["clean_density"] for r in nm])),
                        }
            else:
                for k in [
                    "core_energy", "core_density", "core_area",
                    "border_energy", "border_density", "border_area",
                    "pad_energy", "pad_density", "pad_area",
                    "grass_energy", "grass_density", "grass_area",
                    "nongrass_energy", "nongrass_density", "nongrass_area",
                    "margin_core_energy", "margin_core_density",
                    "margin_border_energy", "margin_border_density",
                    "margin_grass_energy", "margin_grass_density",
                    "margin_nongrass_energy", "margin_nongrass_density",
                ]:
                    entry[k] = float(np.mean([r[k] for r in grows]))
            summary[run][grp] = entry
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run metric-learning Grad-CAM audit.")
    parser.add_argument(
        "--runs",
        nargs="+",
        default=[
            "reid_mobilenetv2_triplet_baseline",
            "reid_resnet18_triplet_baseline",
            "reid_mobilenetv2_supcon_baseline",
            "reid_resnet18_supcon_baseline",
        ],
    )
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--include-zeroshot", action="store_true")
    parser.add_argument("--montage-fold", type=int, default=0, help="Fold index to render PNG montages.")
    parser.add_argument("--montage-all-folds", action="store_true", help="Render montages for every requested fold in separate fold_<k>/ subfolders.")
    parser.add_argument("--montage-only", action="store_true", help="Fast mode: compute Grad-CAM only for the rendered 1->2 montage tiles (skips summary/CSV).")
    parser.add_argument("--montage-max-per-id", type=int, default=2)
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "artifacts/runs")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts/runs/reid_gradcam")
    parser.add_argument("--final-dir", type=Path, default=REPO_ROOT / "photo/re-id_work/06_final")
    parser.add_argument("--gallery-dir", type=Path, default=REPO_ROOT / "photo/gallery/tortoise_A/selected")
    parser.add_argument("--splits-doc", type=Path, default=REPO_ROOT / "docs/reid-gallery-query-splits.md")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = _resolve_device(args.device)
    split_rules = parse_session_splits_md(args.splits_doc)
    soptom = load_soptom_records(args.final_dir)
    tortoise_a = load_flat_identity_records(args.gallery_dir, "tortoise_A")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    montage_dir = args.out_dir / "montages"

    all_rows: list[dict] = []
    confusions: dict[str, dict] = {}

    if args.include_zeroshot:
        for bb in ["mobilenet_v2", "resnet18"]:
            run_label = f"zeroshot_{bb}"
            print(f"[Grad-CAM] {run_label} ...")
            model = ZeroShotBackbone(backbone_name=bb, pretrained=True).to(device)
            # Evaluate on fold 0 unseen SOPTOM + stress + tortoise_A for clean apples-to-apples comparison
            ref_ckpt = args.runs_root / "reid_mobilenetv2_triplet_baseline" / "fold_0" / "best.pt"
            ckpt_meta = torch.load(str(ref_ckpt), map_location="cpu", weights_only=False)
            eval_ids = sorted(set(ckpt_meta["test_ids"]) | set(STRESS_IDS))
            eval_recs = {k: soptom[k] for k in eval_ids}
            eval_recs["tortoise_A"] = tortoise_a
            rows, extra = analyze_checkpoint(
                model=model,
                run_label=run_label,
                fold_label="fold_0_ref",
                eval_records=eval_recs,
                split_rules=split_rules,
                device=device,
                img_size=args.img_size,
                out_dir=montage_dir,
                save_montages=True,
                max_per_id_montage=args.montage_max_per_id,
            )
            all_rows.extend(rows)
            confusions[f"{run_label}/fold_0_ref"] = extra["tortoise_A_proto_confusion"]

    for run_name in args.runs:
        run_dir = args.runs_root / run_name
        for f in args.folds:
            ckpt_path = run_dir / f"fold_{f}" / "best.pt"
            if not ckpt_path.is_file():
                print(f"[WARN] Missing checkpoint: {ckpt_path}")
                continue
            model, ckpt = _load_model_from_checkpoint(ckpt_path, device)
            eval_ids = sorted(set(ckpt["test_ids"]) | set(STRESS_IDS))
            eval_recs = {k: soptom[k] for k in eval_ids}
            eval_recs["tortoise_A"] = tortoise_a
            save_m = args.montage_all_folds or (f == args.montage_fold)
            fold_montage_dir = (montage_dir / f"fold_{f}") if args.montage_all_folds else montage_dir
            dirs = ("1->2",) if args.montage_only else ("1->2", "2->1")
            print(f"[Grad-CAM] {run_name} fold_{f} (montage={save_m}, dir={fold_montage_dir}) ...")
            rows, extra = analyze_checkpoint(
                model=model,
                run_label=run_name,
                fold_label=f"fold_{f}",
                eval_records=eval_recs,
                split_rules=split_rules,
                device=device,
                img_size=int(ckpt.get("img_size", args.img_size)),
                out_dir=fold_montage_dir,
                save_montages=save_m,
                max_per_id_montage=args.montage_max_per_id,
                directions=dirs,
            )
            all_rows.extend(rows)
            confusions[f"{run_name}/fold_{f}"] = extra["tortoise_A_proto_confusion"]

    if args.montage_only:
        print(f"\nSaved montages only to: {montage_dir}")
        return

    summary = _summarize_rows(all_rows)

    # Save CSV
    csv_path = args.out_dir / "gradcam_per_image.csv"
    all_keys: list[str] = []
    for r in all_rows:
        for k in r.keys():
            if k not in all_keys:
                all_keys.append(k)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=all_keys)
        writer.writeheader()
        for r in all_rows:
            writer.writerow(r)

    report = {
        "summary": summary,
        "tortoise_A_proto_confusion": confusions,
    }
    json_path = args.out_dir / "gradcam_summary.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Pretty console summary
    print("\n=== Grad-CAM Attribution Summary ===")
    for run, groups in summary.items():
        print(f"\n[{run}]")
        for grp in ["unseen", "stress"]:
            if grp in groups:
                g = groups[grp]
                tag_d = g.get("tag_only_tag_density", g["tag_density"])
                cln_d = g.get("tag_only_clean_density", g["clean_density"])
                print(
                    f"  {grp:8s} (n={g['n_eval_samples']:4d}, proto={g['proto_acc']*100:5.1f}%) | "
                    f"pos CAM energy: clean={g['clean_energy']*100:4.1f}% tag={g['tag_energy']*100:4.1f}% bg={g['bg_energy']*100:4.1f}% | "
                    f"dens(tag-imgs): clean={cln_d:.2f} tag={tag_d:.2f} bg={g['bg_density']:.2f}"
                )
        if "tortoise_A" in groups:
            g = groups["tortoise_A"]
            print(
                f"  tortoise_A (n={g['n_eval_samples']:4d}, proto={g['proto_acc']*100:5.1f}%) | "
                f"pos CAM energy: core={g['core_energy']*100:4.1f}% border={g['border_energy']*100:4.1f}% pad={g['pad_energy']*100:4.1f}% | "
                f"grass={g['grass_energy']*100:4.1f}% (area={g['grass_area']*100:4.1f}%, dens={g['grass_density']:.2f})"
            )
            print(
                f"           margin CAM energy: core={g['margin_core_energy']*100:4.1f}% border={g['margin_border_energy']*100:4.1f}% "
                f"grass={g['margin_grass_energy']*100:4.1f}% (dens={g['margin_grass_density']:.2f})"
            )
    print(f"\nSaved summary: {json_path}")
    print(f"Saved per-image CSV: {csv_path}")
    print(f"Saved montages: {montage_dir}")


if __name__ == "__main__":
    main()
