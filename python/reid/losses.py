"""Metric learning losses for Stage-2 Re-ID (cosine Batch-Hard Triplet & SupCon)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineBatchHardTripletLoss(nn.Module):
    """Batch-hard triplet margin loss using cosine distance on L2-normalized embeddings."""

    def __init__(self, margin: float = 0.3) -> None:
        super().__init__()
        self.margin = float(margin)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = F.normalize(embeddings, p=2, dim=1)
        sim = emb @ emb.t()
        dist = (1.0 - sim).clamp(min=0.0, max=2.0)

        labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
        eye = torch.eye(labels.size(0), dtype=torch.bool, device=labels.device)
        pos_mask = labels_eq & ~eye
        neg_mask = ~labels_eq

        # Hardest positive per anchor (max distance among same-identity samples).
        neg_inf = torch.tensor(-1e6, dtype=dist.dtype, device=dist.device)
        pos_inf = torch.tensor(1e6, dtype=dist.dtype, device=dist.device)

        hardest_pos = dist.masked_fill(~pos_mask, neg_inf).max(dim=1).values
        # Hardest negative per anchor (min distance among different-identity samples).
        hardest_neg = dist.masked_fill(~neg_mask, pos_inf).min(dim=1).values

        valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
        if not valid.any():
            return emb.sum() * 0.0

        losses = F.relu(hardest_pos[valid] - hardest_neg[valid] + self.margin)
        return losses.mean()


class SupervisedContrastiveLoss(nn.Module):
    """Supervised contrastive loss (SupCon) on L2-normalized embeddings."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = F.normalize(embeddings, p=2, dim=1)
        n = emb.size(0)
        device = emb.device

        logits = (emb @ emb.t()) / self.temperature
        eye = torch.eye(n, dtype=torch.bool, device=device)
        # Numerical stability: subtract per-row max over non-self entries.
        logits_masked = logits.masked_fill(eye, -1e9)
        logits_max = logits_masked.max(dim=1, keepdim=True).values.detach()
        logits = logits - logits_max

        exp_logits = torch.exp(logits).masked_fill(eye, 0.0)
        denom = exp_logits.sum(dim=1, keepdim=True).clamp(min=1e-12)
        log_prob = logits - torch.log(denom)

        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
        pos_counts = pos_mask.sum(dim=1)
        valid = pos_counts > 0
        if not valid.any():
            return emb.sum() * 0.0

        mean_log_prob_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_counts.clamp(min=1)
        return -mean_log_prob_pos[valid].mean()


def build_loss(loss_cfg: dict) -> nn.Module:
    """Instantiate configured Re-ID loss module."""
    loss_type = str(loss_cfg.get("type", "triplet")).lower().strip()
    if loss_type == "triplet":
        return CosineBatchHardTripletLoss(margin=float(loss_cfg.get("margin", 0.3)))
    if loss_type == "supcon":
        return SupervisedContrastiveLoss(temperature=float(loss_cfg.get("temperature", 0.07)))
    raise ValueError(f"Unsupported loss type '{loss_type}'. Expected 'triplet' or 'supcon'.")
