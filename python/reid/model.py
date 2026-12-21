"""Re-ID encoder backbones (MobileNetV2, ResNet18) with BNNeck and L2 normalization."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def _build_backbone(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    """Create a torchvision CNN backbone without its classification head."""
    key = name.lower().strip()
    if key == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        net = models.mobilenet_v2(weights=weights)
        backbone = nn.Sequential(
            net.features,
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(1),
        )
        return backbone, net.last_channel
    if key == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        feat_dim = int(net.fc.in_features)
        backbone = nn.Sequential(
            net.conv1,
            net.bn1,
            net.relu,
            net.maxpool,
            net.layer1,
            net.layer2,
            net.layer3,
            net.layer4,
            net.avgpool,
            nn.Flatten(1),
        )
        return backbone, feat_dim
    raise ValueError(f"Unsupported backbone '{name}'. Expected 'mobilenet_v2' or 'resnet18'.")


class ZeroShotBackbone(nn.Module):
    """Frozen pretrained backbone outputting L2-normalized pooled features."""

    def __init__(self, backbone_name: str = "mobilenet_v2", pretrained: bool = True) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone, self.feat_dim = _build_backbone(backbone_name, pretrained=pretrained)
        self.embedding_dim = self.feat_dim
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return F.normalize(feats, p=2, dim=1)


class TortoiseReIDNet(nn.Module):
    """Stage-2 Re-ID network: CNN backbone -> Linear projection -> BNNeck -> L2 norm."""

    def __init__(
        self,
        backbone_name: str = "mobilenet_v2",
        embedding_dim: int = 128,
        pretrained: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.embedding_dim = int(embedding_dim)
        self.backbone, self.feat_dim = _build_backbone(backbone_name, pretrained=pretrained)

        head_layers: list[nn.Module] = []
        if dropout > 0.0:
            head_layers.append(nn.Dropout(p=float(dropout)))
        if self.embedding_dim != self.feat_dim:
            head_layers.append(nn.Linear(self.feat_dim, self.embedding_dim, bias=False))
        self.head = nn.Sequential(*head_layers) if head_layers else nn.Identity()

        self.bnneck = nn.BatchNorm1d(self.embedding_dim)
        # Standard BNNeck keeps shift bias frozen so features remain centered around origin.
        self.bnneck.bias.requires_grad_(False)
        nn.init.constant_(self.bnneck.weight, 1.0)
        nn.init.constant_(self.bnneck.bias, 0.0)

    def set_backbone_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze backbone parameters (keeping BatchNorm running stats controlled)."""
        for param in self.backbone.parameters():
            param.requires_grad_(not frozen)
        if frozen:
            self.backbone.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        proj = self.head(feats)
        bn_feat = self.bnneck(proj)
        return F.normalize(bn_feat, p=2, dim=1)
