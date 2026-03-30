from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50


BACKBONES = {
    "resnet18": (resnet18, ResNet18_Weights.IMAGENET1K_V1, 512, {"layer3": 256, "layer4": 512, "avgpool": 512}),
    "resnet50": (resnet50, ResNet50_Weights.IMAGENET1K_V2, 2048, {"layer3": 1024, "layer4": 2048, "avgpool": 2048}),
}


@dataclass(frozen=True)
class EncoderConfig:
    backbone_name: str = "resnet50"
    weights: str = "random"


class ResNetEncoder(nn.Module):
    def __init__(self, backbone_name: str = "resnet50", weights: str = "random"):
        super().__init__()
        if backbone_name not in BACKBONES:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        constructor, imagenet_weights, feature_dim, stage_dims = BACKBONES[backbone_name]
        resolved_weights = imagenet_weights if weights == "imagenet" else None
        self.backbone = constructor(weights=resolved_weights)
        self.backbone.fc = nn.Identity()
        self.backbone_name = backbone_name
        self.feature_dim = feature_dim
        self.stage_dims = stage_dims
        self.init_weights = weights

    def forward_features(self, x: torch.Tensor, stage: str = "avgpool") -> torch.Tensor:
        if stage not in self.stage_dims:
            raise ValueError(f"Unsupported feature stage '{stage}'. Expected one of {sorted(self.stage_dims)}")

        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        if stage == "layer3":
            return x

        x = self.backbone.layer4(x)
        if stage == "layer4":
            return x

        x = self.backbone.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x, stage="avgpool")


class SimCLR(nn.Module):
    def __init__(
        self,
        backbone_name: str = "resnet50",
        projection_dim: int = 128,
        hidden_dim: int = 512,
        weights: str = "random",
    ):
        super().__init__()
        self.encoder = ResNetEncoder(backbone_name=backbone_name, weights=weights)
        self.projector = nn.Sequential(
            nn.Linear(self.encoder.feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, projection_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        z = self.projector(h)
        return h, F.normalize(z, dim=1)


def build_resnet_encoder(backbone_name: str = "resnet50", weights: str = "random") -> ResNetEncoder:
    return ResNetEncoder(backbone_name=backbone_name, weights=weights)


def load_encoder_checkpoint(
    encoder: ResNetEncoder,
    checkpoint_path: str,
    device: torch.device | str = "cpu",
    strict: bool = True,
) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "encoder_state_dict" in checkpoint:
        state_dict = checkpoint["encoder_state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model_state_dict = checkpoint["model_state_dict"]
        state_dict = {
            key.removeprefix("encoder."): value
            for key, value in model_state_dict.items()
            if key.startswith("encoder.")
        }
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
    else:
        raise ValueError(f"Unsupported checkpoint format in {checkpoint_path}")

    encoder.load_state_dict(state_dict, strict=strict)
    return checkpoint if isinstance(checkpoint, dict) else {}
