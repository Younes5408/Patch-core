"""Extraction des cartes intermédiaires d'un WideResNet-50 gelé."""
from __future__ import annotations

import torch
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

from lightshift.data.loading import normalize

_STAGES = ("layer1", "layer2", "layer3", "layer4")


class Extractor:
    def __init__(self, layers: tuple[str, ...] = ("layer2", "layer3"),
                 device: torch.device | str | None = None, pretrained: bool = True):
        if not layers or set(layers) - set(_STAGES):
            raise ValueError(f"Couches invalides : {layers}")
        self.layers = tuple(layers)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = wide_resnet50_2(weights=weights).eval().to(self.device)
        for param in self.model.parameters():
            param.requires_grad_(False)
        self._last = max(self.layers, key=_STAGES.index)

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """images : [B, 3, H, W] dans [0, 1] -> {couche: [B, C, h, w]}, dans l'ordre des étages."""
        model = self.model
        x = normalize(images.to(self.device, dtype=torch.float32))
        x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        out: dict[str, torch.Tensor] = {}
        for name in _STAGES:
            x = getattr(model, name)(x)
            if name in self.layers:
                out[name] = x
            if name == self._last:
                break
        return out
