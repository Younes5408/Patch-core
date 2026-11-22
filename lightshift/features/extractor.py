"""Extraction des cartes de caractéristiques d'un backbone gelé : WideResNet-50 ou DINOv2 ViT-S/14."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

from lightshift.data.loading import normalize

_STAGES = ("layer1", "layer2", "layer3", "layer4")
BACKBONES = ("wrn50", "dinov2_vits14")
# Dossier contenant le code officiel (paquet `dinov2/`) et dinov2_vits14_pretrain.pth : aucun accès
# réseau n'est nécessaire, ce qui permet de tourner dans une session Kaggle sans Internet.
DINOV2_ENV = "LIGHTSHIFT_DINOV2"
_DINOV2_DEFAULT = Path.home() / ".cache" / "lightshift" / "dinov2"


def _dev(device) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


class Extractor:
    """WideResNet-50 ImageNet, configuration de l'article : entrée 224 px, cartes layer2 et layer3."""

    resize, crop = 256, 224

    def __init__(self, layers: tuple[str, ...] = ("layer2", "layer3"),
                 device: torch.device | str | None = None, pretrained: bool = True):
        if not layers or set(layers) - set(_STAGES):
            raise ValueError(f"Couches invalides : {layers}")
        self.layers = tuple(layers)
        self.device = _dev(device)
        w = Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = wide_resnet50_2(weights=w).eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._last = max(self.layers, key=_STAGES.index)

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """images : [B, 3, H, W] dans [0, 1] -> {couche: [B, C, h, w]}, dans l'ordre des étages."""
        m = self.model
        x = normalize(images.to(self.device, dtype=torch.float32))
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        o: dict[str, torch.Tensor] = {}
        for nm in _STAGES:
            x = getattr(m, nm)(x)
            if nm in self.layers:
                o[nm] = x
            if nm == self._last:
                break
        return o


class DinoExtractor:
    """DINOv2 ViT-S/14 auto-supervisé : entrée 448 px, tokens de patch de la dernière couche.

    Les tokens [B, 1024, 384] sont remis en carte [B, 384, 32, 32] sous la clé « last » ; la suite
    du pipeline (agrégation 3 × 3, coreset, kNN) est celle de WideResNet-50, sans changement.
    Le recadrage garde le même champ que WideResNet-50 (448 / 512 = 224 / 256).
    """

    resize, crop = 512, 448

    def __init__(self, device: torch.device | str | None = None, pretrained: bool = True,
                 weights_dir: Path | str | None = None):
        self.device = _dev(device)
        wd = Path(weights_dir or os.environ.get(DINOV2_ENV) or _DINOV2_DEFAULT)
        if not (wd / "dinov2" / "hub" / "backbones.py").is_file():
            raise FileNotFoundError(
                f"Code DINOv2 introuvable dans {wd} : y placer le dépôt facebookresearch/dinov2 "
                f"(dossier dinov2/) et dinov2_vits14_pretrain.pth, ou définir {DINOV2_ENV}"
            )
        if str(wd) not in sys.path:
            sys.path.insert(0, str(wd))
        from dinov2.hub.backbones import dinov2_vits14

        self.model = dinov2_vits14(pretrained=False)
        if pretrained:
            sd = torch.load(wd / "dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True)
            self.model.load_state_dict(sd)
        self.model = self.model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.patch = self.model.patch_size

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """images : [B, 3, H, W] dans [0, 1], H et W multiples de 14 -> {"last": [B, 384, H/14, W/14]}."""
        b, _, h, w = images.shape
        if h % self.patch or w % self.patch:
            raise ValueError(f"Taille {h}x{w} non multiple de {self.patch}")
        x = normalize(images.to(self.device, dtype=torch.float32))
        tk = self.model.forward_features(x)["x_norm_patchtokens"]
        return {"last": tk.transpose(1, 2).reshape(b, -1, h // self.patch, w // self.patch)}


def make_extractor(backbone: str = "wrn50", device: torch.device | str | None = None,
                   pretrained: bool = True):
    if backbone == "wrn50":
        return Extractor(device=device, pretrained=pretrained)
    if backbone == "dinov2_vits14":
        return DinoExtractor(device=device, pretrained=pretrained)
    raise ValueError(f"Backbone inconnu : {backbone!r} (attendu : {', '.join(BACKBONES)})")
