import os
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from lightshift.data.loading import normalize
from lightshift.features.extractor import DINOV2_ENV, DinoExtractor, Extractor, make_extractor


@pytest.fixture(scope="module")
def extractor():
    return Extractor(device="cpu", pretrained=False)


@pytest.fixture(scope="module")
def images():
    return torch.rand(2, 3, 224, 224, generator=torch.Generator().manual_seed(0))


def test_layer_shapes_and_order(extractor, images):
    o = extractor(images)
    assert list(o) == ["layer2", "layer3"]
    assert o["layer2"].shape == (2, 512, 28, 28)
    assert o["layer3"].shape == (2, 1024, 14, 14)
    assert not o["layer2"].requires_grad


def test_backbone_is_frozen_and_in_eval_mode(extractor, images):
    assert not extractor.model.training
    assert not any(p.requires_grad for p in extractor.model.parameters())
    assert torch.equal(extractor(images)["layer3"], extractor(images)["layer3"])


def test_inputs_are_imagenet_normalised(extractor, images):
    m = extractor.model
    x = m.maxpool(m.relu(m.bn1(m.conv1(normalize(images)))))
    assert torch.allclose(extractor(images)["layer2"], m.layer2(m.layer1(x)), atol=1e-5)


def test_each_image_is_processed_independently(extractor, images):
    a = extractor(images[:1])["layer2"]
    assert torch.allclose(a, extractor(images)["layer2"][:1], atol=1e-4)


def test_single_layer():
    o = Extractor(layers=("layer2",), device="cpu", pretrained=False)(torch.rand(1, 3, 64, 64))
    assert list(o) == ["layer2"] and o["layer2"].shape == (1, 512, 8, 8)


@pytest.mark.parametrize("layers", [(), ("layer9",)])
def test_invalid_layers_are_rejected(layers):
    with pytest.raises(ValueError, match="Couches invalides"):
        Extractor(layers=layers, device="cpu", pretrained=False)


def test_input_sizes_are_declared(extractor):
    assert (extractor.resize, extractor.crop) == (256, 224)
    assert (DinoExtractor.resize, DinoExtractor.crop) == (512, 448)


def test_unknown_backbone_is_rejected():
    with pytest.raises(ValueError, match="Backbone inconnu"):
        make_extractor("resnet9000")


def test_missing_dinov2_code_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="DINOv2 introuvable"):
        DinoExtractor(device="cpu", weights_dir=tmp_path)


_FAKE = """
import torch

class _M(torch.nn.Module):
    patch_size = 14

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Linear(3 * 14 * 14, 384)

    def forward_features(self, x):
        b = x.shape[0]
        u = torch.nn.functional.unfold(x, 14, stride=14).transpose(1, 2)
        return {"x_norm_patchtokens": self.w(u)}

def dinov2_vits14(pretrained=True):
    return _M()
"""


def test_dino_tokens_become_a_map(tmp_path, monkeypatch):
    hb = tmp_path / "dinov2" / "hub"
    hb.mkdir(parents=True)
    (tmp_path / "dinov2" / "__init__.py").write_text("", encoding="utf-8")
    (hb / "__init__.py").write_text("", encoding="utf-8")
    (hb / "backbones.py").write_text(textwrap.dedent(_FAKE), encoding="utf-8")
    for k in [k for k in sys.modules if k == "dinov2" or k.startswith("dinov2.")]:
        monkeypatch.delitem(sys.modules, k)
    monkeypatch.setattr(sys, "path", list(sys.path))
    ex = DinoExtractor(device="cpu", pretrained=False, weights_dir=tmp_path)
    x = torch.rand(2, 3, 448, 448)
    o = ex(x)
    assert list(o) == ["last"] and o["last"].shape == (2, 384, 32, 32)
    # Le token du patch (i, j) se retrouve à la position (i, j) de la carte.
    tk = ex.model.forward_features(normalize(x))["x_norm_patchtokens"]
    assert torch.allclose(o["last"][:, :, 1, 2], tk[:, 1 * 32 + 2])
    assert not any(p.requires_grad for p in ex.model.parameters())
    with pytest.raises(ValueError, match="multiple"):
        ex(torch.rand(1, 3, 450, 448))
    for k in [k for k in sys.modules if k == "dinov2" or k.startswith("dinov2.")]:
        monkeypatch.delitem(sys.modules, k)


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get(DINOV2_ENV), reason=f"{DINOV2_ENV} non défini")
def test_real_dinov2_weights_load():
    ex = DinoExtractor(device="cpu", weights_dir=Path(os.environ[DINOV2_ENV]))
    o = ex(torch.rand(1, 3, 448, 448))
    assert o["last"].shape == (1, 384, 32, 32) and torch.isfinite(o["last"]).all()
