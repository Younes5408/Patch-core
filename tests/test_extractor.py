import pytest
import torch

from lightshift.data.loading import normalize
from lightshift.features.extractor import Extractor


@pytest.fixture(scope="module")
def extractor():
    return Extractor(device="cpu", pretrained=False)


@pytest.fixture(scope="module")
def images():
    return torch.rand(2, 3, 224, 224, generator=torch.Generator().manual_seed(0))


def test_layer_shapes_and_order(extractor, images):
    out = extractor(images)
    assert list(out) == ["layer2", "layer3"]
    assert out["layer2"].shape == (2, 512, 28, 28)
    assert out["layer3"].shape == (2, 1024, 14, 14)
    assert not out["layer2"].requires_grad


def test_backbone_is_frozen_and_in_eval_mode(extractor, images):
    assert not extractor.model.training
    assert not any(p.requires_grad for p in extractor.model.parameters())
    assert torch.equal(extractor(images)["layer3"], extractor(images)["layer3"])


def test_inputs_are_imagenet_normalised(extractor, images):
    model = extractor.model
    x = normalize(images)
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    expected = model.layer2(model.layer1(x))
    assert torch.allclose(extractor(images)["layer2"], expected, atol=1e-5)


def test_each_image_is_processed_independently(extractor, images):
    alone = extractor(images[:1])["layer2"]
    assert torch.allclose(alone, extractor(images)["layer2"][:1], atol=1e-4)


def test_single_layer():
    out = Extractor(layers=("layer2",), device="cpu", pretrained=False)(torch.rand(1, 3, 64, 64))
    assert list(out) == ["layer2"] and out["layer2"].shape == (1, 512, 8, 8)


@pytest.mark.parametrize("layers", [(), ("layer9",)])
def test_invalid_layers_are_rejected(layers):
    with pytest.raises(ValueError, match="Couches invalides"):
        Extractor(layers=layers, device="cpu", pretrained=False)
