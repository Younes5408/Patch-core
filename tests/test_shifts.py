import pytest
import torch

from lightshift.data.shifts import REFERENCE, Condition, apply_shift, conditions_for, image_seed


@pytest.fixture
def image():
    return torch.rand(3, 32, 40, generator=torch.Generator().manual_seed(0)) * 0.6 + 0.2


def test_condition_sets():
    assert conditions_for("reference") == [REFERENCE]
    test, validation = conditions_for("test"), conditions_for("validation")
    assert len(test) == 16 and len(validation) == 11
    assert test[0] == REFERENCE and validation[0] == REFERENCE
    assert len({c.name for c in test}) == 16
    assert not {c.name for c in test[1:]} & {c.name for c in validation[1:]}
    assert Condition("gamma", 1.5).name == "gamma_1.5" and REFERENCE.name == "reference"
    with pytest.raises(ValueError, match="inconnu"):
        conditions_for("train")


@pytest.mark.parametrize("family,neutral", [
    ("gamma", 1.0), ("brightness", 1.0), ("contrast", 1.0), ("color_temp", 0.0), ("shading", 0.0),
])
def test_neutral_parameter_is_identity(image, family, neutral):
    assert torch.allclose(apply_shift(image, Condition(family, neutral), seed=3), image, atol=1e-6)


def test_reference_is_identity_and_copies(image):
    out = apply_shift(image, REFERENCE)
    assert torch.equal(out, image) and out is not image


def test_output_is_bounded_and_input_untouched(image):
    before = image.clone()
    for condition in conditions_for("test") + conditions_for("validation"):
        out = apply_shift(image, condition, seed=1)
        assert out.shape == image.shape and out.dtype == image.dtype
        assert out.min() >= 0 and out.max() <= 1
    assert torch.equal(image, before)


def test_direction_of_each_family(image):
    assert apply_shift(image, Condition("gamma", 2.0)).mean() < image.mean()
    assert apply_shift(image, Condition("brightness", 1.5)).mean() > image.mean()
    assert apply_shift(image, Condition("contrast", 0.5)).std() < image.std()
    warm = apply_shift(image, Condition("color_temp", 0.2))
    assert warm[0].mean() > image[0].mean() and warm[2].mean() < image[2].mean()
    assert torch.allclose(warm[1], image[1])
    assert apply_shift(image, Condition("shading", 0.5), seed=1).mean() < image.mean()


def test_hand_values_for_each_family():
    image = torch.empty(3, 2, 2)
    image[0], image[1], image[2] = 0.2, 0.4, 0.6  # moyenne globale : 0,4

    def pixel(condition):
        return apply_shift(image, condition)[:, 0, 0].tolist()

    assert pixel(Condition("gamma", 2.0)) == pytest.approx([0.04, 0.16, 0.36], abs=1e-6)
    assert pixel(Condition("brightness", 1.5)) == pytest.approx([0.3, 0.6, 0.9], abs=1e-6)
    assert pixel(Condition("contrast", 0.5)) == pytest.approx([0.3, 0.4, 0.5], abs=1e-6)
    assert pixel(Condition("color_temp", 0.2)) == pytest.approx([0.24, 0.4, 0.48], abs=1e-6)


def test_shading_is_a_normalised_linear_ramp():
    flat = torch.full((3, 33, 41), 0.8)
    out = apply_shift(flat, Condition("shading", 0.5), seed=5)
    assert out.max().item() == pytest.approx(0.8, abs=1e-6)  # la rampe vaut 0 à un coin
    assert out.min().item() == pytest.approx(0.4, abs=1e-6)  # et 1 au coin opposé
    assert out.mean().item() == pytest.approx(0.6, abs=1e-4)  # rampe linéaire : moyenne 1/2
    assert torch.diff(out[0], n=2, dim=0).abs().max() < 1e-5
    assert torch.diff(out[0], n=2, dim=1).abs().max() < 1e-5


def test_brightness_saturates_at_one():
    bright = torch.full((3, 4, 4), 0.8)
    assert torch.equal(apply_shift(bright, Condition("brightness", 2.0)), torch.ones(3, 4, 4))


def test_shading_depends_only_on_seed(image):
    condition = Condition("shading", 0.5)
    assert torch.equal(apply_shift(image, condition, seed=7), apply_shift(image, condition, seed=7))
    assert not torch.equal(apply_shift(image, condition, seed=7), apply_shift(image, condition, seed=8))


def test_image_seed_is_stable_across_processes():
    condition = Condition("shading", 0.5)
    assert image_seed(0, condition, "bottle/test/good/000") == 4198225958720341070
    assert image_seed(0, condition, "bottle/test/good/001") != image_seed(0, condition, "bottle/test/good/000")
    assert image_seed(1, condition, "bottle/test/good/000") != image_seed(0, condition, "bottle/test/good/000")


def test_invalid_inputs(image):
    with pytest.raises(ValueError, match="inconnue"):
        apply_shift(image, Condition("blur", 1.0))
    with pytest.raises(ValueError, match="Image attendue"):
        apply_shift(image[None], REFERENCE)
    with pytest.raises(ValueError, match="Image attendue"):
        apply_shift((image * 255).to(torch.uint8), REFERENCE)
