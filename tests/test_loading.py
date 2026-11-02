import numpy as np
import torch
from PIL import Image

from lightshift.data.loading import IMAGENET_MEAN, IMAGENET_STD, load_image, load_mask, normalize
from lightshift.data.mvtec import index_category


def test_image_shape_type_and_range(toy_root):
    sample = index_category(toy_root, "toy")[0]
    image = load_image(sample.path)
    assert image.shape == (3, 224, 224) and image.dtype == torch.float32
    assert 0 <= image.min() and image.max() <= 1


def test_grayscale_image_gets_three_identical_channels(tmp_path):
    path = tmp_path / "gray.png"
    Image.fromarray(np.arange(300 * 300, dtype=np.uint32).reshape(300, 300).astype(np.uint8)).save(path)
    image = load_image(path)
    assert image.shape == (3, 224, 224)
    assert torch.equal(image[0], image[1]) and torch.equal(image[1], image[2])


def test_non_square_image_is_cropped_to_square(tmp_path):
    path = tmp_path / "wide.png"
    Image.fromarray(np.zeros((300, 500, 3), dtype=np.uint8)).save(path)
    assert load_image(path).shape == (3, 224, 224)


def test_mask_is_boolean_and_aligned_with_the_defect(toy_root):
    defect = next(s for s in index_category(toy_root, "toy") if s.label == 1)
    image, mask = load_image(defect.path), load_mask(defect.mask_path)
    assert mask.shape == (224, 224) and mask.dtype == torch.bool
    assert int(mask.sum()) == 48 * 48
    assert image[0][mask].mean() > 0.8 and image[1][mask].mean() < 0.2
    assert image[0][~mask].mean() < 0.7


def test_mask_is_binarised_at_one_half(tmp_path):
    values = np.zeros((256, 256), dtype=np.uint8)
    values[40:80, 40:80] = 100  # 0,39 : sous le seuil
    values[120:160, 120:160] = 200  # 0,78 : au-dessus
    path = tmp_path / "soft_mask.png"
    Image.fromarray(values).save(path)
    mask = load_mask(path)
    assert int(mask.sum()) == 40 * 40
    assert mask[104:144, 104:144].all() and not mask[24:64, 24:64].any()


def test_missing_mask_path_gives_empty_mask():
    mask = load_mask(None)
    assert mask.shape == (224, 224) and not mask.any()


def test_normalize_uses_imagenet_statistics():
    out = normalize(torch.zeros(2, 3, 4, 4))
    expected = torch.tensor([-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)])
    assert out.shape == (2, 3, 4, 4)
    assert torch.allclose(out[0, :, 0, 0], expected)
