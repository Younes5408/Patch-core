import numpy as np
import torch
from PIL import Image

from lightshift.data.loading import IMAGENET_MEAN, IMAGENET_STD, load_image, load_mask, normalize
from lightshift.data.mvtec import index_category


def test_image_shape_type_and_range(toy_root):
    im = load_image(index_category(toy_root, "toy")[0].path)
    assert im.shape == (3, 224, 224) and im.dtype == torch.float32
    assert 0 <= im.min() and im.max() <= 1


def test_larger_input_size(toy_root):
    im = load_image(index_category(toy_root, "toy")[0].path, 512, 448)
    assert im.shape == (3, 448, 448)


def test_grayscale_image_gets_three_identical_channels(tmp_path):
    p = tmp_path / "gray.png"
    Image.fromarray(np.arange(300 * 300, dtype=np.uint32).reshape(300, 300).astype(np.uint8)).save(p)
    im = load_image(p)
    assert im.shape == (3, 224, 224)
    assert torch.equal(im[0], im[1]) and torch.equal(im[1], im[2])


def test_non_square_image_is_cropped_to_square(tmp_path):
    p = tmp_path / "wide.png"
    Image.fromarray(np.zeros((300, 500, 3), dtype=np.uint8)).save(p)
    assert load_image(p).shape == (3, 224, 224)


def test_mask_is_boolean_and_aligned_with_the_defect(toy_root):
    df = next(s for s in index_category(toy_root, "toy") if s.label == 1)
    im, mk = load_image(df.path), load_mask(df.mask_path)
    assert mk.shape == (224, 224) and mk.dtype == torch.bool
    assert int(mk.sum()) == 48 * 48
    assert im[0][mk].mean() > 0.8 and im[1][mk].mean() < 0.2
    assert im[0][~mk].mean() < 0.7


def test_mask_is_binarised_at_one_half(tmp_path):
    v = np.zeros((256, 256), dtype=np.uint8)
    v[40:80, 40:80] = 100  # 0,39 : sous le seuil
    v[120:160, 120:160] = 200  # 0,78 : au-dessus
    p = tmp_path / "soft_mask.png"
    Image.fromarray(v).save(p)
    mk = load_mask(p)
    assert int(mk.sum()) == 40 * 40
    assert mk[104:144, 104:144].all() and not mk[24:64, 24:64].any()


def test_missing_mask_path_gives_empty_mask():
    mk = load_mask(None)
    assert mk.shape == (224, 224) and not mk.any()


def test_normalize_uses_imagenet_statistics():
    o = normalize(torch.zeros(2, 3, 4, 4))
    ex = torch.tensor([-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)])
    assert o.shape == (2, 3, 4, 4)
    assert torch.allclose(o[0, :, 0, 0], ex)
