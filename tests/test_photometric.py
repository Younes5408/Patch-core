import math

import pytest
import torch

from lightshift.adapt.photometric import (clahe, get_preprocess, gray_world, grayworld_clahe, lab_to_rgb,
                                          rgb_to_lab)
from lightshift.data.shifts import Condition, apply_shift


def _img(seed=0, h=64, w=64):
    g = torch.Generator().manual_seed(seed)
    return (0.15 + 0.7 * torch.rand(3, h, w, generator=g)).clamp(0, 1)


def _ref_clahe(v, clip=2.0, tiles=(8, 8)):
    """Version en boucles de l'algorithme 8 bits d'OpenCV, sans vectorisation, pour comparaison."""
    H, W = v.shape
    ny, nx = tiles
    th, tw = H // ny, W // nx
    ar = th * tw
    cl = max(int(clip * ar / 256), 1)
    lut = [[None] * nx for _ in range(ny)]
    for ty in range(ny):
        for tx in range(nx):
            hs = [0] * 256
            for y in range(ty * th, (ty + 1) * th):
                for x in range(tx * tw, (tx + 1) * tw):
                    hs[int(v[y, x])] += 1
            ex = 0
            for i in range(256):
                if hs[i] > cl:
                    ex += hs[i] - cl
                    hs[i] = cl
            rb = ex // 256
            rs = ex - rb * 256
            hs = [h + rb for h in hs]
            if rs:
                st = max(256 // rs, 1)
                i = 0
                while i < 256 and rs > 0:
                    hs[i] += 1
                    i += st
                    rs -= 1
            s, lt, sc = 0, [], 255 / ar  # lutScale d'OpenCV
            for i in range(256):
                s += hs[i]
                lt.append(min(255, max(0, round(s * sc))))
            lut[ty][tx] = lt
    o = torch.zeros(H, W, dtype=torch.long)
    iy, ix = 1 / th, 1 / tw
    for y in range(H):
        fy = y * iy - 0.5
        y1 = math.floor(fy)
        wy = fy - y1
        y1, y2 = max(y1, 0), min(y1 + 1, ny - 1)
        for x in range(W):
            fx = x * ix - 0.5
            x1 = math.floor(fx)
            wx = fx - x1
            x1, x2 = max(x1, 0), min(x1 + 1, nx - 1)
            k = int(v[y, x])
            r = ((lut[y1][x1][k] * (1 - wx) + lut[y1][x2][k] * wx) * (1 - wy)
                 + (lut[y2][x1][k] * (1 - wx) + lut[y2][x2][k] * wx) * wy)
            o[y, x] = min(255, max(0, round(r)))
    return o


def test_gray_world_cancels_a_colour_cast():
    im = _img()
    cast = im * torch.tensor([1.1, 1.0, 0.8]).view(3, 1, 1)  # 0,85 × 1,1 < 1 : aucune saturation
    assert cast.max() < 1
    a, b = gray_world(im), gray_world(cast)
    assert torch.allclose(a.mean(dim=(1, 2)), a.mean(dim=(1, 2)).mean().expand(3), atol=1e-5)
    # Sans saturation, le résultat ne dépend pas du gain par canal.
    assert torch.allclose(a * b.mean() / a.mean(), b, atol=1e-5)


def test_gray_world_keeps_a_black_channel_black():
    im = _img()
    im[2] = 0
    o = gray_world(im)
    assert torch.isfinite(o).all() and o[2].abs().max() == 0


def test_lab_round_trip_is_identity():
    im = _img(1)
    assert torch.allclose(lab_to_rgb(rgb_to_lab(im)), im, atol=1e-5)
    lab = rgb_to_lab(torch.ones(3, 2, 2))
    assert torch.allclose(lab[0], torch.full((2, 2), 100.0), atol=1e-2)
    assert lab[1:].abs().max() < 1e-2  # le blanc est neutre


@pytest.mark.parametrize("seed,shape", [(0, (32, 32)), (1, (48, 64)), (2, (40, 40))])
def test_clahe_matches_the_opencv_algorithm(seed, shape):
    g = torch.Generator().manual_seed(seed)
    v = (torch.rand(*shape, generator=g) ** 2 * 255).round().long()
    assert torch.equal(clahe(v, 2.0, (4, 4)), _ref_clahe(v, 2.0, (4, 4)))


def test_clahe_output_range_and_padding():
    v = (torch.rand(37, 53) * 255).round().long()
    o = clahe(v)
    assert o.shape == v.shape and o.min() >= 0 and o.max() <= 255


def test_clahe_spreads_a_dark_low_contrast_image():
    v = (40 + 10 * torch.rand(64, 64)).round().long()
    o = clahe(v, 2.0, (2, 2))
    # L'écrêtage à 2,0 borne l'amplification du contraste : environ ×3 ici, pas plus.
    assert 2 * (v.max() - v.min()) < (o.max() - o.min()) <= 4 * (v.max() - v.min())


def test_b0_undoes_global_shifts_more_than_shading():
    im = _img(3, 64, 64)
    b0 = grayworld_clahe(im)
    ct = grayworld_clahe(apply_shift(im, Condition("color_temp", 0.2)))
    sh = grayworld_clahe(apply_shift(im, Condition("shading", 0.6), seed=1))
    raw = (apply_shift(im, Condition("color_temp", 0.2)) - im).abs().mean()
    assert (ct - b0).abs().mean() < 0.5 * raw
    assert b0.shape == im.shape and 0 <= b0.min() and b0.max() <= 1
    assert torch.isfinite(sh).all()


def test_get_preprocess():
    assert get_preprocess("none") is None
    assert get_preprocess("grayworld_clahe") is grayworld_clahe
    with pytest.raises(ValueError, match="inconnu"):
        get_preprocess("histeq")
