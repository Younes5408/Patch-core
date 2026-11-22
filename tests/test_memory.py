import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import ndimage

from lightshift.patchcore.memory import MemoryBank, anomaly_maps, image_scores


def _bank(m=400, d=64, seed=0):
    return torch.randn(m, d, generator=torch.Generator().manual_seed(seed)) * 3


def test_bank_members_are_at_distance_zero():
    bk = _bank()
    assert MemoryBank(bk).patch_scores(bk[:50]).abs().max() < 1e-4


def test_matches_brute_force_nearest_neighbour():
    bk, q = _bank(), _bank(120, seed=1)
    ex = torch.cdist(q.double(), bk.double()).min(dim=1).values.float()
    assert torch.allclose(MemoryBank(bk).patch_scores(q), ex, atol=1e-4)


def test_chunking_does_not_change_scores():
    bk, q = _bank(), _bank(120, seed=1)
    mb = MemoryBank(bk)
    assert torch.allclose(mb.patch_scores(q, max_elems=400), mb.patch_scores(q), atol=1e-5)


def test_length_and_validation():
    assert len(MemoryBank(_bank(7))) == 7
    with pytest.raises(ValueError, match="Banque attendue"):
        MemoryBank(torch.empty(0, 8))
    with pytest.raises(ValueError, match="Banque attendue"):
        MemoryBank(torch.zeros(8))


def test_image_score_is_the_maximum_patch_score():
    p = torch.tensor([[0.1, 0.9, 0.3], [0.2, 0.2, 0.5]])
    assert torch.equal(image_scores(p), torch.tensor([0.9, 0.5]))


def test_anomaly_map_shape_and_peak_location():
    p = torch.zeros(2, 16)
    p[0, 1 * 4 + 2] = 1.0
    mp = anomaly_maps(p, grid=(4, 4), out_size=224, sigma=4.0)
    assert mp.shape == (2, 224, 224) and mp.dtype == np.float32
    r, c = np.unravel_index(mp[0].argmax(), mp[0].shape)
    assert abs(r - 84) <= 2 and abs(c - 140) <= 2
    assert mp[0].min() >= 0 and np.all(mp[1] == 0)


def test_anomaly_map_is_bilinear_upsampling_then_gaussian_sigma_4():
    p = torch.rand(2, 16, generator=torch.Generator().manual_seed(0))
    up = F.interpolate(p.reshape(2, 1, 4, 4), size=(64, 64), mode="bilinear", align_corners=False)[:, 0].numpy()
    ex = np.stack([ndimage.gaussian_filter(m, sigma=4.0) for m in up])
    assert np.allclose(anomaly_maps(p, grid=(4, 4), out_size=64), ex, atol=1e-6)
    assert not np.allclose(ex, up, atol=1e-3)


def test_constant_scores_give_a_constant_map():
    assert np.allclose(anomaly_maps(torch.full((1, 16), 2.5), grid=(4, 4), out_size=64), 2.5, atol=1e-5)
