import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import ndimage

from lightshift.patchcore.memory import MemoryBank, anomaly_maps, image_scores


def _bank(m=400, d=64, seed=0):
    return torch.randn(m, d, generator=torch.Generator().manual_seed(seed)) * 3


def test_bank_members_are_at_distance_zero():
    bank = _bank()
    assert MemoryBank(bank).patch_scores(bank[:50]).abs().max() < 1e-4


def test_matches_brute_force_nearest_neighbour():
    bank, queries = _bank(), _bank(120, seed=1)
    expected = torch.cdist(queries.double(), bank.double()).min(dim=1).values.float()
    assert torch.allclose(MemoryBank(bank).patch_scores(queries), expected, atol=1e-4)


def test_chunking_does_not_change_scores():
    bank, queries = _bank(), _bank(120, seed=1)
    memory = MemoryBank(bank)
    assert torch.allclose(memory.patch_scores(queries, max_elems=400), memory.patch_scores(queries), atol=1e-5)


def test_length_and_validation():
    assert len(MemoryBank(_bank(7))) == 7
    with pytest.raises(ValueError, match="Banque attendue"):
        MemoryBank(torch.empty(0, 8))
    with pytest.raises(ValueError, match="Banque attendue"):
        MemoryBank(torch.zeros(8))


def test_image_score_is_the_maximum_patch_score():
    patch = torch.tensor([[0.1, 0.9, 0.3], [0.2, 0.2, 0.5]])
    assert torch.equal(image_scores(patch), torch.tensor([0.9, 0.5]))


def test_anomaly_map_shape_and_peak_location():
    patch = torch.zeros(2, 16)
    patch[0, 1 * 4 + 2] = 1.0
    maps = anomaly_maps(patch, grid=(4, 4), out_size=224, sigma=4.0)
    assert maps.shape == (2, 224, 224) and maps.dtype == np.float32
    row, col = np.unravel_index(maps[0].argmax(), maps[0].shape)
    assert abs(row - 84) <= 2 and abs(col - 140) <= 2
    assert maps[0].min() >= 0 and np.all(maps[1] == 0)


def test_anomaly_map_is_bilinear_upsampling_then_gaussian_sigma_4():
    patch = torch.rand(2, 16, generator=torch.Generator().manual_seed(0))
    upsampled = F.interpolate(patch.reshape(2, 1, 4, 4), size=(64, 64), mode="bilinear", align_corners=False)
    upsampled = upsampled[:, 0].numpy()
    expected = np.stack([ndimage.gaussian_filter(m, sigma=4.0) for m in upsampled])
    assert np.allclose(anomaly_maps(patch, grid=(4, 4), out_size=64), expected, atol=1e-6)
    assert not np.allclose(expected, upsampled, atol=1e-3)


def test_constant_scores_give_a_constant_map():
    maps = anomaly_maps(torch.full((1, 16), 2.5), grid=(4, 4), out_size=64)
    assert np.allclose(maps, 2.5, atol=1e-5)
