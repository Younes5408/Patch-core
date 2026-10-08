import pytest
import torch

from lightshift.patchcore.coreset import greedy_coreset


def _points(n=600, d=256, seed=0):
    return torch.randn(n, d, generator=torch.Generator().manual_seed(seed))


def test_size_follows_the_budget():
    x = _points()
    assert len(greedy_coreset(x, 0.1, seed=0)) == 60
    assert len(greedy_coreset(x, 0.25, seed=0)) == 150
    assert len(greedy_coreset(x[:5], 0.1, seed=0)) == 1


def test_fraction_one_keeps_everything():
    assert torch.equal(greedy_coreset(_points(20), 1.0, seed=0), torch.arange(20))


def test_deterministic_and_seed_dependent():
    x = _points()
    assert torch.equal(greedy_coreset(x, 0.1, seed=0), greedy_coreset(x, 0.1, seed=0))
    assert not torch.equal(greedy_coreset(x, 0.1, seed=0), greedy_coreset(x, 0.1, seed=1))


def test_indices_are_unique_and_in_range():
    idx = greedy_coreset(_points(), 0.2, seed=0)
    assert idx.dtype == torch.long and len(set(idx.tolist())) == len(idx)
    assert 0 <= int(idx.min()) and int(idx.max()) < 600


def test_duplicate_descriptors_are_never_selected_twice():
    idx = greedy_coreset(torch.ones(50, 8), 0.5, seed=0)
    assert len(idx) == 25 and len(set(idx.tolist())) == 25


def test_isolated_point_is_selected():
    x = torch.cat([_points(200, 16) * 0.1, torch.full((1, 16), 50.0)])
    assert 200 in greedy_coreset(x, 0.05, seed=0).tolist()


def test_covers_better_than_random_sampling():
    x = _points(2000, 16)
    greedy = greedy_coreset(x, 0.05, seed=0)
    random = torch.randperm(2000, generator=torch.Generator().manual_seed(0))[: len(greedy)]

    def radius(idx):
        return float(torch.cdist(x, x[idx]).min(dim=1).values.max())

    assert radius(greedy) < radius(random)


@pytest.mark.parametrize("fraction", [0, -0.1, 1.5])
def test_invalid_fraction_is_rejected(fraction):
    with pytest.raises(ValueError, match="Fraction"):
        greedy_coreset(_points(20), fraction, seed=0)


def test_empty_input_is_rejected():
    with pytest.raises(ValueError, match="Aucun descripteur"):
        greedy_coreset(torch.empty(0, 8), 0.1, seed=0)
