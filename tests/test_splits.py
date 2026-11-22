from pathlib import Path

import pytest

from lightshift.data.mvtec import Sample
from lightshift.data.splits import Split, assert_disjoint, make_split, reserve_size


def _samples(n_train=30, n_test=10):
    tr = [Sample(f"c/train/good/{i:03d}", Path("x"), "train", 0, "good", None) for i in range(n_train)]
    te = [Sample(f"c/test/good/{i:03d}", Path("x"), "test", 0, "good", None) for i in range(n_test)]
    return tr + te


def test_reserve_size_rule():
    assert reserve_size(209) == 50
    assert reserve_size(60) == 20
    assert reserve_size(2) == 0


def test_sizes_and_disjointness():
    sp = make_split(_samples(), reserve=10, seed=0)
    assert (len(sp.bank_ids), len(sp.calib_ids), len(sp.test_ids)) == (20, 10, 10)
    assert not set(sp.bank_ids) & set(sp.calib_ids)
    assert not (set(sp.bank_ids) | set(sp.calib_ids)) & set(sp.test_ids)
    assert all("/train/" in i for i in sp.bank_ids + sp.calib_ids)
    assert all("/test/" in i for i in sp.test_ids)


def test_deterministic_and_seed_dependent():
    assert make_split(_samples(), 10, seed=0) == make_split(_samples(), 10, seed=0)
    assert make_split(_samples(), 10, seed=0).calib_ids != make_split(_samples(), 10, seed=1).calib_ids


def test_order_of_samples_does_not_matter():
    assert make_split(_samples(), 10, seed=0) == make_split(_samples()[::-1], 10, seed=0)


def test_zero_reserve_keeps_all_training_images_in_bank():
    sp = make_split(_samples(), reserve=0, seed=0)
    assert len(sp.bank_ids) == 30 and sp.calib_ids == ()


@pytest.mark.parametrize("reserve", [-1, 30, 31])
def test_invalid_reserve_is_rejected(reserve):
    with pytest.raises(ValueError, match="Réserve invalide"):
        make_split(_samples(), reserve=reserve, seed=0)


def test_anomalous_training_image_is_rejected():
    sm = _samples() + [Sample("c/train/bad/000", Path("x"), "train", 1, "bad", None)]
    with pytest.raises(ValueError, match="anormales"):
        make_split(sm, reserve=5, seed=0)


def test_leak_between_groups_is_detected():
    with pytest.raises(ValueError, match="Fuite de données"):
        assert_disjoint(Split(("a", "b"), ("b",), ("c",)))
    with pytest.raises(ValueError, match="Fuite de données"):
        assert_disjoint(Split(("a",), ("b",), ("a",)))


def test_duplicate_inside_a_group_is_detected():
    with pytest.raises(ValueError, match="Fuite de données"):
        assert_disjoint(Split(("a", "a"), (), ("c",)))
