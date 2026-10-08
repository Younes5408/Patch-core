import pytest

from lightshift.data.mvtec import index_category


def test_counts_labels_and_masks(toy_root):
    samples = index_category(toy_root, "toy")
    train = [s for s in samples if s.split == "train"]
    test = [s for s in samples if s.split == "test"]
    assert len(train) == 12 and len(test) == 8
    assert all(s.label == 0 and s.mask_path is None and s.defect_type == "good" for s in train)
    assert sum(s.label for s in test) == 4
    defects = [s for s in test if s.label == 1]
    assert all(s.defect_type == "blob" and s.mask_path.is_file() for s in defects)
    assert all(s.mask_path is None for s in test if s.label == 0)


def test_image_ids_are_stable_and_unique(toy_root):
    first = index_category(toy_root, "toy")
    second = index_category(toy_root, "toy")
    ids = [s.image_id for s in first]
    assert ids == [s.image_id for s in second]
    assert len(set(ids)) == len(ids)
    assert "toy/train/good/000" in ids and "toy/test/blob/003" in ids


def test_stray_files_are_ignored(toy_root):
    (toy_root / "toy" / "train" / "good" / "Thumbs.db").write_bytes(b"x")
    (toy_root / "toy" / "test" / ".DS_Store").write_bytes(b"x")
    samples = index_category(toy_root, "toy")
    assert sum(s.split == "train" for s in samples) == 12
    assert sum(s.split == "test" for s in samples) == 8


def test_missing_mask_is_an_error(toy_root):
    (toy_root / "toy" / "ground_truth" / "blob" / "000_mask.png").unlink()
    with pytest.raises(FileNotFoundError, match="Masque manquant"):
        index_category(toy_root, "toy")


def test_missing_category_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="introuvable"):
        index_category(tmp_path, "bottle")


def test_empty_train_folder_is_an_error(toy_root):
    for path in (toy_root / "toy" / "train" / "good").iterdir():
        path.unlink()
    with pytest.raises(FileNotFoundError, match="Aucune image"):
        index_category(toy_root, "toy")
