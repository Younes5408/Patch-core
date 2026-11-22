import pytest

from lightshift.data.mvtec import index_category


def test_counts_labels_and_masks(toy_root):
    sm = index_category(toy_root, "toy")
    tr = [s for s in sm if s.split == "train"]
    te = [s for s in sm if s.split == "test"]
    assert len(tr) == 12 and len(te) == 8
    assert all(s.label == 0 and s.mask_path is None and s.defect_type == "good" for s in tr)
    assert sum(s.label for s in te) == 4
    assert all(s.defect_type == "blob" and s.mask_path.is_file() for s in te if s.label == 1)
    assert all(s.mask_path is None for s in te if s.label == 0)


def test_image_ids_are_stable_and_unique(toy_root):
    a, b = index_category(toy_root, "toy"), index_category(toy_root, "toy")
    ids = [s.image_id for s in a]
    assert ids == [s.image_id for s in b]
    assert len(set(ids)) == len(ids)
    assert "toy/train/good/000" in ids and "toy/test/blob/003" in ids


def test_stray_files_are_ignored(toy_root):
    (toy_root / "toy" / "train" / "good" / "Thumbs.db").write_bytes(b"x")
    (toy_root / "toy" / "test" / ".DS_Store").write_bytes(b"x")
    sm = index_category(toy_root, "toy")
    assert sum(s.split == "train" for s in sm) == 12
    assert sum(s.split == "test" for s in sm) == 8


def test_missing_mask_is_an_error(toy_root):
    (toy_root / "toy" / "ground_truth" / "blob" / "000_mask.png").unlink()
    with pytest.raises(FileNotFoundError, match="Masque manquant"):
        index_category(toy_root, "toy")


def test_missing_category_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="introuvable"):
        index_category(tmp_path, "bottle")


def test_empty_train_folder_is_an_error(toy_root):
    for p in (toy_root / "toy" / "train" / "good").iterdir():
        p.unlink()
    with pytest.raises(FileNotFoundError, match="Aucune image"):
        index_category(toy_root, "toy")
