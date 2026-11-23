import numpy as np
import pytest

from src.data.dataset import Subset, load_class_names, load_subset, train_mean_std
from src.data.splits import stratified_label_subset


def _fake_subset():
    rng = np.random.default_rng(0)
    split = np.array(["train"] * 8 + ["val"] * 2 + ["test"] * 2)
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1], dtype=np.int64)
    images = rng.integers(0, 256, size=(12, 4, 4, 3), dtype=np.uint8)
    return Subset(images=images, labels=labels, split=split)


def test_load_subset_roundtrip(tmp_path):
    s = _fake_subset()
    path = tmp_path / "images.npz"
    np.savez_compressed(path, images=s.images, labels=s.labels, split=s.split)
    loaded = load_subset(path)
    assert np.array_equal(loaded.images, s.images)
    assert np.array_equal(loaded.labels, s.labels)
    assert list(loaded.split) == list(s.split)


def test_get_returns_only_requested_split():
    s = _fake_subset()
    x, y = s.get("val")
    assert x.shape[0] == 2 and list(y) == [0, 1]
    with pytest.raises(ValueError):
        s.get("holdout")


def test_counts_per_class_per_split():
    counts = _fake_subset().counts()
    assert counts["train"] == {0: 4, 1: 4}
    assert counts["val"] == {0: 1, 1: 1}
    assert counts["test"] == {0: 1, 1: 1}


def test_train_mean_std_uses_train_only():
    s = _fake_subset()
    # make VAL/TEST wildly different: stats must not move
    images = s.images.copy()
    images[s.split != "train"] = 255
    mean_a, std_a = train_mean_std(s)
    mean_b, std_b = train_mean_std(Subset(images, s.labels, s.split))
    assert np.allclose(mean_a, mean_b) and np.allclose(std_a, std_b)
    assert mean_a.shape == (3,)


def test_class_names_ordered_by_label():
    names = load_class_names("configs/classes.yaml")
    assert len(names) == 10
    assert names[0] == "brambling" and names[3] == "Border collie" and names[9] == "corn"


def test_label_subset_is_stratified_and_reproducible():
    labels = [0] * 100 + [1] * 50 + [2] * 20
    a = stratified_label_subset(labels, 0.10, seed=473)
    b = stratified_label_subset(labels, 0.10, seed=473)
    assert a == b
    picked = [labels[i] for i in a]
    assert picked.count(0) == 10 and picked.count(1) == 5 and picked.count(2) == 2
    assert a == sorted(set(a))


def test_label_subset_changes_with_seed_and_keeps_tiny_classes():
    labels = [0] * 100 + [1] * 3
    assert stratified_label_subset(labels, 0.1, 1) != stratified_label_subset(labels, 0.1, 2)
    assert sum(1 for i in stratified_label_subset(labels, 0.1, 1) if labels[i] == 1) == 1
