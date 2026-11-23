from src.data.splits import stratified_train_val_split


def test_split_sizes_match_val_fraction():
    split = stratified_train_val_split(n_items=1300, val_fraction=0.10, seed=0)
    assert len(split.val_indices) == 130
    assert len(split.train_indices) == 1170
    assert len(split.val_indices) + len(split.train_indices) == 1300


def test_split_is_disjoint_and_covers_all_indices():
    split = stratified_train_val_split(n_items=57, val_fraction=0.10, seed=1)
    all_indices = sorted(split.train_indices + split.val_indices)
    assert all_indices == list(range(57))
    assert set(split.train_indices).isdisjoint(split.val_indices)


def test_split_is_reproducible_for_same_seed():
    a = stratified_train_val_split(n_items=200, val_fraction=0.1, seed=42)
    b = stratified_train_val_split(n_items=200, val_fraction=0.1, seed=42)
    assert a == b


def test_different_seeds_can_give_different_splits():
    a = stratified_train_val_split(n_items=200, val_fraction=0.1, seed=1)
    b = stratified_train_val_split(n_items=200, val_fraction=0.1, seed=2)
    assert a != b


def test_small_class_still_gets_at_least_one_val_item():
    split = stratified_train_val_split(n_items=5, val_fraction=0.10, seed=0)
    assert len(split.val_indices) == 1
    assert len(split.train_indices) == 4


def test_zero_items_gives_empty_split():
    split = stratified_train_val_split(n_items=0, val_fraction=0.10, seed=0)
    assert split.train_indices == []
    assert split.val_indices == []
