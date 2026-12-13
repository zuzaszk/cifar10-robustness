import numpy as np

from src.data import make_split_indices


def test_split_is_disjoint_and_complete():
    """Every sample belongs to exactly one subset."""
    targets = np.repeat(np.arange(10), 100)

    train_indices, validation_indices = make_split_indices(
        targets=targets,
        validation_size=200,
        seed=42,
    )

    assert len(train_indices) == 800
    assert len(validation_indices) == 200

    train_set = set(train_indices)
    validation_set = set(validation_indices)

    assert len(train_set) == 800
    assert len(validation_set) == 200
    assert train_set.isdisjoint(validation_set)

    assert train_set | validation_set == set(range(1000))


def test_validation_split_is_balanced():
    """Validation contains the same number of samples per class."""
    targets = np.repeat(np.arange(10), 100)

    _, validation_indices = make_split_indices(
        targets=targets,
        validation_size=200,
        seed=42,
    )

    validation_targets = targets[validation_indices]
    counts = np.bincount(validation_targets, minlength=10)

    assert np.all(counts == 20)


def test_split_is_reproducible():
    """The same seed produces the same split."""
    targets = np.repeat(np.arange(10), 100)

    first_split = make_split_indices(
        targets=targets,
        validation_size=200,
        seed=42,
    )

    second_split = make_split_indices(
        targets=targets,
        validation_size=200,
        seed=42,
    )

    assert first_split == second_split
