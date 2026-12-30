"""Chronological walk-forward splits with label-window purging."""

from __future__ import annotations

from collections.abc import Iterator


def purged_time_series_splits(
    n_samples: int,
    n_splits: int,
    purge_bars: int,
    min_train_size: int = 20,
) -> Iterator[tuple[list[int], list[int]]]:
    """Yield expanding train/test folds with overlapping label windows removed."""
    split_count = int(n_splits)
    sample_count = int(n_samples)
    purge = max(0, int(purge_bars))
    minimum_train = max(1, int(min_train_size))
    if split_count < 1 or sample_count <= split_count:
        return

    test_size = sample_count // (split_count + 1)
    if test_size < 1:
        return

    first_test_start = sample_count - split_count * test_size
    for split_index in range(split_count):
        test_start = first_test_start + split_index * test_size
        test_end = min(sample_count, test_start + test_size)
        train_end = max(0, test_start - purge)
        if train_end < minimum_train:
            continue
        yield list(range(train_end)), list(range(test_start, test_end))
