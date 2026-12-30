import unittest

from engine.walk_forward import purged_time_series_splits


class PurgedWalkForwardTests(unittest.TestCase):
    def test_purges_full_label_horizon_before_each_test_fold(self):
        folds = list(
            purged_time_series_splits(
                n_samples=70,
                n_splits=3,
                purge_bars=10,
                min_train_size=20,
            )
        )

        self.assertEqual(len(folds), 2)
        for train_indices, test_indices in folds:
            self.assertGreaterEqual(len(train_indices), 20)
            self.assertEqual(test_indices[0] - train_indices[-1] - 1, 10)

    def test_returns_no_fold_when_purge_leaves_too_little_training_data(self):
        folds = list(
            purged_time_series_splits(
                n_samples=30,
                n_splits=3,
                purge_bars=20,
                min_train_size=20,
            )
        )

        self.assertEqual(folds, [])


if __name__ == "__main__":
    unittest.main()
