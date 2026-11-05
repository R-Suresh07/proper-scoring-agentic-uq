import unittest

from rebuttal.alternative_calibrator_sensitivity.calibrators import (
    BetaCalibrator,
    IsotonicCalibrator,
    PlattCalibrator,
)
from rebuttal.alternative_calibrator_sensitivity.experiment import (
    Episode,
    cross_fit,
    make_two_group_folds,
    trajectory_scalar,
)


class AlternativeCalibratorTests(unittest.TestCase):
    def test_constant_stream_ranks_do_not_depend_on_length(self) -> None:
        from evaluators.trajectory_scores import roc_auc_score
        from experiments.experiment_2 import trajectory_scalar as main_scalar
        from experiments.experiment_2b import trajectory_scalar as fixed_rank_scalar
        probability = 0.4371629355100087
        lengths = [1, 2, 3, 7, 11, 20, 50]
        for length in lengths:
            values = [probability] * length
            self.assertEqual(trajectory_scalar(values), probability)
            self.assertEqual(main_scalar(values, 1e-6), probability)
            self.assertEqual(fixed_rank_scalar(values, 1e-6), probability)
        labels = [0, 1, 0, 1, 0, 1, 0]
        self.assertEqual(roc_auc_score(labels, [trajectory_scalar([probability] * n) for n in lengths]), 0.5)

    def setUp(self) -> None:
        self.probabilities = [0.1, 0.2, 0.4, 0.6, 0.8, 0.9]
        self.labels = [0, 0, 0, 1, 1, 1]
        self.weights = [1.0] * len(self.labels)

    def test_all_calibrators_are_non_decreasing(self) -> None:
        for calibrator in (
            PlattCalibrator(),
            IsotonicCalibrator(),
            BetaCalibrator(),
        ):
            calibrator.fit(self.probabilities, self.labels, self.weights)
            grid = [index / 100 for index in range(1, 100)]
            fitted = [calibrator.predict(value) for value in grid]
            self.assertTrue(
                all(left <= right + 1e-12 for left, right in zip(fitted, fitted[1:])),
                calibrator.name,
            )

    def test_isotonic_pools_violations(self) -> None:
        calibrator = IsotonicCalibrator()
        calibrator.fit(
            [0.1, 0.2, 0.3, 0.4],
            [0, 1, 0, 1],
            [1.0, 1.0, 1.0, 1.0],
        )
        fitted = [calibrator.predict(value) for value in (0.1, 0.2, 0.3, 0.4)]
        self.assertEqual(fitted, [1e-6, 0.5, 0.5, 0.999999])

    def test_group_folds_have_no_leakage(self) -> None:
        episodes = [
            Episode("a1", "a", 0, (0.2,), {}),
            Episode("a2", "a", 0, (0.3,), {}),
            Episode("b1", "b", 0, (0.4,), {}),
            Episode("c1", "c", 1, (0.6,), {}),
            Episode("d1", "d", 1, (0.8,), {}),
        ]
        folds = make_two_group_folds(episodes)
        for group in {episode.group_id for episode in episodes}:
            self.assertIn(folds[group], (0, 1))
        self.assertEqual(set(folds), {"a", "b", "c", "d"})

    def test_cross_fit_produces_every_episode_once(self) -> None:
        episodes = [
            Episode("a", "a", 0, (0.2, 0.3), {}),
            Episode("b", "b", 0, (0.25, 0.35), {}),
            Episode("c", "c", 0, (0.3, 0.4), {}),
            Episode("d", "d", 1, (0.6, 0.7), {}),
            Episode("e", "e", 1, (0.7, 0.8), {}),
            Episode("f", "f", 1, (0.8, 0.9), {}),
        ]
        folds = make_two_group_folds(episodes)
        predictions, diagnostics = cross_fit(episodes, folds)
        expected = {episode.episode_id for episode in episodes}
        for calibrator, values in predictions.items():
            self.assertEqual(set(values), expected, calibrator)
        self.assertEqual(set(diagnostics), {"platt", "isotonic", "beta"})


if __name__ == "__main__":
    unittest.main()
