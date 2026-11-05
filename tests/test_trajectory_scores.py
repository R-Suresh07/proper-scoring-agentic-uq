import unittest

from evaluators.trajectory_scores import (
    average_precision_score,
    late_weighted_rms_risk,
    rms_risk,
    roc_auc_score,
    weighted_rms_risk,
)


class TrajectoryRiskTests(unittest.TestCase):
    def test_constant_forecast_variable_lengths_stays_tied(self) -> None:
        base_rate = 0.803056768559
        labels = [
            0,
            1,
            0,
            0,
            1,
            0,
            1,
            1,
            1,
            0,
            0,
            1,
        ]
        lengths = [1, 2, 3, 4, 5, 6, 8, 11, 16, 2, 7, 16]
        forecasts_by_length = [[base_rate] * length for length in lengths]

        uniform_scores = [rms_risk(forecasts) for forecasts in forecasts_by_length]
        front_scores = [
            weighted_rms_risk(forecasts, weighting="linear_front")
            for forecasts in forecasts_by_length
        ]
        late_scores = [
            late_weighted_rms_risk(forecasts)
            for forecasts in forecasts_by_length
        ]

        self.assertEqual(len(set(uniform_scores)), 1)
        self.assertEqual(len(set(front_scores)), 1)
        self.assertEqual(len(set(late_scores)), 1)
        self.assertEqual(roc_auc_score(labels, front_scores), 0.5)
        self.assertEqual(roc_auc_score(labels, late_scores), 0.5)
        self.assertEqual(
            average_precision_score(labels, front_scores),
            sum(labels) / len(labels),
        )
        self.assertEqual(
            average_precision_score(labels, late_scores),
            sum(labels) / len(labels),
        )

    def test_non_constant_trajectory_weighted_rms_changes_normally(self) -> None:
        forecasts = [0.9, 0.6, 0.3]

        uniform_score = rms_risk(forecasts)
        front_score = weighted_rms_risk(forecasts, weighting="linear_front")
        late_score = late_weighted_rms_risk(forecasts)

        self.assertNotEqual(front_score, uniform_score)
        self.assertNotEqual(late_score, uniform_score)
        self.assertLess(front_score, uniform_score)
        self.assertGreater(late_score, uniform_score)


if __name__ == "__main__":
    unittest.main()
