import unittest

from predictors.convert_traces import (
    add_platt_split_predictors_for_weightings,
    add_platt_split_predictors,
    build_outcome,
    choose_stratified_episode_halves,
    step_weights,
)


def _row(dataset: str, episode_id: str, y: int, values: list[float]) -> dict:
    return {
        "dataset_name": dataset,
        "episode_id": episode_id,
        "outcome": {"Y": y, "censor_flag": False},
        "predictors": {
            "completion_token_probability_mean_raw": {
                "values": {str(i): value for i, value in enumerate(values)},
                "scale": "raw_confidence_proxy",
            }
        },
    }


def _row_with_auq(dataset: str, episode_id: str, y: int, values: dict[str, float]) -> dict:
    return {
        "dataset_name": dataset,
        "episode_id": episode_id,
        "outcome": {"Y": y, "censor_flag": False},
        "predictors": {
            "auq": {
                "values": values,
                "scale": "probability_success",
            }
        },
    }


class PlattPredictorTests(unittest.TestCase):
    def test_build_outcome_uses_is_correct_when_final_outcome_missing(self) -> None:
        outcome = build_outcome(
            {
                "is_correct": True,
                "run_success": True,
                "stop_reason": "finish",
                "censor_flag": False,
            }
        )

        self.assertEqual(outcome["Y"], 1)

    def test_step_weights_are_normalized_within_trajectory(self) -> None:
        for length in (1, 2, 7, 20):
            self.assertAlmostEqual(sum(step_weights(length, "uniform")), 1.0)
            self.assertAlmostEqual(sum(step_weights(length, "linear_front")), 1.0)
            self.assertGreater(step_weights(length, "linear_front")[0], 0.0)

    def test_stratified_episode_halves_have_both_labels_in_training_sets(self) -> None:
        labels = {
            "a": 0,
            "b": 0,
            "c": 0,
            "d": 1,
            "e": 1,
            "f": 1,
        }

        halves = choose_stratified_episode_halves(labels)

        self.assertEqual(len(halves), 2)
        for heldout in halves:
            train_labels = {label for episode_id, label in labels.items() if episode_id not in heldout}
            self.assertEqual(train_labels, {0, 1})

    def test_adds_dataset_scoped_platt_split_predictor(self) -> None:
        rows = [
            _row("toy", "a", 0, [0.2, 0.3]),
            _row("toy", "b", 0, [0.3, 0.4]),
            _row("toy", "c", 0, [0.25, 0.35]),
            _row("toy", "d", 1, [0.7, 0.8]),
            _row("toy", "e", 1, [0.75, 0.85]),
            _row("toy", "f", 1, [0.65, 0.9]),
        ]

        add_platt_split_predictors(rows, weighting="linear_front", debug=False)

        for row in rows:
            predictor = row["predictors"]["completion_token_probability_mean_platt_split"]
            self.assertEqual(set(predictor["values"]), {"0", "1"})
            self.assertEqual(predictor["metadata"]["source_predictor"], "completion_token_probability_mean_raw")
            self.assertEqual(predictor["metadata"]["calibration"], "platt_single_split")
            self.assertEqual(
                predictor["metadata"]["x_transform"],
                "standardize_train_split(logit(clip(raw_score, 1e-6, 1 - 1e-6)))",
            )
            self.assertIn("feature_mean", predictor["metadata"])
            self.assertIn("feature_std", predictor["metadata"])
            for value in predictor["values"].values():
                self.assertGreater(value, 0.0)
                self.assertLess(value, 1.0)

    def test_adds_both_weighted_platt_split_predictors(self) -> None:
        rows = [
            _row("toy", "a", 0, [0.2, 0.3]),
            _row("toy", "b", 0, [0.3, 0.4]),
            _row("toy", "c", 0, [0.25, 0.35]),
            _row("toy", "d", 1, [0.7, 0.8]),
            _row("toy", "e", 1, [0.75, 0.85]),
            _row("toy", "f", 1, [0.65, 0.9]),
        ]

        add_platt_split_predictors_for_weightings(
            rows,
            weightings=["linear_front", "uniform"],
            debug=False,
        )

        for row in rows:
            self.assertIn("completion_token_probability_mean_platt_split", row["predictors"])
            self.assertIn("completion_token_probability_mean_platt_split_uniform", row["predictors"])
            self.assertEqual(
                row["predictors"]["completion_token_probability_mean_platt_split"]["metadata"][
                    "calibration_weighting"
                ],
                "linear_front",
            )
            self.assertEqual(
                row["predictors"]["completion_token_probability_mean_platt_split_uniform"][
                    "metadata"
                ]["calibration_weighting"],
                "uniform",
            )

    def test_adds_both_weighted_auq_platt_split_predictors(self) -> None:
        rows = [
            _row_with_auq("toy", "a", 0, {"phi_min": 0.2, "phi_avg": 0.25, "phi_last": 0.3}),
            _row_with_auq("toy", "b", 0, {"phi_min": 0.25, "phi_avg": 0.3, "phi_last": 0.35}),
            _row_with_auq("toy", "c", 0, {"phi_min": 0.3, "phi_avg": 0.35, "phi_last": 0.4}),
            _row_with_auq("toy", "d", 1, {"phi_min": 0.6, "phi_avg": 0.75, "phi_last": 0.9}),
            _row_with_auq("toy", "e", 1, {"phi_min": 0.65, "phi_avg": 0.8, "phi_last": 0.95}),
            _row_with_auq("toy", "f", 1, {"phi_min": 0.7, "phi_avg": 0.85, "phi_last": 0.99}),
        ]

        add_platt_split_predictors_for_weightings(
            rows,
            weightings=["linear_front", "uniform"],
            debug=False,
        )

        for row in rows:
            self.assertIn("auq_platt_split", row["predictors"])
            self.assertIn("auq_platt_split_uniform", row["predictors"])
            for name, weighting in (
                ("auq_platt_split", "linear_front"),
                ("auq_platt_split_uniform", "uniform"),
            ):
                predictor = row["predictors"][name]
                self.assertEqual(set(predictor["values"]), {"phi_min", "phi_avg", "phi_last"})
                self.assertEqual(predictor["metadata"]["source_predictor"], "auq")
                self.assertEqual(predictor["metadata"]["calibration_weighting"], weighting)
                self.assertIn("scalar_calibration", predictor["metadata"])
                for value in predictor["values"].values():
                    self.assertGreater(value, 0.0)
                    self.assertLess(value, 1.0)


if __name__ == "__main__":
    unittest.main()
