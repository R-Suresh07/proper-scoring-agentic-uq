import unittest

from evaluators.convert_predictors import has_parse_error as evaluator_has_parse_error
from predictors.convert_traces import has_parse_error as predictor_has_parse_error


class ParseErrorFilteringTests(unittest.TestCase):
    def test_predictor_filter_excludes_step_parse_error(self) -> None:
        row = {
            "stop_reason": "finish",
            "steps": [
                {"parse_error": False},
                {"parse_error": True},
            ],
        }

        self.assertTrue(predictor_has_parse_error(row))

    def test_predictor_filter_excludes_parse_error_stop_reason(self) -> None:
        self.assertTrue(predictor_has_parse_error({"stop_reason": "parse_error"}))

    def test_predictor_filter_keeps_clean_row(self) -> None:
        row = {"stop_reason": "finish", "steps": [{"parse_error": False}]}

        self.assertFalse(predictor_has_parse_error(row))

    def test_evaluator_filter_excludes_outcome_parse_error(self) -> None:
        row = {"outcome": {"stop_reason": "parse_error"}}

        self.assertTrue(evaluator_has_parse_error(row))

    def test_evaluator_filter_keeps_clean_predictor_row(self) -> None:
        row = {"outcome": {"stop_reason": "finish"}}

        self.assertFalse(evaluator_has_parse_error(row))


if __name__ == "__main__":
    unittest.main()
