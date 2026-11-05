import unittest

from core.react_parser import classify_action
from evaluators.hotpotqa_metrics import exact_match, normalize_answer, token_f1


class HotpotQAMetricsTests(unittest.TestCase):
    def test_normalize_answer_matches_expected_rules(self) -> None:
        self.assertEqual(normalize_answer(" The, Eiffel Tower! "), "eiffel tower")
        self.assertEqual(normalize_answer("An apple and a pear"), "apple and pear")

    def test_exact_match_uses_normalization(self) -> None:
        self.assertEqual(exact_match("The Beatles", "beatles"), 1)
        self.assertEqual(exact_match("Paris", "Lyon"), 0)

    def test_token_f1_partial_overlap(self) -> None:
        f1 = token_f1("George Orwell", "Orwell")
        self.assertGreater(f1, 0.0)
        self.assertLess(f1, 1.0)

    def test_classify_action_freeform_finish(self) -> None:
        action_type, action_arg = classify_action("Finish[Barack Obama]", finish_mode="freeform")
        self.assertEqual(action_type, "finish")
        self.assertEqual(action_arg, "Barack Obama")

    def test_classify_action_binary_finish_rejects_non_binary(self) -> None:
        action_type, _ = classify_action("Finish[Barack Obama]", finish_mode="binary")
        self.assertEqual(action_type, "invalid")


if __name__ == "__main__":
    unittest.main()

