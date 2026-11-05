import random
import unittest

from rebuttal.sample_size_stability.experiment import (
    HotpotPrefix,
    hotpot_inner_intervals,
    interval,
    proportional_stratified_sample,
    webshop_inner_interval,
    webshop_delta,
)


class SampleSizeStabilityTests(unittest.TestCase):
    def test_interval_orders_endpoints(self) -> None:
        result = interval([4.0, 1.0, 3.0, 2.0])
        self.assertLessEqual(result.low, result.high)
        self.assertGreaterEqual(result.width, 0.0)

    def test_stratified_sample_has_both_classes(self) -> None:
        sample = proportional_stratified_sample(
            list(range(10)),
            list(range(10, 20)),
            8,
            random.Random(1),
        )
        self.assertEqual(len(sample), 8)
        self.assertTrue(any(value < 10 for value in sample))
        self.assertTrue(any(value >= 10 for value in sample))

    def test_webshop_delta_matches_combined_mean_definition(self) -> None:
        complete, combined, delta = webshop_delta([-1.0, -1.0], [-0.5, -0.5])
        self.assertEqual(complete, -1.0)
        self.assertEqual(combined, -0.75)
        self.assertEqual(delta, 0.25)

    def test_webshop_inner_interval_returns_all_three_quantities(self) -> None:
        complete, combined, delta = webshop_inner_interval(
            [-1.0, -1.0],
            [-0.5, -0.5],
            20,
            random.Random(2),
        )
        self.assertEqual((complete.low, complete.high), (-1.0, -1.0))
        self.assertEqual((combined.low, combined.high), (-0.75, -0.75))
        self.assertEqual((delta.low, delta.high), (0.25, 0.25))

    def test_hotpot_prefix_bootstrap_is_conditional_on_cached_values(self) -> None:
        prefix = HotpotPrefix(
            prefix_id="p",
            m_valid=5,
            successes=0,
            qhat=0.0,
            simple=-0.4,
            exact=-0.4,
            delta=0.0,
            correction_coefficient=0.0,
        )
        qhat_interval, delta_interval = hotpot_inner_intervals(
            [prefix],
            20,
            random.Random(3),
        )
        self.assertEqual((qhat_interval.low, qhat_interval.high), (0.0, 0.0))
        self.assertEqual((delta_interval.low, delta_interval.high), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
