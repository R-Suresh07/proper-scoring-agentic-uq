import random
import unittest

from experiments.qz_mc_exact_score_demo import PrefixResult
from rebuttal.qz_rollout_sensitivity.experiment import (
    aggregate_for_qhats,
    sample_qhat_without_replacement,
    weighted_logit_coefficient,
)


def _prefix(outcomes: tuple[int, ...]) -> PrefixResult:
    return PrefixResult(
        predictor="p",
        source_episode_id="x",
        m_valid=len(outcomes),
        m_unresolved=0,
        m_parse_error=0,
        m_attempted=len(outcomes),
        m_non_parse=len(outcomes),
        qhat_mc=sum(outcomes) / len(outcomes),
        qhat_low=0.0,
        qhat_high=0.0,
        prefix_mean_f=0.25,
        tps_cen_simple=-0.3,
        tps_cen_exact_mc=-0.4,
        tps_cen_exact_low=-0.4,
        tps_cen_exact_high=-0.4,
        delta_exact_minus_simple=-0.1,
        delta_low_minus_simple=-0.1,
        delta_high_minus_simple=-0.1,
        branch_avg_prefix_score=-0.4,
        identity_abs_error=0.0,
        max_branch_prefix_forecast_abs_diff=0.0,
        forecasts=(0.25,),
        valid_outcomes=outcomes,
        unresolved_count=0,
    )


class QzRolloutSensitivityTests(unittest.TestCase):
    def test_subsample_uses_exactly_m_outcomes(self) -> None:
        row = _prefix((0, 0, 1, 1))
        value = sample_qhat_without_replacement(row, 2, random.Random(1))
        self.assertIn(value, (0.0, 0.5, 1.0))

    def test_weighted_logit_coefficient_single_step(self) -> None:
        self.assertAlmostEqual(
            weighted_logit_coefficient((0.25,)),
            -1.0986122886681098,
        )

    def test_exact_minus_simple_is_qhat_times_coefficient(self) -> None:
        row = _prefix((0, 1))
        qhat, exact, delta = aggregate_for_qhats(
            [row],
            [0.5],
            {"x": -0.2},
        )
        self.assertEqual(qhat, 0.5)
        self.assertEqual(delta, -0.1)
        self.assertEqual(exact, -0.4)


if __name__ == "__main__":
    unittest.main()
