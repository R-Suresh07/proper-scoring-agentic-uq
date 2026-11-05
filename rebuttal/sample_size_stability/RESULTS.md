# Sample-size stability results

The run used 300 independently drawn subsets at every non-full sample size and
300 inner bootstrap replicates per subset. All inputs were cached; no new model
or environment calls were made.

## Tau2

The raw-to-Platt TPS improvement retained its positive sign in every one of the
300 subsets at every tested size, including `N = 20`. Its median estimate stayed
close to the full-data value of `+5.672` nats.

The ranking component was less stable at very small samples, as expected for a
near-zero effect. The descriptive qualitative conclusion

```text
delta TPS > 0 and abs(delta AUROC) <= 0.05
```

was recovered in:

- 55.7% of subsets at `N = 20`;
- 87.3% at `N = 60`;
- 95.3% at `N = 90`;
- 98.3% at `N = 120`;
- 100% at `N = 160`.

Thus the large TPS correction is visible with very little data, while reliably
characterizing the AUROC change as practically small requires more tasks.

For interval-based evidence, AUROC equivalence requires the complete AUROC
interval—not merely its point estimate—to lie inside `[-0.05, 0.05]`, while
the TPS interval lies above zero. This stricter conclusion was recovered in:

- 53.0% of subsets at `N = 90`;
- 77.7% at `N = 120`;
- 90.3% at `N = 160`.

No tested non-full sample size reached 95% recovery of the interval-based
equivalence conclusion. The `N = 201` row contains the single full dataset and
therefore is not a repeated-subset stability probability.

The artifact has 201 complete episodes and 201 distinct `task_id` values, so
the completed Tau2 sample has a one-to-one task-to-episode mapping.

## WebShop

The complete-only TPS, censored-aware TPS, and their difference are now tracked
separately. The difference retained its positive sign in every subset at every
tested size. At `N = 40`, the median values were:

- complete-only TPS: `-0.818`;
- censored-aware TPS: `-0.659`;
- censored-aware minus complete-only TPS: `+0.161`.

Every `N = 40` subset's difference interval remained above zero, and the
estimate converged to the full-data difference of `+0.159` as sample size
increased.

This result is conditional on stratified sampling that preserves the completed
versus administratively censored composition and continues to exclude
parse-error terminations.

## HotpotQA

At `N = 15` audited prefixes, 99.3% of subsets retained the dataset-level
verdict: positive mean recovery probability and negative exact-minus-simple
TPS. The signs are not independent evidence, because
`delta_i = qhat_i * A_i` and `A_i` is negative for nearly every retained
prefix.

The interval calculation is a prefix-only bootstrap conditional on the cached
per-prefix `q_Z` estimates. It intentionally does not claim to incorporate
finite-rollout uncertainty, which is analyzed separately in Experiment 4.
Under this conditional interval:

- 75.3% of `N = 15` subsets had both interval endpoints in the expected
  directions;
- 96.7% at `N = 25`;
- 100% at `N = 40` and every larger tested size.

At `N = 40`, the median estimates were:

- mean `q_Z = 0.244`;
- exact-minus-simple TPS `= -0.105` nats.

These are already close to the full-audit values of `0.240` and `-0.105`.

## Rebuttal-level conclusion

For these observed datasets:

- Tau2's probability-scale correction is extremely stable, while the claim
  that AUROC is equivalent within `±0.05` requires substantially more data
  when judged using the complete confidence interval;
- WebShop's censored-aware evaluator shift is stable across all tested
  stratified sample sizes;
- HotpotQA's dataset-level point-estimate verdict is stable under prefix
  subsampling, while its reported intervals are explicitly conditional on the
  cached per-prefix continuation estimates.

These are dataset-specific stability findings, not universal minimum sample
sizes for agentic uncertainty evaluation.
