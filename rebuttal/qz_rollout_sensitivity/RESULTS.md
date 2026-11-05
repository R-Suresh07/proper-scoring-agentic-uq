# Experiment 4 results

The analysis reused the cached HotpotQA continuations and made no new model
calls. It evaluated `M = 2, 5, 7, 10` valid rollouts per prefix with 5,000
rollout-subsampling repetitions and 2,000 nested bootstrap repetitions.

## Primary comparison: fixed 54-prefix cohort

All 54 prefixes in this cohort have ten valid cached outcomes, so the same
prefixes can be compared at every rollout budget. Their cached outcomes are
highly concentrated: 33 prefixes have ten failures, 17 have ten successes, and
only four have a mixture of outcomes. Consequently, 50 of 54 prefixes (92.6%)
are invariant under rollout subsampling.

### Per-prefix precision

The following errors use each prefix's ten-rollout estimate as the finite-cache
reference. They are exact expectations over the hypergeometric distribution of
all size-`M` subsets, rather than Monte Carlo approximations.

| M | q_Z MAE, all prefixes | q_Z RMSE, all prefixes | q_Z MAE, mixed prefixes | Mean q_Z SD, mixed prefixes |
|---:|---:|---:|---:|---:|
| 2 | 0.0160 | 0.0720 | 0.2167 | 0.2580 |
| 5 | 0.0083 | 0.0360 | 0.1119 | 0.1290 |
| 7 | 0.0052 | 0.0236 | 0.0702 | 0.0845 |
| 10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

The all-prefix errors look small because most prefixes cannot vary. On the four
mixed-outcome prefixes, two rollouts give a mean absolute `q_Z` error of
`0.2167`, which falls to `0.1119` with five rollouts and `0.0702` with seven.
Thus, the experiment does not support precise per-prefix `q_Z` estimation from
two rollouts.

The propagated exact-TPS errors show the same pattern:

| M | TPS RMSE, all prefixes | TPS RMSE, mixed prefixes |
|---:|---:|---:|
| 2 | 0.0402 | 0.1475 |
| 5 | 0.0201 | 0.0738 |
| 7 | 0.0131 | 0.0483 |
| 10 | 0.0000 | 0.0000 |

### Dataset-level stability

Across 5,000 independent rollout-subsampling repetitions, aggregate variation
narrowed with `M`:

| M | Aggregate mean q_Z, 5th–95th percentiles | Exact−simple TPS, 5th–95th percentiles | P(exact−simple < 0) |
|---:|---:|---:|---:|
| 2 | [0.3241, 0.3519] | [-0.1464, -0.1308] | 1.000 |
| 5 | [0.3259, 0.3444] | [-0.1423, -0.1320] | 1.000 |
| 7 | [0.3307, 0.3413] | [-0.1405, -0.1346] | 1.000 |
| 10 | [0.3352, 0.3352] | [-0.1371, -0.1371] | 1.000 |

The expected aggregate point estimate is `mean q_Z = 0.3352` and
`exact−simple TPS = -0.1371` at every `M`. This equality is mathematical:
a random size-`M` sample mean is unbiased for the ten-outcome empirical mean,
and exact TPS is affine in `q_Z`. It is not evidence that individual
size-`M` estimates are identical.

The nested exact-TPS 95% interval widths were `0.1246`, `0.1207`, `0.1209`,
and `0.1193` for `M = 2, 5, 7, 10`, respectively. The small overall reduction
shows that variation across prefixes dominates rollout Monte Carlo uncertainty
for the dataset mean. Most importantly, the exact-minus-simple correction was
negative in every subsampling repetition at every rollout budget.

The zero error and zero rollout-subsampling spread at `M=10` mean only that all
ten cached outcomes equal the chosen finite-cache reference. They do not imply
that ten rollouts identify the unknown population value of `q_Z` without
error.

## Coverage sensitivity

The all-eligible cohort contains 87 prefixes at `M=2` and `M=5`, 76 at `M=7`,
and 54 at `M=10`. Its exact-minus-simple estimates are respectively `-0.1049`,
`-0.1049`, `-0.1094`, and `-0.1371`; the correction is negative in 100% of
rollout-subsampling repetitions at every `M`.

The change in magnitude at `M=7` and `M=10` partly reflects cohort selection:
prefixes with fewer valid continuations no longer qualify. It must not be
described as a pure effect of increasing the rollout budget.

## Coefficient and endpoint calculations

Across all 87 retained prefixes,

```text
A_i = sum_t w_it logit(F_it)
```

has mean `-0.5265`, median `-0.5478`, 5th–95th percentiles
`[-0.6954, -0.2379]`, range `[-0.7467, 0.1874]`, and is negative for
`98.85%` of prefixes.

Allowing each unknown `q_Z` to vary independently over `[0,1]` gives the
aggregate exact-censored-TPS endpoint interval `[-0.9979, -0.4671]` over all
87 prefixes. The empirical all-valid estimate is:

```text
mean q_Z                 =  0.2403
mean simple censored TPS = -0.4692
mean exact censored TPS  = -0.5741
exact - simple TPS       = -0.1049
```

Thus, throughout the requested rollout budgets, estimating continuation
success produces the same qualitative conclusion: the simple `q_Z=0`
treatment makes censored TPS less negative than the continuation-aware
estimate. This is a dataset-level verdict-stability result, not evidence of
precise per-prefix recovery at small `M`.
