# HotpotQA `q_Z` rollout-count sensitivity

This experiment varies the number of cached valid continuation outcomes used
per stopped prefix:

```text
M = 2, 5, 7, 10
```

No continuation or model calls are made.

## Cohorts

The primary `fixed_M_ge_10` cohort contains the 54 prefixes with ten valid
resolved continuations. The same prefixes are used at every value of `M`, so
changes are attributable to rollout budget.

The secondary `all_eligible` analysis uses every prefix with at least `M` valid
outcomes:

- `M=2`: 87 prefixes;
- `M=5`: 87 prefixes;
- `M=7`: 76 prefixes;
- `M=10`: 54 prefixes.

Because that cohort changes with `M`, it is a coverage sensitivity analysis and
must not be treated as a pure rollout-count comparison.

## Resampling

Two distinct resampling operations are reported:

1. Rollout subsampling draws `M` cached valid outcomes without replacement
   within every prefix. This represents restricting the existing audit to an
   `M`-rollout budget.
2. Nested bootstrap resamples prefixes with replacement and then samples `M`
   valid outcomes with replacement within each selected prefix. This supplies
   confidence intervals incorporating prefix and continuation uncertainty.

For each cell the experiment reports mean estimated `q_Z`, exact censored TPS,
exact-minus-simple TPS, interval width, and correction-sign stability.

It also records

```text
A_i = sum_t w_it logit(F_it)
```

and the trajectory-wise and aggregate endpoint intervals implied only by
`q_Z in [0,1]`.

## Run

```bash
python3 -m rebuttal.qz_rollout_sensitivity.experiment
```
