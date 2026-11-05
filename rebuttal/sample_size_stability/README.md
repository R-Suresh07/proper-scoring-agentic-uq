# Sample-size stability

This rebuttal suite tests how quickly the three empirical conclusions stabilize
as the number of evaluated units increases.

1. **Tau2:** raw versus cross-fitted Platt-calibrated verbal confidence.
   The conclusion is `delta TPS > 0` while `abs(delta AUROC) <= 0.05`.
2. **WebShop:** simple censored-aware TPS versus complete-only TPS.
   The conclusion is that the paired evaluator shift remains positive.
3. **HotpotQA:** exact estimated-`q_Z` TPS versus the simple `q_Z = 0`
   approximation. The conclusion is that mean recovery probability is positive
   and exact-minus-simple TPS remains negative.

All analyses reuse existing artifacts. No LLM or environment continuation calls
are made.

## Run

```bash
python3 -m rebuttal.sample_size_stability.experiment
```

The default run uses 300 independently drawn subsets per non-full sample size
and 300 inner bootstrap replicates per subset. For Tau2, interval recovery uses
an AUROC equivalence margin of `[-0.05, 0.05]`, rather than treating failure to
reject zero as equivalence. For HotpotQA, the inner interval is a prefix-only
bootstrap conditional on the cached per-prefix `q_Z` estimates; finite-rollout
uncertainty is analyzed separately in Experiment 4.

## Outputs

- `outputs/summary.md`: compact combined table;
- `outputs/summary.csv`: machine-readable combined summary;
- `outputs/*_subsamples.csv`: every subset-level estimate and interval;
- `outputs/*_metadata.json`: full-data anchors and declared conclusions;
- `outputs/run_metadata.json`: seeds, sample grids, and replicate counts.

## Tau2 task unit

The available predictor artifact contains 201 complete rows and 201 distinct
`task_id` values. The completed Tau2 sample therefore has a one-to-one
task-to-episode mapping, and subsampling operates directly on those 201 tasks.

## Interpretation

The experiment estimates stability for the effects observed in these datasets.
It must not be presented as a universal sample-size requirement for agentic UQ.
