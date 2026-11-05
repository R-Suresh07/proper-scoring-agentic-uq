# Alternative-calibrator sensitivity

This sensitivity experiment repeats the Tau2 Experiment 2A calibration comparison
with three calibrators fitted on identical held-out folds:

- regularized Platt scaling;
- weighted isotonic regression;
- monotone regularized beta calibration.

It reads the raw verbal-confidence stream from the existing predictor JSONL.
It does not modify or depend on the precomputed Platt stream.

## Run

```bash
python3 -m rebuttal.alternative_calibrator_sensitivity.experiment
```

The default analysis uses the 201 complete Tau2 episodes, the paper's
linear-front calibration/evaluation weights, two-fold cross-fitting, 1,000
paired group-bootstrap replicates, and seed `24680`.

Outputs are written to this directory's `outputs/` subdirectory:

- `table.md`: paired-difference table;
- `paired_deltas.csv`: point estimates, bootstrap SEs, and percentile CIs;
- `estimates.csv`: raw and calibrated metric levels;
- `cross_fitted_predictions.jsonl`: auditable held-out forecasts and fold IDs;
- `diagnostics.json`: fold and calibrator diagnostics.

## Grouping

By default `episode_id` is the cross-fitting and bootstrap group, matching the
submitted Experiment 2A pipeline.

To use a grouping field already present in the predictor JSONL:

```bash
python3 -m rebuttal.alternative_calibrator_sensitivity.experiment \
  --group-field task_id
```

To use an external task-cluster definition, provide a CSV containing
`episode_id,group_id`:

```bash
python3 -m rebuttal.alternative_calibrator_sensitivity.experiment \
  --group-map rebuttal/tau2_task_groups.csv
```

No group is allowed to cross the calibration-training/held-out boundary.

## Statistical interpretation

The confidence intervals use paired resampling: a bootstrap replicate applies
the same sampled groups to the raw and calibrated streams before taking their
difference. Calibration maps and folds are fitted once, so these intervals are
conditional on the declared cross-fitting assignment; they do not refit a
calibrator inside every bootstrap replicate.
