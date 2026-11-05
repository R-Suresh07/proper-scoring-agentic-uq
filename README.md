<div align="center">

# Proper Scoring Rules for Agentic Uncertainty Quantification

**Evaluate the confidence an agent reports throughout its trajectory.**

[![NeurIPS 2026 Accepted](https://img.shields.io/badge/NeurIPS_2026-Accepted-6842C2)](https://arxiv.org/abs/2605.24756)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](#-quick-start)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

[📄 Paper](https://arxiv.org/abs/2605.24756) · [Quick start](#-quick-start) · [Reproduce results](#-reproduce-the-experiments) · [Run agents](HARNESS_SETUP.md) · [Evaluation protocol](#-report-an-evaluation)

</div>

---

## 💡 Why this work?

An agent can report confidence at every step: before a search, after a tool
response, or while deciding what to do next. Evaluating that entire stream
requires more than a final confidence value.

**Trajectory Proper Score (TPS)** aggregates proper scoring rules across a
predeclared sequence of checkpoints. It evaluates probability quality across
the trajectory and includes a treatment of administratively censored runs.
Ranking metrics remain useful, but can miss probability-scale errors that TPS
detects.

| 🎯 Evaluate | 🔬 Reproduce | 🤖 Experiment |
| :--- | :--- | :--- |
| Log, Brier, and beta-family scoring with configurable checkpoint weights | Cached numerical inputs, result tables, figures, and sensitivity analyses | Agent harnesses, benchmark adapters, prompts, and generation configs |

## ⚡ Quick start

Use **Python 3.12** and run commands from the repository root.

```bash
# Install the project
python -m pip install -e .

# Check the implementation
python -m unittest discover -s tests

# Run the main calibration comparison
python -m experiments.experiment_2 --output-dir outputs/reruns/experiment_2
```

### Score a trajectory in Python

```python
from evaluators.trajectory_scores import score_log, weighted_score

confidence = [0.35, 0.55, 0.80]  # Per-checkpoint probability of eventual success
outcome = 1                    # Observed terminal success

tps = weighted_score(
    confidence,
    outcome,
    score_log,
    weighting="uniform",
    eps=1e-6,
)
print(f"Log TPS: {tps:.4f}")  # Higher is better
```

This example uses a fully observed binary outcome. See
[Report an evaluation](#-report-an-evaluation) for protocol choices.

## 🔬 Reproduce the experiments

Follow the paper from each empirical question to its implementation:

| Analysis | Paper section | Implementation |
| :--- | :--- | :--- |
| **Calibration-invariance gap** — recalibration versus probability quality and ranking | [§6.1](https://arxiv.org/html/2605.24756#S6.SS1), [Appendix D](https://arxiv.org/html/2605.24756#A4) | [experiment_2.py](experiments/experiment_2.py) |
| **Fixed-rank sensitivity** — vary probability scale with rank inputs held fixed | [Appendix E](https://arxiv.org/html/2605.24756#A5) | [experiment_2b.py](experiments/experiment_2b.py) |
| **Controlled censoring** — validate scoring under artificial stopping | [§6.2](https://arxiv.org/html/2605.24756#S6.SS2), [Appendix I.1](https://arxiv.org/html/2605.24756#A9.SS1) | [experiment_3_stage1.py](experiments/experiment_3_stage1.py) |
| **Natural censoring on WebShop** — compare complete-only and censored-aware evaluation | [§6.3](https://arxiv.org/html/2605.24756#S6.SS3), [Appendix I.2](https://arxiv.org/html/2605.24756#A9.SS2) | [experiment_3_stage2.py](experiments/experiment_3_stage2.py) |
| **HotpotQA continuation audit** — estimate continuation success and the exact-score correction | [Appendix H.2](https://arxiv.org/html/2605.24756#A8.SS2) | [qz_mc_exact_score_demo.py](experiments/qz_mc_exact_score_demo.py) |
| **Alternative calibrators** — compare Platt, isotonic, and beta calibration | [Calibration background: Appendix D](https://arxiv.org/html/2605.24756#A4); comparison added in revised Appendix D.1 | [Calibrator analysis](rebuttal/alternative_calibrator_sensitivity/README.md) |
| **Continuation budgets** — vary the number of cached rollout outcomes | [Audit background: Appendix H](https://arxiv.org/html/2605.24756#A8); supplementary rollout-budget analysis | [Rollout-budget analysis](rebuttal/qz_rollout_sensitivity/README.md) |
| **Sample-size stability** — subsample the evaluated trajectories | Revised manuscript, Appendix M; see the [analysis protocol](rebuttal/sample_size_stability/README.md) | [sample_size_stability/experiment.py](rebuttal/sample_size_stability/experiment.py) |

Section links target the current public arXiv version. The revised manuscript's
additional calibrator and sample-size analyses are included in this repository.
`experiment_1.py` is an additional synthetic-stream implementation check.

**Tau2 task IDs:** [rebuttal/tau2_task_ids.csv](rebuttal/tau2_task_ids.csv)
lists the 201 uncensored episodes with domain-qualified task IDs, calibration
folds, and outcome labels. Each episode corresponds to a distinct task, so
episode-level bootstrap resampling is also task-level resampling for this cohort.

Run the fixed-rank comparison after the main calibration experiment:

```bash
python -m experiments.experiment_2b --exp2a-table outputs/reruns/experiment_2/verbal_confidence_calibration_invariance.csv --output-dir outputs/reruns/experiment_2b
```

<details>
<summary><strong>🧪 More experiment commands</strong></summary>

```bash
python -m experiments.experiment_1 --output-dir outputs/reruns/experiment_1
python -m experiments.experiment_3_stage1 --output-dir outputs/reruns/experiment_3_stage1
python -m experiments.experiment_3_stage2 --output-dir outputs/reruns/experiment_3_stage2
python -m experiments.qz_mc_exact_score_demo --output-dir outputs/reruns/qz_mc_exact_score_demo
python -m rebuttal.alternative_calibrator_sensitivity.experiment --output-dir outputs/reruns/calibrators
python -m rebuttal.qz_rollout_sensitivity.experiment --output-dir outputs/reruns/rollout_budget
python -m rebuttal.sample_size_stability.experiment --output-dir outputs/reruns/sample_size
```

Use `--help` to inspect each script's settings. The main calibration comparison
uses linear-front weights, clipping `1e-6`, seed `24680`, and 1,000 bootstrap
replicates. The sample-size suite can take substantially longer.

Bundled reference results are retained from the original analyses. Current rank
calculations preserve constant confidence streams across trajectory lengths;
floating-point tie handling can produce small differences from historical rank
statistics. Use a rerun's own tables together and record its environment and seed.

</details>

<details>
<summary><strong>📌 Tau2 cohort at a glance</strong></summary>

| Cohort | Airline | Retail | Telecom | Total |
| :--- | ---: | ---: | ---: | ---: |
| Full cached run | 50 | 114 | 114 | **278** |
| Uncensored evaluation | 50 | 113 | 38 | **201** |

Experiments 2/2B use the uncensored cohort. Its Platt forecasts are refitted
within that cohort, and its base-rate reference is `89/201`. The generation
configuration requests the full 278-task cohort; fresh runs may yield a
different number of clean terminal outcomes.

[Domain-qualified task IDs and folds](rebuttal/tau2_task_ids.csv)

Rebuild the uncensored calibration input with
`python -m tools.prepare_tau2_calibration`. This refits the calibrator within
the uncensored cohort; filtering the full cached calibrated stream alone
does not produce the same fit.

</details>

## 🤖 Run new agent trajectories

Harness integrations cover **StrategyQA**, **HotpotQA**, **Tau2-Bench**,
**ALFWorld**, and **WebShop**.

1. Follow the benchmark-specific instructions in [HARNESS_SETUP.md](HARNESS_SETUP.md).
2. Copy `.env.example` to `.env` and supply your own credentials.
3. Select a configuration from `configs/` and run the corresponding harness.

External environments, datasets, models, and retrieval indexes are acquired
separately. New agent runs may incur API charges. Cached analysis inputs are
not resumable environment states.

## 🗂️ What's inside

```text
.
├── evaluators/       # Proper scores, weights, and diagnostic metrics
├── predictors/       # Confidence extraction and calibration
├── experiments/      # Main analyses and figure scripts
├── rebuttal/         # Supplementary robustness analyses and Tau2 IDs
├── core/             # Agent loops, parsing, and trace logging
├── runners/          # Benchmark execution entrypoints
├── benchmarks/       # Benchmark integrations
├── models/           # Model client
├── data/             # Dataset loaders
├── configs/          # Generation settings
├── prompts/          # Prompt templates and exemplars
├── outputs/          # Cached numerical inputs and reference results
├── tests/            # Unit and regression tests
└── tools/            # Data preparation and analysis utilities
```

## 📋 Report an evaluation

Use **log TPS** as the primary probability-quality score and **Brier TPS** as a
bounded sensitivity check. Report task success alongside TPS.

Predeclare the score family, checkpoint weights, clipping, calibration split,
stopping classification, and resampling unit. Report the continuation estimator
and its uncertainty when using estimated continuation probabilities.

> **Scope:** The censoring reduction concerns administrative stopping. It does
> not establish validity for confidence-triggered stopping. TPS evaluates
> probability quality under the declared policy; it does not certify capability
> or safety.

## 📚 Documentation

| Guide | Contents |
| :--- | :--- |
| [Harness setup](HARNESS_SETUP.md) | Environments, credentials, and new agent runs |
| [Calibrator sensitivity](rebuttal/alternative_calibrator_sensitivity/README.md) | Folds, grouping, and paired resampling |
| [Continuation budgets](rebuttal/qz_rollout_sensitivity/README.md) | Cached rollouts and nested bootstrap |
| [Sample-size stability](rebuttal/sample_size_stability/README.md) | Subsampling protocol and interpretation |

## 📄 License

Project code is released under **[Apache-2.0](LICENSE)**. External benchmark
code and data retain their respective terms.

Cached inputs contain numerical forecasts, outcome labels, identifiers, and
stopping information. Raw conversations and downloaded benchmark corpora are
excluded. Obtain external benchmark environments and datasets from their
upstream projects and follow their respective licenses and access terms.
