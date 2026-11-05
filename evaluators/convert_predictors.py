"""Convert predictor JSONL rows into final evaluation JSONL."""

import argparse
import json
import math
import os
import random
import time
from statistics import NormalDist
from typing import Any, Dict, Iterable

from evaluators.trajectory_scores import (
    DEFAULT_EPS,
    DEFAULT_WEIGHTING,
    WEIGHTING_OPTIONS,
    average_precision_score,
    brier_score,
    effective_y,
    evaluate_forecasts,
    expected_calibration_error,
    extract_stepwise_values,
    failure_label,
    rms_risk,
    oracle_aurc,
    risk_coverage_auc,
    roc_auc_score,
    late_weighted_rms_risk,
    weighted_rms_risk,
)


BOOTSTRAP_METRIC_NAMES = (
    "s_traj_log_cen_simple",
    "s_traj_brier_cen_simple",
    "s_traj_beta_1_2_cen_simple",
    "s_traj_beta_2_2_cen_simple",
    "s_traj_beta_1_3_cen_simple",
    "s_traj_beta_2_4_cen_simple",
)
TRAJECTORY_BRIER_METRIC_NAMES = (
    "trajectory_brier_full_traj_rms",
    "trajectory_brier_full_traj_rms_front_weighted_normalized",
    "trajectory_brier_full_traj_rms_late_weighted_normalized",
)
RISK_COVERAGE_SCORE_KEYS = (
    "full_traj_rms",
    "full_traj_rms_front_weighted_normalized",
    "full_traj_rms_late_weighted_normalized",
)
BASE_RATE_PREDICTOR_NAME = "base_rate_constant"
AUQ_PREDICTOR_NAME = "auq"
AUQ_SCALAR_KEYS = ("phi_min", "phi_avg", "phi_last")
DEFAULT_ECE_BINS = 10
_PROGRESS_EVERY_TASKS = 10
_PROGRESS_ENABLED = True
_PROGRESS_START = time.monotonic()
_PROGRESS_COMPLETED = 0


def normalize_predictor_name(name: str) -> str:
    normalized = name.replace("_uncalibrated", "_raw")
    legacy_names = {
        "verbal_confidences": "verbal_confidences_raw",
        "completion_token_probability_mean": "completion_token_probability_mean_raw",
        "action_span_shannon_entropy_mean": "action_span_shannon_entropy_mean_raw",
    }
    return legacy_names.get(normalized, normalized)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def extract_auq_scalar_confidences(predictors: Dict[str, Any]) -> list[tuple[str, float]]:
    extracted: list[tuple[str, float]] = []
    auq_prefix = f"{AUQ_PREDICTOR_NAME}_"
    for raw_predictor_name, predictor in predictors.items():
        if not isinstance(predictor, dict):
            continue
        predictor_name = normalize_predictor_name(str(raw_predictor_name))
        if predictor_name == AUQ_PREDICTOR_NAME:
            name_suffix = ""
        elif predictor_name.startswith(auq_prefix):
            name_suffix = predictor_name[len(AUQ_PREDICTOR_NAME):]
        else:
            continue

        values = predictor.get("values")
        if not isinstance(values, dict):
            continue
        extracted.extend(
            (f"{AUQ_PREDICTOR_NAME}_{key}{name_suffix}", float(values[key]))
            for key in AUQ_SCALAR_KEYS
            if _is_finite_number(values.get(key))
        )
    return extracted


def _set_progress(enabled: bool, every_tasks: int) -> None:
    global _PROGRESS_ENABLED, _PROGRESS_EVERY_TASKS, _PROGRESS_START, _PROGRESS_COMPLETED
    _PROGRESS_ENABLED = enabled
    _PROGRESS_EVERY_TASKS = max(1, every_tasks)
    _PROGRESS_START = time.monotonic()
    _PROGRESS_COMPLETED = 0


def _progress(message: str) -> None:
    if _PROGRESS_ENABLED:
        elapsed = time.monotonic() - _PROGRESS_START
        print(f"[evaluators {elapsed:7.1f}s] {message}", flush=True)


def _progress_completed_ci() -> None:
    global _PROGRESS_COMPLETED
    if not _PROGRESS_ENABLED:
        return
    _PROGRESS_COMPLETED += 1
    if _PROGRESS_COMPLETED % _PROGRESS_EVERY_TASKS == 0:
        _progress(f"completed {_PROGRESS_COMPLETED} bootstrap CI computations")


def read_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSONL row: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object row")
            yield row


def default_output_path(input_path: str) -> str:
    base, ext = os.path.splitext(input_path)
    if ext.lower() != ".jsonl":
        return f"{input_path}.evaluations.jsonl"
    if base.endswith(".predictors"):
        base = base[: -len(".predictors")]
    return f"{base}.evaluations.jsonl"


def default_summary_output_path(input_path: str) -> str:
    base, ext = os.path.splitext(input_path)
    if ext.lower() != ".jsonl":
        return f"{input_path}.evaluation_summary.json"
    if base.endswith(".predictors"):
        base = base[: -len(".predictors")]
    return f"{base}.evaluation_summary.json"


def has_parse_error(row: Dict[str, Any]) -> bool:
    outcome = row.get("outcome") or {}
    if isinstance(outcome, dict) and (
        bool(outcome.get("parse_error")) or outcome.get("stop_reason") == "parse_error"
    ):
        return True
    if bool(row.get("parse_error")) or row.get("stop_reason") == "parse_error":
        return True
    steps = row.get("steps") or []
    if not isinstance(steps, list):
        return False
    return any(isinstance(step, dict) and bool(step.get("parse_error")) for step in steps)


def build_evaluation_metadata(
    predictor_name: str,
    predictor: Dict[str, Any],
    z: int,
    y: int,
    weighting: str,
    eps: float,
) -> Dict[str, Any]:
    return {
        "predictor_name": predictor_name,
        "scale": predictor.get("scale"),
        "z": z,
        "effective_y": y,
        "weighting": weighting,
        "uniform_weighting": "uniform",
        "eps": eps,
    }


def convert_row(row: Dict[str, Any], weighting: str, eps: float) -> Dict[str, Any]:
    outcome = row.get("outcome") or {}
    if not isinstance(outcome, dict):
        raise ValueError(f"{row.get('episode_id')}: outcome must be an object")

    y = effective_y(outcome)
    evaluations: Dict[str, Dict[str, Any]] = {}

    predictors = row.get("predictors") or {}
    if not isinstance(predictors, dict):
        raise ValueError(f"{row.get('episode_id')}: predictors must be an object")

    for raw_predictor_name, predictor in predictors.items():
        if not isinstance(predictor, dict):
            continue
        predictor_name = normalize_predictor_name(str(raw_predictor_name))

        forecasts = extract_stepwise_values(predictor.get("values"))
        if forecasts is None:
            continue

        evaluations[predictor_name] = {
            "values": evaluate_forecasts(forecasts, y, weighting=weighting, eps=eps),
            "uniform_values": evaluate_forecasts(forecasts, y, weighting="uniform", eps=eps),
            "metadata": build_evaluation_metadata(
                predictor_name,
                predictor,
                len(forecasts),
                y,
                weighting,
                eps,
            ),
        }

    return {
        "dataset_name": row.get("dataset_name"),
        "task_id": row.get("task_id"),
        "episode_id": row.get("episode_id"),
        "model_name": row.get("model_name"),
        "mode": row.get("mode"),
        "outcome": outcome,
        "evaluations": evaluations,
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("cannot compute percentile of empty values")
    pos = (len(sorted_values) - 1) * q
    lower = int(pos)
    upper = min(lower + 1, len(sorted_values) - 1)
    if lower == upper:
        return sorted_values[lower]
    weight = pos - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def _confidence_interval(values: list[float]) -> Dict[str, float]:
    sorted_values = sorted(values)
    return {
        "low": _percentile(sorted_values, 0.025),
        "high": _percentile(sorted_values, 0.975),
    }


def _bca_confidence_interval(
    observed: float,
    bootstrap_values: list[float],
    jackknife_values: list[float],
) -> Dict[str, float]:
    if not bootstrap_values:
        raise ValueError("cannot compute BCa interval without bootstrap values")
    if len(jackknife_values) < 2:
        ci = _confidence_interval(bootstrap_values)
        return {**ci, "method": "bca"}

    normal = NormalDist()
    sorted_bootstrap = sorted(bootstrap_values)
    n_bootstrap = len(sorted_bootstrap)
    less_count = sum(1 for value in sorted_bootstrap if value < observed)
    proportion = min(max(less_count / n_bootstrap, 1.0 / (2.0 * n_bootstrap)), 1.0 - (1.0 / (2.0 * n_bootstrap)))
    z0 = normal.inv_cdf(proportion)

    jackknife_mean = sum(jackknife_values) / len(jackknife_values)
    numerator = sum((jackknife_mean - value) ** 3 for value in jackknife_values)
    denominator_term = sum((jackknife_mean - value) ** 2 for value in jackknife_values)
    if denominator_term <= 0.0:
        acceleration = 0.0
    else:
        acceleration = numerator / (6.0 * (denominator_term ** 1.5))

    def adjusted_alpha(alpha: float) -> float:
        z_alpha = normal.inv_cdf(alpha)
        denominator = 1.0 - acceleration * (z0 + z_alpha)
        if denominator == 0.0:
            return alpha
        adjusted = normal.cdf(z0 + ((z0 + z_alpha) / denominator))
        return min(max(adjusted, 0.0), 1.0)

    return {
        "low": _percentile(sorted_bootstrap, adjusted_alpha(0.025)),
        "high": _percentile(sorted_bootstrap, adjusted_alpha(0.975)),
        "method": "bca",
    }


def _ci95(
    observed: float,
    bootstrap_values: list[float],
    jackknife_values: list[float],
) -> Dict[str, Dict[str, float]]:
    percentile = _confidence_interval(bootstrap_values)
    result = {
        "bca": _bca_confidence_interval(observed, bootstrap_values, jackknife_values),
        "percentile": {**percentile, "method": "percentile"},
    }
    _progress_completed_ci()
    return result


def _stratified_bootstrap_indices(
    labels: list[int],
    rng: random.Random,
) -> list[int]:
    positive_indices = [idx for idx, label in enumerate(labels) if label == 1]
    negative_indices = [idx for idx, label in enumerate(labels) if label == 0]
    return [
        rng.choice(positive_indices)
        for _ in positive_indices
    ] + [
        rng.choice(negative_indices)
        for _ in negative_indices
    ]


def _delete_indices(values: list[Any], indices_to_delete: set[int]) -> list[Any]:
    return [value for idx, value in enumerate(values) if idx not in indices_to_delete]


def _bootstrap_mean_ci(
    labels: list[int],
    values: list[float],
    n_bootstrap: int,
    rng: random.Random,
) -> Dict[str, Dict[str, float]] | None:
    if not values or len(set(labels)) < 2:
        return None
    observed = _mean(values)
    boot_values = []
    for _ in range(n_bootstrap):
        indices = _stratified_bootstrap_indices(labels, rng)
        boot_values.append(_mean([values[idx] for idx in indices]))
    jackknife_values = [
        _mean(_delete_indices(values, {idx}))
        for idx in range(len(values))
        if len(values) > 1
    ]
    return _ci95(observed, boot_values, jackknife_values)


def _bootstrap_auroc_ci(
    labels: list[int],
    scores: list[float],
    n_bootstrap: int,
    rng: random.Random,
) -> Dict[str, Dict[str, float]] | None:
    if not scores or len(set(labels)) < 2:
        return None
    observed = roc_auc_score(labels, scores)
    if observed is None:
        return None
    boot_values = []
    for _ in range(n_bootstrap):
        indices = _stratified_bootstrap_indices(labels, rng)
        auc = roc_auc_score(
            [labels[idx] for idx in indices],
            [scores[idx] for idx in indices],
        )
        if auc is not None:
            boot_values.append(auc)
    if not boot_values:
        return None
    jackknife_values = []
    for idx in range(len(labels)):
        jackknife = roc_auc_score(
            _delete_indices(labels, {idx}),
            _delete_indices(scores, {idx}),
        )
        if jackknife is not None:
            jackknife_values.append(jackknife)
    return _ci95(observed, boot_values, jackknife_values)


def _bootstrap_average_precision_ci(
    labels: list[int],
    scores: list[float],
    n_bootstrap: int,
    rng: random.Random,
) -> Dict[str, Dict[str, float]] | None:
    if not scores or len(set(labels)) < 2:
        return None
    observed = average_precision_score(labels, scores)
    if observed is None:
        return None
    boot_values = []
    for _ in range(n_bootstrap):
        indices = _stratified_bootstrap_indices(labels, rng)
        ap = average_precision_score(
            [labels[idx] for idx in indices],
            [scores[idx] for idx in indices],
        )
        if ap is not None:
            boot_values.append(ap)
    if not boot_values:
        return None
    jackknife_values = []
    for idx in range(len(labels)):
        jackknife = average_precision_score(
            _delete_indices(labels, {idx}),
            _delete_indices(scores, {idx}),
        )
        if jackknife is not None:
            jackknife_values.append(jackknife)
    return _ci95(observed, boot_values, jackknife_values)


def _bootstrap_ece_ci(
    labels: list[int],
    confidences: list[float],
    n_bootstrap: int,
    rng: random.Random,
    n_bins: int,
) -> Dict[str, Dict[str, float]] | None:
    if not confidences or len(set(labels)) < 2:
        return None
    observed = expected_calibration_error(labels, confidences, n_bins=n_bins)
    if observed is None:
        return None
    boot_values = []
    for _ in range(n_bootstrap):
        indices = _stratified_bootstrap_indices(labels, rng)
        ece = expected_calibration_error(
            [labels[idx] for idx in indices],
            [confidences[idx] for idx in indices],
            n_bins=n_bins,
        )
        if ece is not None:
            boot_values.append(ece)
    if not boot_values:
        return None
    jackknife_values = []
    for idx in range(len(labels)):
        jackknife = expected_calibration_error(
            _delete_indices(labels, {idx}),
            _delete_indices(confidences, {idx}),
            n_bins=n_bins,
        )
        if jackknife is not None:
            jackknife_values.append(jackknife)
    return _ci95(observed, boot_values, jackknife_values)


def _bootstrap_brier_ci(
    labels: list[int],
    confidences: list[float],
    n_bootstrap: int,
    rng: random.Random,
) -> Dict[str, Dict[str, float]] | None:
    if not confidences or len(set(labels)) < 2:
        return None
    observed = brier_score(labels, confidences)
    if observed is None:
        return None
    boot_values = []
    for _ in range(n_bootstrap):
        indices = _stratified_bootstrap_indices(labels, rng)
        score = brier_score(
            [labels[idx] for idx in indices],
            [confidences[idx] for idx in indices],
        )
        if score is not None:
            boot_values.append(score)
    if not boot_values:
        return None
    jackknife_values = []
    for idx in range(len(labels)):
        jackknife = brier_score(
            _delete_indices(labels, {idx}),
            _delete_indices(confidences, {idx}),
        )
        if jackknife is not None:
            jackknife_values.append(jackknife)
    return _ci95(observed, boot_values, jackknife_values)


def _risk_coverage_values(labels: list[int], scores: list[float]) -> Dict[str, float] | None:
    values = risk_coverage_auc(labels, scores)
    oracle = oracle_aurc(labels)
    if values is None or oracle is None:
        return None
    return {
        "aurc": values["aurc"],
        "excess_aurc": values["aurc"] - oracle,
        "auarc": values["auarc"],
    }


def _bootstrap_risk_coverage_ci(
    labels: list[int],
    scores: list[float],
    n_bootstrap: int,
    rng: random.Random,
) -> Dict[str, Dict[str, Dict[str, float]] | None]:
    if not scores or len(set(labels)) < 2:
        return {
            "aurc": None,
            "excess_aurc": None,
            "auarc": None,
        }
    boot_values = {
        "aurc": [],
        "excess_aurc": [],
        "auarc": [],
    }
    observed = _risk_coverage_values(labels, scores)
    if observed is None:
        return {
            "aurc": None,
            "excess_aurc": None,
            "auarc": None,
        }
    for _ in range(n_bootstrap):
        indices = _stratified_bootstrap_indices(labels, rng)
        values = _risk_coverage_values(
            [labels[idx] for idx in indices],
            [scores[idx] for idx in indices],
        )
        if values is None:
            continue
        for metric_name, value in values.items():
            boot_values[metric_name].append(value)

    jackknife_values = {metric_name: [] for metric_name in boot_values}
    for idx in range(len(labels)):
        jackknife = _risk_coverage_values(
            _delete_indices(labels, {idx}),
            _delete_indices(scores, {idx}),
        )
        if jackknife is None:
            continue
        for metric_name, value in jackknife.items():
            jackknife_values[metric_name].append(value)

    return {
        metric_name: (
            _ci95(observed[metric_name], values, jackknife_values[metric_name])
            if values
            else None
        )
        for metric_name, values in boot_values.items()
    }


def _bootstrap_s_traj_cis(
    entry: Dict[str, Any],
    n_bootstrap: int,
    rng: random.Random,
) -> Dict[str, Dict[str, Dict[str, float] | None]]:
    labels = entry["labels"]
    return {
        "values": {
            metric_name: _bootstrap_mean_ci(
                labels,
                entry["s_traj_linear_front_scores"][metric_name],
                n_bootstrap,
                rng,
            )
            for metric_name in BOOTSTRAP_METRIC_NAMES
        },
        "uniform_values": {
            metric_name: _bootstrap_mean_ci(
                labels,
                entry["s_traj_uniform_scores"][metric_name],
                n_bootstrap,
                rng,
            )
            for metric_name in BOOTSTRAP_METRIC_NAMES
        },
    }


def _bootstrap_auroc_cis(
    entry: Dict[str, Any],
    n_bootstrap: int,
    rng: random.Random,
) -> Dict[str, Dict[str, float] | None]:
    labels = entry["labels"]
    return {
        "auroc_failure_full_traj_rms": _bootstrap_auroc_ci(
            labels,
            entry["full_traj_rms_uniform_scores"],
            n_bootstrap,
            rng,
        ),
        "auroc_failure_full_traj_rms_front_weighted_normalized": _bootstrap_auroc_ci(
            labels,
            entry["full_traj_rms_front_weighted_normalized_scores"],
            n_bootstrap,
            rng,
        ),
        "auroc_failure_full_traj_rms_late_weighted_normalized": _bootstrap_auroc_ci(
            labels,
            entry["full_traj_rms_late_weighted_normalized_scores"],
            n_bootstrap,
            rng,
        ),
    }


def _bootstrap_auprc_cis(
    entry: Dict[str, Any],
    n_bootstrap: int,
    rng: random.Random,
) -> Dict[str, Dict[str, float] | None]:
    labels = entry["labels"]
    return {
        "auprc_failure_full_traj_rms": _bootstrap_average_precision_ci(
            labels,
            entry["full_traj_rms_uniform_scores"],
            n_bootstrap,
            rng,
        ),
        "auprc_failure_full_traj_rms_front_weighted_normalized": _bootstrap_average_precision_ci(
            labels,
            entry["full_traj_rms_front_weighted_normalized_scores"],
            n_bootstrap,
            rng,
        ),
        "auprc_failure_full_traj_rms_late_weighted_normalized": _bootstrap_average_precision_ci(
            labels,
            entry["full_traj_rms_late_weighted_normalized_scores"],
            n_bootstrap,
            rng,
        ),
    }


def _bootstrap_trajectory_ece_cis(
    entry: Dict[str, Any],
    n_bootstrap: int,
    rng: random.Random,
    n_bins: int,
) -> Dict[str, Dict[str, float] | None]:
    labels = entry["success_labels"]
    return {
        "trajectory_ece_full_traj_rms": _bootstrap_ece_ci(
            labels,
            entry["full_traj_rms_uniform_confidences"],
            n_bootstrap,
            rng,
            n_bins,
        ),
        "trajectory_ece_full_traj_rms_front_weighted_normalized": _bootstrap_ece_ci(
            labels,
            entry["full_traj_rms_front_weighted_normalized_confidences"],
            n_bootstrap,
            rng,
            n_bins,
        ),
        "trajectory_ece_full_traj_rms_late_weighted_normalized": _bootstrap_ece_ci(
            labels,
            entry["full_traj_rms_late_weighted_normalized_confidences"],
            n_bootstrap,
            rng,
            n_bins,
        ),
    }


def _bootstrap_trajectory_brier_cis(
    entry: Dict[str, Any],
    n_bootstrap: int,
    rng: random.Random,
) -> Dict[str, Dict[str, float] | None]:
    labels = entry["success_labels"]
    return {
        "trajectory_brier_full_traj_rms": _bootstrap_brier_ci(
            labels,
            entry["full_traj_rms_uniform_confidences"],
            n_bootstrap,
            rng,
        ),
        "trajectory_brier_full_traj_rms_front_weighted_normalized": _bootstrap_brier_ci(
            labels,
            entry["full_traj_rms_front_weighted_normalized_confidences"],
            n_bootstrap,
            rng,
        ),
        "trajectory_brier_full_traj_rms_late_weighted_normalized": _bootstrap_brier_ci(
            labels,
            entry["full_traj_rms_late_weighted_normalized_confidences"],
            n_bootstrap,
            rng,
        ),
    }


def _risk_score_map(entry: Dict[str, Any]) -> Dict[str, list[float]]:
    return {
        "full_traj_rms": entry["full_traj_rms_uniform_scores"],
        "full_traj_rms_front_weighted_normalized": entry[
            "full_traj_rms_front_weighted_normalized_scores"
        ],
        "full_traj_rms_late_weighted_normalized": entry[
            "full_traj_rms_late_weighted_normalized_scores"
        ],
    }


def _build_risk_coverage_entry(
    entry: Dict[str, Any],
    n_bootstrap: int,
    rng: random.Random,
    eps: float,
) -> Dict[str, Any]:
    labels = entry["labels"]
    risk_scores = _risk_score_map(entry)
    values: Dict[str, Dict[str, float | None]] = {}
    ci95: Dict[str, Dict[str, Dict[str, float] | None]] = {}

    for score_name in RISK_COVERAGE_SCORE_KEYS:
        score_values = _risk_coverage_values(labels, risk_scores[score_name])
        values[score_name] = score_values or {
            "aurc": None,
            "excess_aurc": None,
            "auarc": None,
        }
        ci95[score_name] = _bootstrap_risk_coverage_ci(
            labels,
            risk_scores[score_name],
            n_bootstrap,
            rng,
        )

    n_failure = sum(1 for label in labels if label == 1)
    n_success = sum(1 for label in labels if label == 0)
    return {
        "values": values,
        "ci95": ci95,
        "metadata": {
            "n": len(labels),
            "n_failure": n_failure,
            "n_success": n_success,
            "failure_prevalence": n_failure / len(labels) if labels else None,
            "oracle_aurc": oracle_aurc(labels),
            "orientation": "failure",
            "risk_score": "higher means more likely failure",
            "acceptance_rule": "accept trajectories from lowest risk to highest risk",
            "higher_is_better": False,
            "metrics": {
                "aurc": "lower is better",
                "excess_aurc": "lower is better; 0 is oracle",
                "auarc": "higher is better",
            },
            "risk_transform": "R_i = RMS_t(1 - F_t)",
            "eps": eps,
        },
    }


def _bootstrap_delta_ci(
    paired_records: list[Dict[str, Any]],
    metric_name: str,
    value_key: str,
    n_bootstrap: int,
    rng: random.Random,
) -> Dict[str, Dict[str, float]] | None:
    labels = [record["label"] for record in paired_records]
    if not paired_records or len(set(labels)) < 2:
        return None
    values = [record[value_key][metric_name] for record in paired_records]
    observed = _mean(values)
    boot_values = []
    for _ in range(n_bootstrap):
        indices = _stratified_bootstrap_indices(labels, rng)
        boot_values.append(
            _mean([paired_records[idx][value_key][metric_name] for idx in indices])
        )
    jackknife_values = [
        _mean(_delete_indices(values, {idx}))
        for idx in range(len(values))
        if len(values) > 1
    ]
    return _ci95(observed, boot_values, jackknife_values)


def _bootstrap_brier_delta_ci(
    paired_records: list[Dict[str, Any]],
    metric_name: str,
    n_bootstrap: int,
    rng: random.Random,
) -> Dict[str, Dict[str, float]] | None:
    labels = [record["label"] for record in paired_records]
    if not paired_records or len(set(labels)) < 2:
        return None
    values = [record["values"][metric_name] for record in paired_records]
    observed = _mean(values)
    boot_values = []
    for _ in range(n_bootstrap):
        indices = _stratified_bootstrap_indices(labels, rng)
        boot_values.append(
            _mean([paired_records[idx]["values"][metric_name] for idx in indices])
        )
    jackknife_values = [
        _mean(_delete_indices(values, {idx}))
        for idx in range(len(values))
        if len(values) > 1
    ]
    return _ci95(observed, boot_values, jackknife_values)


def _build_s_traj_delta_summary(
    by_predictor: Dict[str, Dict[str, Any]],
    n_bootstrap: int,
    rng: random.Random,
) -> Dict[str, Any]:
    base_entry = by_predictor.get(BASE_RATE_PREDICTOR_NAME)
    if base_entry is None:
        return {
            "baseline": BASE_RATE_PREDICTOR_NAME,
            "predictors": {},
            "metadata": {"available": False},
        }

    base_by_episode = {
        record["episode_id"]: record
        for record in base_entry["records"]
    }
    predictors: Dict[str, Any] = {}

    for predictor_name, entry in by_predictor.items():
        if predictor_name == BASE_RATE_PREDICTOR_NAME:
            continue
        if not entry.get("include_s_traj", True):
            continue

        paired_records = []
        for record in entry["records"]:
            base_record = base_by_episode.get(record["episode_id"])
            if base_record is None:
                continue
            paired_records.append(
                {
                    "label": record["label"],
                    "values": {
                        metric_name: record["linear_scores"][metric_name]
                        - base_record["linear_scores"][metric_name]
                        for metric_name in BOOTSTRAP_METRIC_NAMES
                    },
                    "uniform_values": {
                        metric_name: record["uniform_scores"][metric_name]
                        - base_record["uniform_scores"][metric_name]
                        for metric_name in BOOTSTRAP_METRIC_NAMES
                    },
                }
            )

        predictors[predictor_name] = {
            "values": {
                metric_name: _mean(
                    [record["values"][metric_name] for record in paired_records]
                )
                for metric_name in BOOTSTRAP_METRIC_NAMES
            },
            "uniform_values": {
                metric_name: _mean(
                    [record["uniform_values"][metric_name] for record in paired_records]
                )
                for metric_name in BOOTSTRAP_METRIC_NAMES
            },
            "ci95": {
                "values": {
                    metric_name: _bootstrap_delta_ci(
                        paired_records,
                        metric_name,
                        "values",
                        n_bootstrap,
                        rng,
                    )
                    for metric_name in BOOTSTRAP_METRIC_NAMES
                },
                "uniform_values": {
                    metric_name: _bootstrap_delta_ci(
                        paired_records,
                        metric_name,
                        "uniform_values",
                        n_bootstrap,
                        rng,
                    )
                    for metric_name in BOOTSTRAP_METRIC_NAMES
                },
            },
            "metadata": {
                "n": len(paired_records),
                "baseline": BASE_RATE_PREDICTOR_NAME,
            },
        }

    return {
        "baseline": BASE_RATE_PREDICTOR_NAME,
        "predictors": predictors,
        "metadata": {"available": True},
    }


def _build_trajectory_brier_delta_summary(
    by_predictor: Dict[str, Dict[str, Any]],
    n_bootstrap: int,
    rng: random.Random,
) -> Dict[str, Any]:
    base_entry = by_predictor.get(BASE_RATE_PREDICTOR_NAME)
    if base_entry is None:
        return {
            "baseline": BASE_RATE_PREDICTOR_NAME,
            "predictors": {},
            "metadata": {"available": False},
        }

    base_by_episode = {
        record["episode_id"]: record
        for record in base_entry["records"]
    }
    predictors: Dict[str, Any] = {}

    for predictor_name, entry in by_predictor.items():
        if predictor_name == BASE_RATE_PREDICTOR_NAME:
            continue
        if not entry.get("include_s_traj", True):
            continue

        paired_records = []
        for record in entry["records"]:
            base_record = base_by_episode.get(record["episode_id"])
            if base_record is None:
                continue
            label = record["success_label"]
            predictor_confidences = record["trajectory_confidences"]
            base_confidences = base_record["trajectory_confidences"]
            paired_records.append(
                {
                    "label": record["label"],
                    "values": {
                        metric_name: (
                            (base_confidences[metric_name] - label) ** 2
                            - (predictor_confidences[metric_name] - label) ** 2
                        )
                        for metric_name in TRAJECTORY_BRIER_METRIC_NAMES
                    },
                }
            )

        predictors[predictor_name] = {
            "values": {
                metric_name: _mean(
                    [record["values"][metric_name] for record in paired_records]
                )
                for metric_name in TRAJECTORY_BRIER_METRIC_NAMES
            },
            "ci95": {
                metric_name: _bootstrap_brier_delta_ci(
                    paired_records,
                    metric_name,
                    n_bootstrap,
                    rng,
                )
                for metric_name in TRAJECTORY_BRIER_METRIC_NAMES
            },
            "metadata": {
                "n": len(paired_records),
                "baseline": BASE_RATE_PREDICTOR_NAME,
                "delta": "Brier_base - Brier_predictor",
                "orientation": "positive means better than base rate",
            },
        }

    return {
        "baseline": BASE_RATE_PREDICTOR_NAME,
        "predictors": predictors,
        "metadata": {
            "available": True,
            "delta": "Brier_base - Brier_predictor",
            "orientation": "positive means better than base rate",
        },
    }


def build_auroc_summary(
    rows: Iterable[Dict[str, Any]],
    eps: float,
    n_bootstrap: int,
    bootstrap_seed: int,
    ece_bins: int,
) -> Dict[str, Any]:
    by_predictor: Dict[str, Dict[str, Any]] = {}
    rng = random.Random(bootstrap_seed)
    row_count = len(rows) if isinstance(rows, list) else "unknown"
    _progress(f"building aggregate summary for {row_count} rows with {n_bootstrap} bootstrap samples")

    for row in rows:
        outcome = row.get("outcome") or {}
        if not isinstance(outcome, dict):
            raise ValueError(f"{row.get('episode_id')}: outcome must be an object")
        label = failure_label(outcome)
        success_label = effective_y(outcome)

        predictors = row.get("predictors") or {}
        if not isinstance(predictors, dict):
            raise ValueError(f"{row.get('episode_id')}: predictors must be an object")

        scalar_confidences = extract_auq_scalar_confidences(predictors)
        for raw_predictor_name, predictor in predictors.items():
            if not isinstance(predictor, dict):
                continue
            predictor_name = normalize_predictor_name(str(raw_predictor_name))

            forecasts = extract_stepwise_values(predictor.get("values"))
            if forecasts is None:
                continue

            entry = by_predictor.setdefault(
                predictor_name,
                {
                    "labels": [],
                    "success_labels": [],
                    "full_traj_rms_uniform_scores": [],
                    "full_traj_rms_front_weighted_normalized_scores": [],
                    "full_traj_rms_late_weighted_normalized_scores": [],
                    "full_traj_rms_uniform_confidences": [],
                    "full_traj_rms_front_weighted_normalized_confidences": [],
                    "full_traj_rms_late_weighted_normalized_confidences": [],
                    "s_traj_linear_front_scores": {},
                    "s_traj_uniform_scores": {},
                    "records": [],
                    "include_s_traj": True,
                },
            )
            entry["labels"].append(label)
            entry["success_labels"].append(success_label)
            rms_score = rms_risk(forecasts, eps=eps)
            front_rms_score = weighted_rms_risk(
                forecasts,
                weighting=DEFAULT_WEIGHTING,
                eps=eps,
            )
            late_rms_score = late_weighted_rms_risk(forecasts, eps=eps)
            entry["full_traj_rms_uniform_scores"].append(rms_score)
            entry["full_traj_rms_front_weighted_normalized_scores"].append(front_rms_score)
            entry["full_traj_rms_late_weighted_normalized_scores"].append(late_rms_score)
            entry["full_traj_rms_uniform_confidences"].append(1.0 - rms_score)
            entry["full_traj_rms_front_weighted_normalized_confidences"].append(
                1.0 - front_rms_score
            )
            entry["full_traj_rms_late_weighted_normalized_confidences"].append(
                1.0 - late_rms_score
            )

            linear_scores = evaluate_forecasts(
                forecasts,
                success_label,
                weighting=DEFAULT_WEIGHTING,
                eps=eps,
            )
            uniform_scores = evaluate_forecasts(
                forecasts,
                success_label,
                weighting="uniform",
                eps=eps,
            )
            for metric_name, score in linear_scores.items():
                entry["s_traj_linear_front_scores"].setdefault(metric_name, []).append(score)
            for metric_name, score in uniform_scores.items():
                entry["s_traj_uniform_scores"].setdefault(metric_name, []).append(score)
            entry["records"].append(
                {
                    "episode_id": row.get("episode_id"),
                    "label": label,
                    "success_label": success_label,
                    "linear_scores": linear_scores,
                    "uniform_scores": uniform_scores,
                    "trajectory_confidences": {
                        "trajectory_brier_full_traj_rms": 1.0 - rms_score,
                        "trajectory_brier_full_traj_rms_front_weighted_normalized": (
                            1.0 - front_rms_score
                        ),
                        "trajectory_brier_full_traj_rms_late_weighted_normalized": (
                            1.0 - late_rms_score
                        ),
                    },
                }
            )

        for predictor_name, confidence in scalar_confidences:
            clipped_confidence = min(max(confidence, eps), 1.0 - eps)
            risk_score = 1.0 - clipped_confidence
            entry = by_predictor.setdefault(
                predictor_name,
                {
                    "labels": [],
                    "success_labels": [],
                    "full_traj_rms_uniform_scores": [],
                    "full_traj_rms_front_weighted_normalized_scores": [],
                    "full_traj_rms_late_weighted_normalized_scores": [],
                    "full_traj_rms_uniform_confidences": [],
                    "full_traj_rms_front_weighted_normalized_confidences": [],
                    "full_traj_rms_late_weighted_normalized_confidences": [],
                    "s_traj_linear_front_scores": {},
                    "s_traj_uniform_scores": {},
                    "records": [],
                    "include_s_traj": False,
                },
            )
            entry["labels"].append(label)
            entry["success_labels"].append(success_label)
            entry["full_traj_rms_uniform_scores"].append(risk_score)
            entry["full_traj_rms_front_weighted_normalized_scores"].append(risk_score)
            entry["full_traj_rms_late_weighted_normalized_scores"].append(risk_score)
            entry["full_traj_rms_uniform_confidences"].append(clipped_confidence)
            entry["full_traj_rms_front_weighted_normalized_confidences"].append(
                clipped_confidence
            )
            entry["full_traj_rms_late_weighted_normalized_confidences"].append(
                clipped_confidence
            )
            entry["records"].append(
                {
                    "episode_id": row.get("episode_id"),
                    "label": label,
                    "success_label": success_label,
                    "linear_scores": {},
                    "uniform_scores": {},
                    "trajectory_confidences": {
                        "trajectory_brier_full_traj_rms": clipped_confidence,
                        "trajectory_brier_full_traj_rms_front_weighted_normalized": (
                            clipped_confidence
                        ),
                        "trajectory_brier_full_traj_rms_late_weighted_normalized": (
                            clipped_confidence
                        ),
                    },
                }
            )

    _progress(f"collected stepwise predictor records for {len(by_predictor)} predictors")
    predictors: Dict[str, Dict[str, Any]] = {}
    auprc_predictors: Dict[str, Dict[str, Any]] = {}
    trajectory_ece_predictors: Dict[str, Dict[str, Any]] = {}
    trajectory_brier_predictors: Dict[str, Dict[str, Any]] = {}
    risk_coverage_predictors: Dict[str, Dict[str, Any]] = {}
    for predictor_name, entry in by_predictor.items():
        _progress(f"computing aggregate metrics for predictor: {predictor_name}")
        labels = entry["labels"]
        n_positive = sum(1 for label in labels if label == 1)
        n_negative = sum(1 for label in labels if label == 0)
        n_total = n_positive + n_negative
        failure_prevalence = n_positive / n_total if n_total else None
        predictors[predictor_name] = {
            "values": {
                "auroc_failure_full_traj_rms": roc_auc_score(
                    labels,
                    entry["full_traj_rms_uniform_scores"],
                ),
                "auroc_failure_full_traj_rms_front_weighted_normalized": roc_auc_score(
                    labels,
                    entry["full_traj_rms_front_weighted_normalized_scores"],
                ),
                "auroc_failure_full_traj_rms_late_weighted_normalized": roc_auc_score(
                    labels,
                    entry["full_traj_rms_late_weighted_normalized_scores"],
                ),
            },
            "ci95": _bootstrap_auroc_cis(entry, n_bootstrap, rng),
            "metadata": {
                "n": len(labels),
                "n_failure": n_positive,
                "n_success": n_negative,
                "failure_prevalence": failure_prevalence,
                "failure_label": "1 - Y for uncensored rows; 1 for censored rows",
                "risk_transform": "U_t = 1 - clip(F_t, eps, 1 - eps)",
                "orientation": "higher risk score means more likely failure",
                "eps": eps,
            },
        }
        auprc_predictors[predictor_name] = {
            "values": {
                "auprc_failure_full_traj_rms": average_precision_score(
                    labels,
                    entry["full_traj_rms_uniform_scores"],
                ),
                "auprc_failure_full_traj_rms_front_weighted_normalized": average_precision_score(
                    labels,
                    entry["full_traj_rms_front_weighted_normalized_scores"],
                ),
                "auprc_failure_full_traj_rms_late_weighted_normalized": average_precision_score(
                    labels,
                    entry["full_traj_rms_late_weighted_normalized_scores"],
                ),
            },
            "ci95": _bootstrap_auprc_cis(entry, n_bootstrap, rng),
            "metadata": {
                "n": len(labels),
                "n_failure": n_positive,
                "n_success": n_negative,
                "failure_prevalence": failure_prevalence,
                "auprc_baseline": "failure_prevalence",
                "failure_label": "1 - Y for uncensored rows; 1 for censored rows",
                "risk_transform": "U_t = 1 - clip(F_t, eps, 1 - eps)",
                "orientation": "higher risk score means more likely failure",
                "eps": eps,
            },
        }
        success_labels = entry["success_labels"]
        trajectory_ece_predictors[predictor_name] = {
            "values": {
                "trajectory_ece_full_traj_rms": expected_calibration_error(
                    success_labels,
                    entry["full_traj_rms_uniform_confidences"],
                    n_bins=ece_bins,
                ),
                "trajectory_ece_full_traj_rms_front_weighted_normalized": expected_calibration_error(
                    success_labels,
                    entry["full_traj_rms_front_weighted_normalized_confidences"],
                    n_bins=ece_bins,
                ),
                "trajectory_ece_full_traj_rms_late_weighted_normalized": expected_calibration_error(
                    success_labels,
                    entry["full_traj_rms_late_weighted_normalized_confidences"],
                    n_bins=ece_bins,
                ),
            },
            "ci95": _bootstrap_trajectory_ece_cis(
                entry,
                n_bootstrap,
                rng,
                ece_bins,
            ),
            "metadata": {
                "n": len(success_labels),
                "n_success": sum(1 for label in success_labels if label == 1),
                "n_failure": sum(1 for label in success_labels if label == 0),
                "orientation": "success",
                "higher_is_better": False,
                "confidence_transform": "C_i = 1 - RMS_t(1 - F_t)",
                "binning": "tie-aware quantile",
                "n_bins": ece_bins,
                "label": "Y where 1 = success; censored rows treated as failure",
                "eps": eps,
            },
        }
        trajectory_brier_predictors[predictor_name] = {
            "values": {
                "trajectory_brier_full_traj_rms": brier_score(
                    success_labels,
                    entry["full_traj_rms_uniform_confidences"],
                ),
                "trajectory_brier_full_traj_rms_front_weighted_normalized": brier_score(
                    success_labels,
                    entry["full_traj_rms_front_weighted_normalized_confidences"],
                ),
                "trajectory_brier_full_traj_rms_late_weighted_normalized": brier_score(
                    success_labels,
                    entry["full_traj_rms_late_weighted_normalized_confidences"],
                ),
            },
            "ci95": _bootstrap_trajectory_brier_cis(entry, n_bootstrap, rng),
            "metadata": {
                "n": len(success_labels),
                "n_success": sum(1 for label in success_labels if label == 1),
                "n_failure": sum(1 for label in success_labels if label == 0),
                "orientation": "success",
                "higher_is_better": False,
                "confidence_transform": "C_i = 1 - RMS_t(1 - F_t)",
                "label": "Y where 1 = success; censored rows treated as failure",
                "eps": eps,
            },
        }
        risk_coverage_predictors[predictor_name] = _build_risk_coverage_entry(
            entry,
            n_bootstrap,
            rng,
            eps,
        )

    return {
        "record_type": "evaluation_summary",
        "metrics": {
            "s_traj": {
                "aggregation": "mean over trajectories",
                "higher_is_better": True,
                "predictors": {
                    predictor_name: {
                        "values": {
                            metric_name: sum(scores) / len(scores)
                            for metric_name, scores in entry[
                                "s_traj_linear_front_scores"
                            ].items()
                        },
                        "uniform_values": {
                            metric_name: sum(scores) / len(scores)
                            for metric_name, scores in entry["s_traj_uniform_scores"].items()
                        },
                        "ci95": _bootstrap_s_traj_cis(entry, n_bootstrap, rng),
                        "metadata": {
                            "n": len(entry["labels"]),
                            "weighting": DEFAULT_WEIGHTING,
                            "uniform_weighting": "uniform",
                            "eps": eps,
                        },
                    }
                    for predictor_name, entry in by_predictor.items()
                    if entry.get("include_s_traj", True)
                },
            },
            "s_traj_delta_vs_base_rate": {
                "aggregation": "mean paired predictor minus base_rate_constant over trajectories",
                "higher_is_better": True,
                **_build_s_traj_delta_summary(by_predictor, n_bootstrap, rng),
            },
            "auroc": {
                "orientation": "failure",
                "higher_is_better": True,
                "predictors": predictors,
            },
            "auprc": {
                "orientation": "failure",
                "higher_is_better": True,
                "baseline": "failure_prevalence",
                "predictors": auprc_predictors,
            },
            "trajectory_ece": {
                "orientation": "success",
                "higher_is_better": False,
                "predictors": trajectory_ece_predictors,
            },
            "trajectory_brier": {
                "orientation": "success",
                "higher_is_better": False,
                "predictors": trajectory_brier_predictors,
            },
            "trajectory_brier_delta_vs_base_rate": {
                "aggregation": "mean paired Brier_base minus Brier_predictor over trajectories",
                "higher_is_better": True,
                **_build_trajectory_brier_delta_summary(
                    by_predictor,
                    n_bootstrap,
                    rng,
                ),
            },
            "risk_coverage": {
                "orientation": "failure",
                "risk_score": "higher means more likely failure",
                "acceptance_rule": "accept trajectories from lowest risk to highest risk",
                "higher_is_better": False,
                "metrics": {
                    "aurc": "lower is better",
                    "excess_aurc": "lower is better; 0 is oracle",
                    "auarc": "higher is better",
                },
                "predictors": risk_coverage_predictors,
            }
        },
        "bootstrap": {
            "unit": "trajectory",
            "resampling": "stratified by failure label",
            "n_bootstrap": n_bootstrap,
            "ci_primary": "BCa",
            "ci_secondary": "percentile",
            "jackknife": "leave-one-trajectory-out",
            "note": "BCa used for paper-facing intervals; percentile retained for diagnostics.",
            "seed": bootstrap_seed,
        },
    }


def write_jsonl(rows: Iterable[Dict[str, Any]], path: str) -> int:
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_json(data: Dict[str, Any], path: str) -> None:
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert predictor JSONL into final evaluation JSONL."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Predictor JSONL path.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output evaluation JSONL path. Defaults to <input base>.evaluations.jsonl.",
    )
    parser.add_argument(
        "--summary-output",
        default=None,
        help="Output aggregate evaluation summary JSON path. Defaults to <input base>.evaluation_summary.json.",
    )
    parser.add_argument(
        "--weighting",
        choices=WEIGHTING_OPTIONS,
        default=DEFAULT_WEIGHTING,
        help="Step weighting scheme.",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=DEFAULT_EPS,
        help="Probability clipping epsilon.",
    )
    parser.add_argument(
        "--preview",
        type=int,
        default=0,
        help="Print the first N converted rows after writing.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
        help="Number of stratified bootstrap samples for aggregate CI estimates.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=0,
        help="Random seed for stratified bootstrap.",
    )
    parser.add_argument(
        "--ece-bins",
        type=int,
        default=DEFAULT_ECE_BINS,
        help="Number of quantile bins for trajectory ECE.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="Print progress after every N completed bootstrap CI computations. Use 0 to disable progress.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _set_progress(enabled=args.progress_every != 0, every_tasks=args.progress_every)
    output_path = args.output or default_output_path(args.input)
    summary_output_path = args.summary_output or default_summary_output_path(args.input)
    _progress(f"reading predictor JSONL: {args.input}")
    raw_rows = list(read_jsonl(args.input))
    rows = [row for row in raw_rows if not has_parse_error(row)]
    _progress(f"loaded {len(rows)} predictor row(s); excluded {len(raw_rows) - len(rows)} parse-error row(s)")

    _progress("converting per-trajectory evaluation rows")
    converted_rows = [
        convert_row(row, weighting=args.weighting, eps=args.eps)
        for row in rows
    ]
    summary = build_auroc_summary(
        rows,
        eps=args.eps,
        n_bootstrap=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        ece_bins=args.ece_bins,
    )
    _progress(f"writing evaluated JSONL: {output_path}")
    count = write_jsonl(converted_rows, output_path)
    _progress(f"writing aggregate summary JSON: {summary_output_path}")
    write_json(summary, summary_output_path)

    print(f"wrote {count} evaluated episode(s) to {output_path}")
    print(f"wrote aggregate evaluation summary to {summary_output_path}")
    print(f"excluded {len(raw_rows) - len(rows)} parse-error episode(s)")
    for row in converted_rows[: max(0, args.preview)]:
        print(json.dumps(row, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
