"""Run Tau2, WebShop, and HotpotQA sample-size stability analyses.

No model calls are made. The analysis reuses the submitted predictor artifacts,
WebShop traces, and cached HotpotQA continuation audit.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluators.trajectory_scores import (  # noqa: E402
    roc_auc_score,
    score_log,
    weighted_score,
)
from experiments.experiment_3_stage2 import (  # noqa: E402
    CENSORED_STOP_REASON,
    COMPLETED_STOP_REASON,
    load_trajectories,
    score_stream,
)
from rebuttal.alternative_calibrator_sensitivity.calibrators import (  # noqa: E402
    PlattCalibrator,
)
from rebuttal.alternative_calibrator_sensitivity.experiment import (  # noqa: E402
    Episode,
    make_two_group_folds,
    metric_value,
    read_episodes,
    step_weighted_training_rows,
    trajectory_scalar,
)


TAU2_DEFAULT = Path(
    "outputs/traces/gemma4-31b/"
    "auq_uam_tau2_all_gemma_4_31b.predictors.jsonl"
)
WEBSHOP_DEFAULT = Path(
    "outputs/traces/gemma4-31b/"
    "auq_uam_webshop_test_500_gemma_4_31b.predictors.jsonl"
)
HOTPOT_DEFAULT = Path(
    "outputs/experiments/qz_mc_exact_score_demo/prefix_scores.csv"
)
WEBSHOP_PREDICTOR = "verbal_confidences_platt_split"
HOTPOT_PREDICTOR = "verbal_confidences_platt_split"
TAU2_AUROC_EQUIVALENCE_MARGIN = 0.05


@dataclass(frozen=True)
class Interval:
    low: float
    high: float

    @property
    def width(self) -> float:
        return self.high - self.low


@dataclass(frozen=True)
class HotpotPrefix:
    prefix_id: str
    m_valid: int
    successes: int
    qhat: float
    simple: float
    exact: float
    delta: float
    correction_coefficient: float


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean requires at least one value")
    return sum(values) / len(values)


def percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = quantile * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def interval(values: Sequence[float]) -> Interval:
    return Interval(percentile(values, 0.025), percentile(values, 0.975))


def standard_deviation(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    center = mean(values)
    return math.sqrt(
        sum((value - center) ** 2 for value in values) / (len(values) - 1)
    )


def summarize_outer(
    dataset: str,
    sample_size: int,
    rows: Sequence[dict[str, float | bool]],
    fields: Sequence[str],
    full_signs: dict[str, int],
    qualitative: Callable[[dict[str, float | bool]], bool],
    inferential: Callable[[dict[str, float | bool]], bool],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for field in fields:
        estimates = [float(row[field]) for row in rows]
        widths = [float(row[f"{field}_ci_width"]) for row in rows]
        sign = full_signs[field]
        output.append(
            {
                "dataset": dataset,
                "sample_size": sample_size,
                "quantity": field,
                "outer_reps": len(rows),
                "median_estimate": percentile(estimates, 0.5),
                "estimate_p05": percentile(estimates, 0.05),
                "estimate_p95": percentile(estimates, 0.95),
                "estimate_sd": standard_deviation(estimates),
                "median_ci_width": percentile(widths, 0.5),
                "ci_width_p05": percentile(widths, 0.05),
                "ci_width_p95": percentile(widths, 0.95),
                "probability_full_data_sign": mean(
                    [
                        1.0
                        if (value > 0 and sign > 0)
                        or (value < 0 and sign < 0)
                        or (value == 0 and sign == 0)
                        else 0.0
                        for value in estimates
                    ]
                ),
                "probability_qualitative_conclusion": mean(
                    [1.0 if qualitative(row) else 0.0 for row in rows]
                ),
                "probability_inferential_conclusion": mean(
                    [1.0 if inferential(row) else 0.0 for row in rows]
                ),
            }
        )
    return output


def proportional_stratified_sample(
    negative: Sequence[Any],
    positive: Sequence[Any],
    size: int,
    rng: random.Random,
) -> list[Any]:
    if size > len(negative) + len(positive):
        raise ValueError("sample size exceeds available rows")
    positive_count = round(size * len(positive) / (len(negative) + len(positive)))
    positive_count = min(max(positive_count, 2), len(positive))
    negative_count = size - positive_count
    if negative_count < 2:
        negative_count = 2
        positive_count = size - negative_count
    if negative_count > len(negative):
        negative_count = len(negative)
        positive_count = size - negative_count
    return [
        *rng.sample(list(negative), negative_count),
        *rng.sample(list(positive), positive_count),
    ]


def cross_fit_platt(
    episodes: Sequence[Episode],
) -> dict[str, tuple[float, ...]]:
    folds = make_two_group_folds(episodes)
    predictions: dict[str, tuple[float, ...]] = {}
    for heldout_fold in (0, 1):
        training = [
            episode
            for episode in episodes
            if folds[episode.group_id] != heldout_fold
        ]
        heldout = [
            episode
            for episode in episodes
            if folds[episode.group_id] == heldout_fold
        ]
        train_p, train_y, train_w = step_weighted_training_rows(training)
        calibrator = PlattCalibrator()
        calibrator.fit(train_p, train_y, train_w)
        for episode in heldout:
            predictions[episode.episode_id] = tuple(
                calibrator.predict(value) for value in episode.raw
            )
    return predictions


def tau2_inner_intervals(
    episodes: Sequence[Episode],
    calibrated: dict[str, tuple[float, ...]],
    reps: int,
    rng: random.Random,
) -> tuple[Interval, Interval]:
    raw_tps = [
        weighted_score(
            episode.raw,
            episode.y,
            score_log,
            weighting="linear_front",
        )
        for episode in episodes
    ]
    calibrated_tps = [
        weighted_score(
            calibrated[episode.episode_id],
            episode.y,
            score_log,
            weighting="linear_front",
        )
        for episode in episodes
    ]
    raw_risk = [
        1.0 - trajectory_scalar(episode.raw)
        for episode in episodes
    ]
    calibrated_risk = [
        1.0 - trajectory_scalar(calibrated[episode.episode_id])
        for episode in episodes
    ]
    failure_labels = [1 - episode.y for episode in episodes]
    negative_indices = [
        index for index, episode in enumerate(episodes) if episode.y == 0
    ]
    positive_indices = [
        index for index, episode in enumerate(episodes) if episode.y == 1
    ]
    tps_deltas: list[float] = []
    auroc_deltas: list[float] = []
    for _ in range(reps):
        indices = [
            *[
                rng.choice(negative_indices)
                for _ in negative_indices
            ],
            *[
                rng.choice(positive_indices)
                for _ in positive_indices
            ],
        ]
        tps_deltas.append(
            mean(
                [
                    calibrated_tps[index] - raw_tps[index]
                    for index in indices
                ]
            )
        )
        sampled_labels = [failure_labels[index] for index in indices]
        raw_auc = roc_auc_score(
            sampled_labels,
            [raw_risk[index] for index in indices],
        )
        calibrated_auc = roc_auc_score(
            sampled_labels,
            [calibrated_risk[index] for index in indices],
        )
        if raw_auc is None or calibrated_auc is None:
            raise RuntimeError("stratified Tau2 bootstrap lost an outcome class")
        auroc_deltas.append(calibrated_auc - raw_auc)
    return interval(tps_deltas), interval(auroc_deltas)


def run_tau2(
    input_path: Path,
    sizes: Sequence[int],
    outer_reps: int,
    inner_reps: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    episodes = read_episodes(
        input_path,
        predictor_name="verbal_confidences_raw",
        group_field="task_id",
        group_map=None,
    )
    negative = [episode for episode in episodes if episode.y == 0]
    positive = [episode for episode in episodes if episode.y == 1]
    full_calibrated = cross_fit_platt(episodes)
    raw = {episode.episode_id: episode.raw for episode in episodes}
    full_tps_delta = (
        metric_value(episodes, full_calibrated, "tps_log")
        - metric_value(episodes, raw, "tps_log")
    )
    full_auroc_delta = (
        metric_value(episodes, full_calibrated, "auroc")
        - metric_value(episodes, raw, "auroc")
    )
    rng = random.Random(seed)
    summary: list[dict[str, Any]] = []
    detail: list[dict[str, Any]] = []
    for size in sizes:
        if size > len(episodes):
            continue
        iterations = 1 if size == len(episodes) else outer_reps
        rows: list[dict[str, float | bool]] = []
        for outer_index in range(iterations):
            subset = (
                list(episodes)
                if size == len(episodes)
                else proportional_stratified_sample(
                    negative,
                    positive,
                    size,
                    rng,
                )
            )
            calibrated = cross_fit_platt(subset)
            subset_raw = {episode.episode_id: episode.raw for episode in subset}
            tps_delta = (
                metric_value(subset, calibrated, "tps_log")
                - metric_value(subset, subset_raw, "tps_log")
            )
            auroc_delta = (
                metric_value(subset, calibrated, "auroc")
                - metric_value(subset, subset_raw, "auroc")
            )
            tps_ci, auroc_ci = tau2_inner_intervals(
                subset,
                calibrated,
                inner_reps,
                rng,
            )
            row: dict[str, float | bool] = {
                "delta_tps": tps_delta,
                "delta_auroc": auroc_delta,
                "delta_tps_ci_low": tps_ci.low,
                "delta_tps_ci_high": tps_ci.high,
                "delta_tps_ci_width": tps_ci.width,
                "delta_auroc_ci_low": auroc_ci.low,
                "delta_auroc_ci_high": auroc_ci.high,
                "delta_auroc_ci_width": auroc_ci.width,
            }
            rows.append(row)
            detail.append(
                {
                    "dataset": "Tau2",
                    "sample_size": size,
                    "outer_index": outer_index,
                    **row,
                }
            )
        summary.extend(
            summarize_outer(
                "Tau2",
                size,
                rows,
                fields=("delta_tps", "delta_auroc"),
                full_signs={
                    "delta_tps": 1 if full_tps_delta > 0 else -1,
                    "delta_auroc": 1 if full_auroc_delta > 0 else -1,
                },
                qualitative=lambda row: (
                    float(row["delta_tps"]) > 0.0
                    and abs(float(row["delta_auroc"])) <= 0.05
                ),
                inferential=lambda row: (
                    float(row["delta_tps_ci_low"]) > 0.0
                    and float(row["delta_auroc_ci_low"])
                    >= -TAU2_AUROC_EQUIVALENCE_MARGIN
                    and float(row["delta_auroc_ci_high"])
                    <= TAU2_AUROC_EQUIVALENCE_MARGIN
                ),
            )
        )
    metadata = {
        "dataset": "Tau2",
        "available_episodes": len(episodes),
        "available_groups_from_task_id": len(
            {episode.group_id for episode in episodes}
        ),
        "grouping_note": (
            "Each complete episode has a distinct domain-qualified task_id; "
            "task and episode resampling units coincide."
        ),
        "full_delta_tps": full_tps_delta,
        "full_delta_auroc": full_auroc_delta,
        "qualitative_conclusion": "delta_tps > 0 and abs(delta_auroc) <= 0.05",
        "inferential_conclusion": (
            "TPS CI lies above zero and the AUROC CI lies entirely within "
            "[-0.05, 0.05]"
        ),
        "outer_reps": outer_reps,
        "inner_bootstrap_reps": inner_reps,
        "detail": detail,
    }
    return summary, metadata


def webshop_scores(
    input_path: Path,
) -> tuple[list[float], list[float]]:
    trajectories, _ = load_trajectories(
        input_path,
        predictors=[WEBSHOP_PREDICTOR],
        eps=1e-6,
    )
    complete: list[float] = []
    censored: list[float] = []
    for trajectory in trajectories:
        forecasts = trajectory.forecasts_by_predictor[
            WEBSHOP_PREDICTOR
        ]["linear_front"]
        if trajectory.stop_reason == COMPLETED_STOP_REASON:
            assert trajectory.y is not None
            complete.append(
                score_stream(
                    forecasts,
                    trajectory.y,
                    score_log,
                    "linear_front",
                )
            )
        elif trajectory.stop_reason == CENSORED_STOP_REASON:
            censored.append(
                score_stream(forecasts, 0, score_log, "linear_front")
            )
    if (len(complete), len(censored)) != (163, 145):
        raise RuntimeError(
            f"unexpected WebShop composition: {len(complete)}, {len(censored)}"
        )
    return complete, censored


def webshop_delta(
    complete: Sequence[float],
    censored: Sequence[float],
) -> tuple[float, float, float]:
    complete_only = mean(complete)
    combined = mean([*complete, *censored])
    return complete_only, combined, combined - complete_only


def webshop_inner_interval(
    complete: Sequence[float],
    censored: Sequence[float],
    reps: int,
    rng: random.Random,
) -> tuple[Interval, Interval, Interval]:
    complete_only_values = []
    combined_values = []
    deltas = []
    for _ in range(reps):
        sampled_complete = [rng.choice(complete) for _ in complete]
        sampled_censored = [rng.choice(censored) for _ in censored]
        complete_only, combined, delta = webshop_delta(
            sampled_complete,
            sampled_censored,
        )
        complete_only_values.append(complete_only)
        combined_values.append(combined)
        deltas.append(delta)
    return (
        interval(complete_only_values),
        interval(combined_values),
        interval(deltas),
    )


def run_webshop(
    input_path: Path,
    sizes: Sequence[int],
    outer_reps: int,
    inner_reps: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    complete, censored = webshop_scores(input_path)
    full_complete, full_combined, full_delta = webshop_delta(complete, censored)
    rng = random.Random(seed)
    summary: list[dict[str, Any]] = []
    detail: list[dict[str, Any]] = []
    total = len(complete) + len(censored)
    for size in sizes:
        if size > total:
            continue
        n_censored = round(size * len(censored) / total)
        n_censored = min(max(n_censored, 1), len(censored))
        n_complete = size - n_censored
        if n_complete > len(complete):
            n_complete = len(complete)
            n_censored = size - n_complete
        iterations = 1 if size == total else outer_reps
        rows: list[dict[str, float | bool]] = []
        for outer_index in range(iterations):
            subset_complete = (
                list(complete)
                if n_complete == len(complete)
                else rng.sample(complete, n_complete)
            )
            subset_censored = (
                list(censored)
                if n_censored == len(censored)
                else rng.sample(censored, n_censored)
            )
            complete_only, combined, delta = webshop_delta(
                subset_complete,
                subset_censored,
            )
            complete_ci, combined_ci, delta_ci = webshop_inner_interval(
                subset_complete,
                subset_censored,
                inner_reps,
                rng,
            )
            row: dict[str, float | bool] = {
                "complete_only_tps": complete_only,
                "complete_only_tps_ci_low": complete_ci.low,
                "complete_only_tps_ci_high": complete_ci.high,
                "complete_only_tps_ci_width": complete_ci.width,
                "censored_aware_tps": combined,
                "censored_aware_tps_ci_low": combined_ci.low,
                "censored_aware_tps_ci_high": combined_ci.high,
                "censored_aware_tps_ci_width": combined_ci.width,
                "delta_censoring": delta,
                "delta_censoring_ci_low": delta_ci.low,
                "delta_censoring_ci_high": delta_ci.high,
                "delta_censoring_ci_width": delta_ci.width,
            }
            rows.append(row)
            detail.append(
                {
                    "dataset": "WebShop",
                    "sample_size": size,
                    "n_complete": n_complete,
                    "n_censored": n_censored,
                    "outer_index": outer_index,
                    **row,
                }
            )
        summary.extend(
            summarize_outer(
                "WebShop",
                size,
                rows,
                fields=(
                    "complete_only_tps",
                    "censored_aware_tps",
                    "delta_censoring",
                ),
                full_signs={
                    "complete_only_tps": 1 if full_complete > 0 else -1,
                    "censored_aware_tps": 1 if full_combined > 0 else -1,
                    "delta_censoring": 1 if full_delta > 0 else -1,
                },
                qualitative=lambda row: (
                    float(row["delta_censoring"]) > 0.0
                ),
                inferential=lambda row: (
                    float(row["delta_censoring_ci_low"]) > 0.0
                ),
            )
        )
    metadata = {
        "dataset": "WebShop",
        "available_complete": len(complete),
        "available_censored": len(censored),
        "full_complete_only_tps": full_complete,
        "full_censored_aware_tps": full_combined,
        "full_delta_censoring": full_delta,
        "subsampling": (
            "completed and administratively censored trajectories sampled "
            "separately while preserving the full-data censoring ratio"
        ),
        "qualitative_conclusion": "delta_censoring > 0",
        "inferential_conclusion": "delta-censoring CI lies above zero",
        "outer_reps": outer_reps,
        "inner_bootstrap_reps": inner_reps,
        "detail": detail,
    }
    return summary, metadata


def read_hotpot_prefixes(path: Path) -> list[HotpotPrefix]:
    prefixes: list[HotpotPrefix] = []
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["predictor"] != HOTPOT_PREDICTOR:
                continue
            m_valid = int(row["M_valid"])
            qhat = float(row["qhat_mc"])
            successes = int(round(qhat * m_valid))
            delta = float(row["delta_exact_minus_simple"])
            if successes > 0:
                coefficient = delta / qhat
            else:
                # All empirical branch outcomes are failures, so every
                # nonparametric branch-bootstrap qhat remains zero. The
                # coefficient is never needed in those replicates.
                coefficient = 0.0
            prefixes.append(
                HotpotPrefix(
                    prefix_id=row["source_episode_id"],
                    m_valid=m_valid,
                    successes=successes,
                    qhat=qhat,
                    simple=float(row["tps_cen_simple"]),
                    exact=float(row["tps_cen_exact_mc"]),
                    delta=delta,
                    correction_coefficient=coefficient,
                )
            )
    if len(prefixes) != 87:
        raise RuntimeError(f"expected 87 retained prefixes, found {len(prefixes)}")
    return prefixes


def hotpot_inner_intervals(
    prefixes: Sequence[HotpotPrefix],
    reps: int,
    rng: random.Random,
) -> tuple[Interval, Interval]:
    qhats: list[float] = []
    deltas: list[float] = []
    for _ in range(reps):
        sampled = [rng.choice(prefixes) for _ in prefixes]
        # This experiment varies the number of audited prefixes. Treat each
        # cached per-prefix qhat and TPS correction as the observed unit and
        # leave finite-rollout uncertainty to Experiment 4.
        qhats.append(mean([prefix.qhat for prefix in sampled]))
        deltas.append(mean([prefix.delta for prefix in sampled]))
    return interval(qhats), interval(deltas)


def run_hotpot(
    input_path: Path,
    sizes: Sequence[int],
    outer_reps: int,
    inner_reps: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prefixes = read_hotpot_prefixes(input_path)
    full_qhat = mean([prefix.qhat for prefix in prefixes])
    full_delta = mean([prefix.delta for prefix in prefixes])
    rng = random.Random(seed)
    summary: list[dict[str, Any]] = []
    detail: list[dict[str, Any]] = []
    for size in sizes:
        if size > len(prefixes):
            continue
        iterations = 1 if size == len(prefixes) else outer_reps
        rows: list[dict[str, float | bool]] = []
        for outer_index in range(iterations):
            subset = (
                list(prefixes)
                if size == len(prefixes)
                else rng.sample(prefixes, size)
            )
            qhat = mean([prefix.qhat for prefix in subset])
            delta = mean([prefix.delta for prefix in subset])
            qhat_ci, delta_ci = hotpot_inner_intervals(
                subset,
                inner_reps,
                rng,
            )
            row: dict[str, float | bool] = {
                "mean_qhat": qhat,
                "delta_exact_minus_simple": delta,
                "mean_qhat_ci_low": qhat_ci.low,
                "mean_qhat_ci_high": qhat_ci.high,
                "mean_qhat_ci_width": qhat_ci.width,
                "delta_exact_minus_simple_ci_low": delta_ci.low,
                "delta_exact_minus_simple_ci_high": delta_ci.high,
                "delta_exact_minus_simple_ci_width": delta_ci.width,
            }
            rows.append(row)
            detail.append(
                {
                    "dataset": "HotpotQA",
                    "sample_size": size,
                    "outer_index": outer_index,
                    **row,
                }
            )
        summary.extend(
            summarize_outer(
                "HotpotQA",
                size,
                rows,
                fields=("mean_qhat", "delta_exact_minus_simple"),
                full_signs={
                    "mean_qhat": 1 if full_qhat > 0 else -1,
                    "delta_exact_minus_simple": (
                        1 if full_delta > 0 else -1
                    ),
                },
                qualitative=lambda row: (
                    float(row["mean_qhat"]) > 0.0
                    and float(row["delta_exact_minus_simple"]) < 0.0
                ),
                inferential=lambda row: (
                    float(row["mean_qhat_ci_low"]) > 0.0
                    and float(
                        row["delta_exact_minus_simple_ci_high"]
                    ) < 0.0
                ),
            )
        )
    metadata = {
        "dataset": "HotpotQA",
        "available_prefixes": len(prefixes),
        "full_mean_qhat": full_qhat,
        "full_delta_exact_minus_simple": full_delta,
        "branch_policy": (
            "prefix-only bootstrap conditional on each cached per-prefix "
            "qhat; finite-rollout uncertainty is analyzed separately in "
            "Experiment 4"
        ),
        "qualitative_conclusion": (
            "mean_qhat > 0 and exact-minus-simple delta < 0"
        ),
        "inferential_conclusion": (
            "conditional prefix-bootstrap qhat CI lies above zero and "
            "exact-minus-simple CI lies below zero"
        ),
        "sign_linkage_note": (
            "The two signs are not independent: delta_i = qhat_i * A_i, "
            "and A_i is negative for nearly every retained prefix."
        ),
        "outer_reps": outer_reps,
        "inner_bootstrap_reps": inner_reps,
        "detail": detail,
    }
    return summary, metadata


def write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: Sequence[dict[str, Any]], path: Path) -> None:
    lines = [
        "| Dataset | N | Quantity | Median estimate | 5–95% subset range | Median CI width | P(full-data sign) | P(qualitative conclusion) | P(interval conclusion) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['sample_size']} | {row['quantity']} "
            f"| {row['median_estimate']:+.4f} "
            f"| [{row['estimate_p05']:+.4f}, {row['estimate_p95']:+.4f}] "
            f"| {row['median_ci_width']:.4f} "
            f"| {row['probability_full_data_sign']:.3f} "
            f"| {row['probability_qualitative_conclusion']:.3f} "
            f"| {row['probability_inferential_conclusion']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_sizes(value: str) -> list[int]:
    sizes = sorted({int(part.strip()) for part in value.split(",") if part.strip()})
    if not sizes or sizes[0] <= 0:
        raise argparse.ArgumentTypeError("sizes must be positive comma-separated integers")
    return sizes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all three cached-data sample-size stability audits."
    )
    parser.add_argument("--tau2-input", type=Path, default=TAU2_DEFAULT)
    parser.add_argument("--webshop-input", type=Path, default=WEBSHOP_DEFAULT)
    parser.add_argument("--hotpot-input", type=Path, default=HOTPOT_DEFAULT)
    parser.add_argument(
        "--tau2-sizes",
        type=parse_sizes,
        default=parse_sizes("20,30,45,60,75,90,120,160,201"),
    )
    parser.add_argument(
        "--webshop-sizes",
        type=parse_sizes,
        default=parse_sizes("40,80,120,160,220,280,308"),
    )
    parser.add_argument(
        "--hotpot-sizes",
        type=parse_sizes,
        default=parse_sizes("15,25,40,60,75,87"),
    )
    parser.add_argument("--outer-reps", type=int, default=300)
    parser.add_argument("--inner-bootstrap-reps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("rebuttal/sample_size_stability/outputs"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tau2_summary, tau2_metadata = run_tau2(
        args.tau2_input,
        args.tau2_sizes,
        args.outer_reps,
        args.inner_bootstrap_reps,
        args.seed,
    )
    print("tau2=complete", flush=True)
    webshop_summary, webshop_metadata = run_webshop(
        args.webshop_input,
        args.webshop_sizes,
        args.outer_reps,
        args.inner_bootstrap_reps,
        args.seed + 1,
    )
    print("webshop=complete", flush=True)
    hotpot_summary, hotpot_metadata = run_hotpot(
        args.hotpot_input,
        args.hotpot_sizes,
        args.outer_reps,
        args.inner_bootstrap_reps,
        args.seed + 2,
    )
    print("hotpotqa=complete", flush=True)

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    all_summary = [*tau2_summary, *webshop_summary, *hotpot_summary]
    write_csv(all_summary, output_dir / "summary.csv")
    write_markdown(all_summary, output_dir / "summary.md")
    for name, metadata in (
        ("tau2", tau2_metadata),
        ("webshop", webshop_metadata),
        ("hotpotqa", hotpot_metadata),
    ):
        detail = metadata.pop("detail")
        write_csv(detail, output_dir / f"{name}_subsamples.csv")
        (output_dir / f"{name}_metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    run_metadata = {
        "outer_reps": args.outer_reps,
        "inner_bootstrap_reps": args.inner_bootstrap_reps,
        "seed": args.seed,
        "new_model_calls": 0,
        "tau2_sizes": args.tau2_sizes,
        "webshop_sizes": args.webshop_sizes,
        "hotpot_sizes": args.hotpot_sizes,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"summary={output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
