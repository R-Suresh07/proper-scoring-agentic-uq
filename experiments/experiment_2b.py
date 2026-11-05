"""Constructive calibration-invariance experiment with fixed raw ranking.

Experiment 2B holds the trajectory-level rank vector fixed:

    r_i = Phi(F_raw_i,1:T)

AUROC, AUPRC, and AURC are always computed from this single raw-derived vector,
not from transformed streams. The transforms are applied per step only for
proper probability scores and trajectory ECE. This explicitly uses the fact that
Phi(g(F)) is not generally equal to g(Phi(F)).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Callable


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluators.trajectory_scores import (  # noqa: E402
    DEFAULT_EPS,
    DEFAULT_WEIGHTING,
    average_precision_score,
    effective_y,
    expected_calibration_error,
    extract_stepwise_values,
    failure_label,
    risk_coverage_auc,
    roc_auc_score,
    score_beta_2_4,
    score_brier,
    score_log,
    trajectory_weights,
    weighted_score,
)


RAW_PREDICTOR = "verbal_confidences_raw"
PLATT_PREDICTOR = "verbal_confidences_platt_split"
EXP2A_DEFAULT = Path("outputs/experiments/experiment_2/verbal_confidence_calibration_invariance.csv")
TRANSFORMS: tuple[tuple[str, str, Callable[[float], float], str], ...] = (
    ("identity", "g(x)=x", lambda x: x, "Reproduces Exp 2A raw."),
    ("squashed", "g(x)=0.4+0.2x", lambda x: 0.4 + (0.2 * x), "Compresses range to [0.4,0.6]."),
    ("sqrt", "g(x)=sqrt(x)", math.sqrt, "Pulls toward 1."),
    ("square", "g(x)=x^2", lambda x: x * x, "Pulls toward 0."),
)
SCORE_QUANTITIES = ("s_traj_log", "s_traj_brier", "s_traj_beta_2_4", "trajectory_ece")
RANK_QUANTITIES = ("auroc", "auprc", "aurc")


def clip_probability(value: float, eps: float) -> float:
    return min(max(float(value), eps), 1.0 - eps)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            rows.append(row)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def read_exp2a_values(path: Path) -> dict[tuple[str, str], float]:
    values: dict[tuple[str, str], float] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            values[(row["predictor"], row["quantity"])] = float(row["value"])
    return values


def trajectory_scalar(forecasts: list[float], eps: float) -> float:
    from evaluators.trajectory_scores import trajectory_mean_confidence
    return trajectory_mean_confidence(forecasts, eps=eps)


def transform_forecasts(
    forecasts: list[float],
    transform: Callable[[float], float],
    eps: float,
) -> list[float]:
    return [clip_probability(transform(clip_probability(value, eps)), eps) for value in forecasts]


def collect_inputs(rows: list[dict[str, Any]], eps: float) -> dict[str, Any]:
    success_labels: list[int] = []
    failure_labels: list[int] = []
    raw_streams: list[list[float]] = []
    platt_streams: list[list[float]] = []
    raw_rank_scores: list[float] = []
    skipped = 0

    for row in rows:
        outcome = row.get("outcome") or {}
        predictors = row.get("predictors") or {}
        if not isinstance(outcome, dict) or not isinstance(predictors, dict):
            raise ValueError(f"{row.get('episode_id')}: invalid outcome or predictors")
        if outcome.get("censor_flag"):
            continue
        raw_predictor = predictors.get(RAW_PREDICTOR)
        platt_predictor = predictors.get(PLATT_PREDICTOR)
        if not isinstance(raw_predictor, dict) or not isinstance(platt_predictor, dict):
            skipped += 1
            continue
        raw = extract_stepwise_values(raw_predictor.get("values"))
        platt = extract_stepwise_values(platt_predictor.get("values"))
        if raw is None or platt is None:
            skipped += 1
            continue

        success = effective_y(outcome)
        failure = failure_label(outcome)
        raw_confidence = trajectory_scalar(raw, eps)
        success_labels.append(success)
        failure_labels.append(failure)
        raw_streams.append(raw)
        platt_streams.append(platt)
        raw_rank_scores.append(1.0 - raw_confidence)

    if skipped:
        print(f"skipped_missing_rows={skipped}")
    if len(success_labels) != 201:
        raise RuntimeError(f"Expected n=201 complete uncensored Tau2 rows, got n={len(success_labels)}")
    if len(set(failure_labels)) < 2:
        raise RuntimeError("Need both success and failure rows")
    return {
        "success_labels": success_labels,
        "failure_labels": failure_labels,
        "raw_streams": raw_streams,
        "platt_streams": platt_streams,
        "raw_rank_scores": raw_rank_scores,
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("percentile requires values")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low
    return sorted_values[low] * (1.0 - frac) + sorted_values[high] * frac


def stratified_bootstrap_indices(labels: list[int], rng: random.Random) -> list[int]:
    positives = [idx for idx, label in enumerate(labels) if label == 1]
    negatives = [idx for idx, label in enumerate(labels) if label == 0]
    return [rng.choice(positives) for _ in positives] + [
        rng.choice(negatives) for _ in negatives
    ]


def ci(values: list[float]) -> tuple[float, float]:
    sorted_values = sorted(values)
    return percentile(sorted_values, 0.025), percentile(sorted_values, 0.975)


def rank_metrics(failure_labels: list[int], raw_rank_scores: list[float]) -> dict[str, float]:
    risk_coverage = risk_coverage_auc(failure_labels, raw_rank_scores)
    if risk_coverage is None:
        raise RuntimeError("Could not compute risk coverage")
    auroc = roc_auc_score(failure_labels, raw_rank_scores)
    auprc = average_precision_score(failure_labels, raw_rank_scores)
    if auroc is None or auprc is None:
        raise RuntimeError("Could not compute rank metrics")
    return {
        "auroc": auroc,
        "auprc": auprc,
        "aurc": risk_coverage["aurc"],
    }


def score_streams(
    streams: list[list[float]],
    success_labels: list[int],
    eps: float,
) -> dict[str, float]:
    log_scores: list[float] = []
    brier_scores: list[float] = []
    beta_scores: list[float] = []
    confidences: list[float] = []

    for forecasts, success in zip(streams, success_labels):
        log_scores.append(
            weighted_score(forecasts, success, score_log, weighting=DEFAULT_WEIGHTING, eps=eps)
        )
        brier_scores.append(
            weighted_score(forecasts, success, score_brier, weighting=DEFAULT_WEIGHTING, eps=eps)
        )
        beta_scores.append(
            weighted_score(forecasts, success, score_beta_2_4, weighting=DEFAULT_WEIGHTING, eps=eps)
        )
        confidences.append(trajectory_scalar(forecasts, eps))

    ece = expected_calibration_error(success_labels, confidences)
    if ece is None:
        raise RuntimeError("Could not compute trajectory ECE")
    return {
        "s_traj_log": mean(log_scores),
        "s_traj_brier": mean(brier_scores),
        "s_traj_beta_2_4": mean(beta_scores),
        "trajectory_ece": ece,
    }


def bootstrap_rank_cis(
    failure_labels: list[int],
    raw_rank_scores: list[float],
    reps: int,
    rng: random.Random,
) -> dict[str, tuple[float, float]]:
    samples = {quantity: [] for quantity in RANK_QUANTITIES}
    for _ in range(reps):
        indices = stratified_bootstrap_indices(failure_labels, rng)
        metrics = rank_metrics(
            [failure_labels[idx] for idx in indices],
            [raw_rank_scores[idx] for idx in indices],
        )
        for quantity, value in metrics.items():
            samples[quantity].append(value)
    return {quantity: ci(values) for quantity, values in samples.items()}


def bootstrap_score_cis(
    streams: list[list[float]],
    success_labels: list[int],
    failure_labels: list[int],
    eps: float,
    reps: int,
    rng: random.Random,
) -> dict[str, tuple[float, float]]:
    samples = {quantity: [] for quantity in SCORE_QUANTITIES}
    for _ in range(reps):
        indices = stratified_bootstrap_indices(failure_labels, rng)
        metrics = score_streams(
            [streams[idx] for idx in indices],
            [success_labels[idx] for idx in indices],
            eps,
        )
        for quantity, value in metrics.items():
            samples[quantity].append(value)
    return {quantity: ci(values) for quantity, values in samples.items()}


def build_rows(
    inputs: dict[str, Any],
    eps: float,
    bootstrap_reps: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, tuple[float, float]]]]:
    rng = random.Random(seed)
    success_labels = inputs["success_labels"]
    failure_labels = inputs["failure_labels"]
    raw_streams = inputs["raw_streams"]
    platt_streams = inputs["platt_streams"]
    raw_rank_scores = inputs["raw_rank_scores"]

    rank = rank_metrics(failure_labels, raw_rank_scores)
    rank_cis = bootstrap_rank_cis(failure_labels, raw_rank_scores, bootstrap_reps, rng)
    rows: list[dict[str, Any]] = []
    score_cis_by_transform: dict[str, dict[str, tuple[float, float]]] = {}

    transformed_rows: list[tuple[str, str, str, list[list[float]]]] = []
    for transform_name, formula, transform, note in TRANSFORMS:
        transformed_rows.append(
            (
                transform_name,
                formula,
                note,
                [transform_forecasts(forecasts, transform, eps) for forecasts in raw_streams],
            )
        )
    transformed_rows.append(
        (
            "empirical_platt",
            "single-split Platt from Exp 2A",
            "Loaded from predictor JSONL; not refit.",
            platt_streams,
        )
    )

    for transform_name, formula, note, streams in transformed_rows:
        scores = score_streams(streams, success_labels, eps)
        score_cis = bootstrap_score_cis(
            streams,
            success_labels,
            failure_labels,
            eps,
            bootstrap_reps,
            rng,
        )
        score_cis_by_transform[transform_name] = score_cis
        rows.append(
            {
                "transform": transform_name,
                "formula": formula,
                "note": note,
                **rank,
                **scores,
                "rank_metrics_note": "constant across rows by construction from raw r_i",
            }
        )
    return rows, {"rank": rank_cis, "score": score_cis_by_transform}


def add_ci_columns(
    rows: list[dict[str, Any]],
    cis: dict[str, dict[str, tuple[float, float]]],
) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    for row in rows:
        output = dict(row)
        for quantity in RANK_QUANTITIES:
            low, high = cis["rank"][quantity]
            output[f"{quantity}_ci_low"] = low
            output[f"{quantity}_ci_high"] = high
        for quantity in SCORE_QUANTITIES:
            low, high = cis["score"][row["transform"]][quantity]
            output[f"{quantity}_ci_low"] = low
            output[f"{quantity}_ci_high"] = high
        output_rows.append(output)
    return output_rows


def write_table(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "transform",
        "formula",
        "note",
        "auroc",
        "auroc_ci_low",
        "auroc_ci_high",
        "auprc",
        "auprc_ci_low",
        "auprc_ci_high",
        "aurc",
        "aurc_ci_low",
        "aurc_ci_high",
        "trajectory_ece",
        "trajectory_ece_ci_low",
        "trajectory_ece_ci_high",
        "s_traj_log",
        "s_traj_log_ci_low",
        "s_traj_log_ci_high",
        "s_traj_brier",
        "s_traj_brier_ci_low",
        "s_traj_brier_ci_high",
        "s_traj_beta_2_4",
        "s_traj_beta_2_4_ci_low",
        "s_traj_beta_2_4_ci_high",
        "rank_metrics_note",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def assert_all_equal(values: list[float], name: str) -> None:
    first = values[0]
    if any(value != first for value in values[1:]):
        raise RuntimeError(f"{name} is not byte-identical across rows: {values}")


def run_sanity_checks(
    rows: list[dict[str, Any]],
    exp2a_values: dict[tuple[str, str], float],
    tolerance: float,
) -> dict[str, Any]:
    by_transform = {row["transform"]: row for row in rows}
    identity = by_transform["identity"]
    empirical_platt = by_transform["empirical_platt"]

    raw_log_2a = exp2a_values[("raw", "s_traj_log")]
    platt_log_2a = exp2a_values[("platt", "s_traj_log")]
    identity_log = identity["s_traj_log"]
    empirical_platt_log = empirical_platt["s_traj_log"]
    if abs(identity_log - raw_log_2a) > tolerance:
        raise RuntimeError(f"Identity log mismatch: exp2b={identity_log}, exp2a={raw_log_2a}")
    if abs(empirical_platt_log - platt_log_2a) > tolerance:
        raise RuntimeError(
            f"Empirical Platt log mismatch: exp2b={empirical_platt_log}, exp2a={platt_log_2a}"
        )
    gap_2b = empirical_platt_log - identity_log
    gap_2a = platt_log_2a - raw_log_2a
    if abs(gap_2b - gap_2a) > tolerance:
        raise RuntimeError(f"Raw-vs-Platt gap mismatch: exp2b={gap_2b}, exp2a={gap_2a}")

    for quantity in RANK_QUANTITIES:
        assert_all_equal([row[quantity] for row in rows], quantity)

    if by_transform["squashed"]["s_traj_log"] >= exp2a_values[("base_rate", "s_traj_log")]:
        raise RuntimeError("Squashed row is not worse than the base-rate constant.")
    if by_transform["square"]["s_traj_log"] >= exp2a_values[("base_rate", "s_traj_log")]:
        raise RuntimeError("Square row is not worse than the base-rate constant.")

    return {
        "passed": True,
        "identity_log": identity_log,
        "exp2a_raw_log": raw_log_2a,
        "empirical_platt_log": empirical_platt_log,
        "exp2a_platt_log": platt_log_2a,
        "gap_exp2b": gap_2b,
        "gap_exp2a": gap_2a,
        "constant_rank_metrics": {quantity: rows[0][quantity] for quantity in RANK_QUANTITIES},
        "construction": "AUROC/AUPRC/AURC computed once from raw r_i; Phi(g(F)) != g(Phi(F)).",
    }


def write_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 2B constructive invariance table.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/traces/gemma4-31b/tau2_complete.predictors.jsonl"),
        help="Exp 2A predictor JSONL. Must contain raw and Platt split predictors.",
    )
    parser.add_argument(
        "--exp2a-table",
        type=Path,
        default=EXP2A_DEFAULT,
        help="Exp 2A CSV table for sanity checks.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/experiments/experiment_2b"),
        help="Output directory.",
    )
    parser.add_argument("--eps", type=float, default=DEFAULT_EPS)
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=24680)
    parser.add_argument("--sanity-tolerance", type=float, default=5e-6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.eps != 1e-6:
        raise RuntimeError("Experiment 2B is pinned to eps=1e-6")
    rows = read_jsonl(args.input)
    exp2a_values = read_exp2a_values(args.exp2a_table)
    inputs = collect_inputs(rows, eps=args.eps)
    table_rows, cis = build_rows(
        inputs,
        eps=args.eps,
        bootstrap_reps=args.bootstrap_reps,
        seed=args.seed,
    )
    sanity = run_sanity_checks(table_rows, exp2a_values, args.sanity_tolerance)
    output_rows = add_ci_columns(table_rows, cis)

    table_path = args.output_dir / "exp2b_table.csv"
    sanity_path = args.output_dir / "exp2b_sanity.json"
    write_table(output_rows, table_path)
    write_json(sanity, sanity_path)

    print(f"n={len(inputs['success_labels'])}")
    print(f"table={table_path}")
    print(f"sanity={sanity_path}")
    print(f"constant_rank_metrics={json.dumps(sanity['constant_rank_metrics'], sort_keys=True)}")


if __name__ == "__main__":
    main()
