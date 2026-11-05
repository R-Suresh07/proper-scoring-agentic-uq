"""Experiment 3 Stage 2: natural administrative censoring on WebShop.

Stage 2 compares the standard complete-only trajectory-score estimator against
the simple censored beta-family extension on naturally max-step-censored
WebShop traces. Parse-error terminations are intentionally excluded from the
main analysis because they are informative terminations, not clean
administrative censoring.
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
from typing import Any, Callable


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluators.trajectory_scores import (  # noqa: E402
    DEFAULT_EPS,
    clip_probability,
    extract_stepwise_values,
    score_beta_2_4,
    score_brier,
    score_log,
)


DEFAULT_INPUT = Path("outputs/traces/gemma4-31b/auq_uam_webshop_test_500_gemma_4_31b.predictors.jsonl")
COMPLETED_STOP_REASON = "benchmark_terminated"
CENSORED_STOP_REASON = "max_steps"
EXCLUDED_STOP_REASON = "parse_error"
EXPONENTIAL_FRONT_LAMBDA = math.log(2.0)
SCORE_FAMILIES: tuple[tuple[str, Callable[[float, int], float]], ...] = (
    ("log", score_log),
    ("brier", score_brier),
    ("beta_2_4", score_beta_2_4),
)
WEIGHT_SCHEDULES = ("linear_front", "uniform", "exponential_front_log2", "linear_back")
MAIN_TABLE_WEIGHT_SCHEDULES = ("linear_front", "exponential_front_log2", "linear_back")
SCHEDULE_BOOTSTRAP_OFFSETS = {
    schedule: 10 * idx
    for idx, schedule in enumerate(WEIGHT_SCHEDULES)
}
DEFAULT_PREDICTORS = (
    "verbal_confidences_platt_split",
    "base_rate_constant",
    "completion_entropy_confidence_platt_split",
    "completion_token_probability_mean_platt_split",
    "action_span_shannon_entropy_mean_platt_split",
    "action_span_tokenprob_confidence_platt_split",
)
UNIFORM_PREDICTOR_OVERRIDES = {
    "verbal_confidences_platt_split": "verbal_confidences_platt_split_uniform",
    "completion_entropy_confidence_platt_split": "completion_entropy_confidence_platt_split_uniform",
    "completion_token_probability_mean_platt_split": "completion_token_probability_mean_platt_split_uniform",
    "action_span_shannon_entropy_mean_platt_split": "action_span_shannon_entropy_mean_platt_split_uniform",
    "action_span_tokenprob_confidence_platt_split": "action_span_tokenprob_confidence_platt_split_uniform",
}


@dataclass(frozen=True)
class Trajectory:
    episode_id: str
    stop_reason: str
    y: int | None
    total_steps: int
    forecasts_by_predictor: dict[str, dict[str, list[float]]]

    @property
    def completed(self) -> bool:
        return self.stop_reason == COMPLETED_STOP_REASON

    @property
    def censored(self) -> bool:
        return self.stop_reason == CENSORED_STOP_REASON


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(row)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def weights_for(length: int, schedule: str) -> list[float]:
    if length <= 0:
        raise ValueError("length must be positive")
    if schedule == "uniform":
        return [1.0 / length] * length
    if schedule == "linear_front":
        return [2.0 * (length - t + 1) / (length * (length + 1)) for t in range(1, length + 1)]
    if schedule == "exponential_front_log2":
        raw = [math.exp(-EXPONENTIAL_FRONT_LAMBDA * (t - 1)) for t in range(1, length + 1)]
        total = sum(raw)
        return [weight / total for weight in raw]
    if schedule == "linear_back":
        return [2.0 * t / (length * (length + 1)) for t in range(1, length + 1)]
    raise ValueError(f"unknown weight schedule: {schedule}")


def weighted_mean_forecast(forecasts: list[float], schedule: str) -> float:
    weights = weights_for(len(forecasts), schedule)
    return sum(weight * forecast for weight, forecast in zip(weights, forecasts))


def score_stream(forecasts: list[float], y: int, scorer: Callable[[float, int], float], schedule: str) -> float:
    weights = weights_for(len(forecasts), schedule)
    return sum(weight * scorer(p, y) for weight, p in zip(weights, forecasts))


def mean(values: list[float]) -> float:
    if not values:
        return float("nan")
    return sum(values) / len(values)


def percentile(sorted_values: list[float], q: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low
    return (sorted_values[low] * (1.0 - frac)) + (sorted_values[high] * frac)


def ci(values: list[float]) -> tuple[float, float]:
    sorted_values = sorted(values)
    return percentile(sorted_values, 0.025), percentile(sorted_values, 0.975)


def predictor_for_schedule(predictor: str, schedule: str, available: dict[str, Any]) -> str:
    if schedule == "uniform":
        override = UNIFORM_PREDICTOR_OVERRIDES.get(predictor)
        if override in available:
            return override
    return predictor


def load_trajectories(path: Path, predictors: list[str], eps: float) -> tuple[list[Trajectory], dict[str, int]]:
    rows = read_jsonl(path)
    stop_counts: dict[str, int] = {}
    trajectories: list[Trajectory] = []
    skipped_missing = 0

    for row in rows:
        outcome = row.get("outcome") or {}
        row_predictors = row.get("predictors") or {}
        if not isinstance(outcome, dict) or not isinstance(row_predictors, dict):
            skipped_missing += 1
            continue

        stop_reason = str(outcome.get("stop_reason"))
        stop_counts[stop_reason] = stop_counts.get(stop_reason, 0) + 1
        if stop_reason == EXCLUDED_STOP_REASON:
            continue
        if stop_reason not in (COMPLETED_STOP_REASON, CENSORED_STOP_REASON):
            raise ValueError(f"{row.get('episode_id')}: unexpected stop_reason={stop_reason!r}")

        y_raw = outcome.get("Y")
        if stop_reason == COMPLETED_STOP_REASON:
            if y_raw not in (0, 1, False, True):
                raise ValueError(f"{row.get('episode_id')}: completed outcome Y must be binary, got {y_raw!r}")
            y = int(y_raw)
        else:
            y = None

        forecasts_by_predictor: dict[str, dict[str, list[float]]] = {}
        for predictor in predictors:
            forecasts_by_predictor[predictor] = {}
            for schedule in WEIGHT_SCHEDULES:
                predictor_name = predictor_for_schedule(predictor, schedule, row_predictors)
                predictor_payload = row_predictors.get(predictor_name)
                if not isinstance(predictor_payload, dict):
                    raise KeyError(f"{row.get('episode_id')}: missing predictor {predictor_name!r}")
                values = extract_stepwise_values(predictor_payload.get("values"))
                if values is None:
                    raise ValueError(f"{row.get('episode_id')}: predictor {predictor_name!r} has no step stream")
                forecasts_by_predictor[predictor][schedule] = [
                    clip_probability(float(value), eps=eps) for value in values
                ]

        lengths = {
            len(values)
            for by_schedule in forecasts_by_predictor.values()
            for values in by_schedule.values()
        }
        if len(lengths) != 1:
            raise ValueError(f"{row.get('episode_id')}: predictor stream lengths differ")

        total_steps = int(outcome.get("total_steps") or next(iter(lengths)))
        trajectories.append(
            Trajectory(
                episode_id=str(row.get("episode_id")),
                stop_reason=stop_reason,
                y=y,
                total_steps=total_steps,
                forecasts_by_predictor=forecasts_by_predictor,
            )
        )

    if skipped_missing:
        raise ValueError(f"Skipped {skipped_missing} malformed rows")
    if not trajectories:
        raise ValueError("No usable completed/censored trajectories loaded")
    return trajectories, stop_counts


def assert_composition(
    trajectories: list[Trajectory],
    stop_counts: dict[str, int],
    expected_completed: int,
    expected_censored: int,
    expected_parse_errors: int | None,
) -> None:
    n_completed = sum(1 for trajectory in trajectories if trajectory.completed)
    n_censored = sum(1 for trajectory in trajectories if trajectory.censored)
    if n_completed != expected_completed or n_censored != expected_censored:
        raise RuntimeError(
            f"Unexpected usable composition: completed={n_completed}, censored={n_censored}; "
            f"expected completed={expected_completed}, censored={expected_censored}"
        )
    if expected_parse_errors is not None:
        n_parse_errors = stop_counts.get(EXCLUDED_STOP_REASON, 0)
        if n_parse_errors != expected_parse_errors:
            raise RuntimeError(
                f"Unexpected parse-error count in input: {n_parse_errors}; expected {expected_parse_errors}"
            )


def bootstrap_delta_ci(
    trajectories: list[Trajectory],
    complete_scores: list[float | None],
    censored_ext_scores: list[float],
    reps: int,
    seed: int,
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(trajectories)
    samples: list[float] = []
    for _ in range(reps):
        indices = [rng.randrange(n) for _ in range(n)]
        completed = [idx for idx in indices if trajectories[idx].completed]
        if not completed:
            continue
        complete_only = mean([float(complete_scores[idx]) for idx in completed])
        censored_ext = mean([censored_ext_scores[idx] for idx in indices])
        samples.append(censored_ext - complete_only)
    if not samples:
        raise RuntimeError("Bootstrap produced no samples with completed trajectories")
    return ci(samples)


def analyze(
    trajectories: list[Trajectory],
    predictors: list[str],
    bootstrap_reps: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    n_completed = sum(1 for trajectory in trajectories if trajectory.completed)
    n_censored = sum(1 for trajectory in trajectories if trajectory.censored)
    n_usable = len(trajectories)
    completed_indices = [idx for idx, trajectory in enumerate(trajectories) if trajectory.completed]
    censored_indices = [idx for idx, trajectory in enumerate(trajectories) if trajectory.censored]

    score_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    main_rows: list[dict[str, Any]] = []
    conclusion_rows: list[dict[str, Any]] = []

    for predictor_idx, predictor in enumerate(predictors):
        for schedule in WEIGHT_SCHEDULES:
            completed_y = [float(trajectories[idx].y) for idx in completed_indices]
            completed_lengths = [float(len(trajectories[idx].forecasts_by_predictor[predictor][schedule])) for idx in completed_indices]
            censored_lengths = [float(len(trajectories[idx].forecasts_by_predictor[predictor][schedule])) for idx in censored_indices]
            completed_fbars = [
                weighted_mean_forecast(trajectories[idx].forecasts_by_predictor[predictor][schedule], schedule)
                for idx in completed_indices
            ]
            censored_fbars = [
                weighted_mean_forecast(trajectories[idx].forecasts_by_predictor[predictor][schedule], schedule)
                for idx in censored_indices
            ]
            diagnostic_rows.append(
                {
                    "dataset": "WebShop",
                    "predictor": predictor,
                    "weight_schedule": schedule,
                    "n_completed": n_completed,
                    "n_censored": n_censored,
                    "n_usable": n_usable,
                    "censoring_rate": n_censored / n_usable,
                    "completed_base_success_rate": mean(completed_y),
                    "mean_T_completed": mean(completed_lengths),
                    "mean_z_censored": mean(censored_lengths),
                    "mean_F_completed": mean(completed_fbars),
                    "mean_F_censored": mean(censored_fbars),
                    "delta_length_censored_minus_completed": mean(censored_lengths) - mean(completed_lengths),
                    "delta_F_censored_minus_completed": mean(censored_fbars) - mean(completed_fbars),
                    "parse_error_policy": "excluded_as_informative_censoring_or_pre_excluded_from_predictor_file",
                }
            )

            for score_idx, (score_family, scorer) in enumerate(SCORE_FAMILIES):
                complete_scores: list[float | None] = []
                censored_ext_scores: list[float] = []
                for trajectory in trajectories:
                    forecasts = trajectory.forecasts_by_predictor[predictor][schedule]
                    if trajectory.completed:
                        assert trajectory.y is not None
                        score = score_stream(forecasts, trajectory.y, scorer, schedule)
                        complete_scores.append(score)
                        censored_ext_scores.append(score)
                    else:
                        complete_scores.append(None)
                        censored_ext_scores.append(score_stream(forecasts, 0, scorer, schedule))

                complete_only = mean([float(complete_scores[idx]) for idx in completed_indices])
                censored_ext = mean(censored_ext_scores)
                delta = censored_ext - complete_only
                ci_low, ci_high = bootstrap_delta_ci(
                    trajectories,
                    complete_scores,
                    censored_ext_scores,
                    bootstrap_reps,
                    seed + (1000 * predictor_idx) + (100 * score_idx) + SCHEDULE_BOOTSTRAP_OFFSETS[schedule],
                )
                row = {
                    "dataset": "WebShop",
                    "predictor": predictor,
                    "score_family": score_family,
                    "weight_schedule": schedule,
                    "complete_only": complete_only,
                    "censored_ext": censored_ext,
                    "delta_practice": delta,
                    "delta_CI_low": ci_low,
                    "delta_CI_high": ci_high,
                    "n_completed": n_completed,
                    "n_censored": n_censored,
                    "n_usable": n_usable,
                    "censoring_rate": n_censored / n_usable,
                }
                score_rows.append(row)
                if score_family == "log" and schedule in MAIN_TABLE_WEIGHT_SCHEDULES:
                    main_rows.append(row)

    for score_family in ("log",):
        for schedule in ("linear_front",):
            rows = [
                row for row in score_rows
                if row["score_family"] == score_family and row["weight_schedule"] == schedule
            ]
            complete_rank = sorted(rows, key=lambda row: float(row["complete_only"]), reverse=True)
            censored_rank = sorted(rows, key=lambda row: float(row["censored_ext"]), reverse=True)
            complete_pos = {row["predictor"]: rank + 1 for rank, row in enumerate(complete_rank)}
            censored_pos = {row["predictor"]: rank + 1 for rank, row in enumerate(censored_rank)}
            base_complete = next((row for row in rows if row["predictor"] == "base_rate_constant"), None)
            base_censored = next((row for row in rows if row["predictor"] == "base_rate_constant"), None)
            for row in rows:
                predictor = str(row["predictor"])
                conclusion_rows.append(
                    {
                        "dataset": "WebShop",
                        "predictor": predictor,
                        "score_family": score_family,
                        "weight_schedule": schedule,
                        "complete_only_rank": complete_pos[predictor],
                        "censored_ext_rank": censored_pos[predictor],
                        "rank_change": complete_pos[predictor] - censored_pos[predictor],
                        "complete_minus_base": (
                            float(row["complete_only"]) - float(base_complete["complete_only"])
                            if base_complete is not None and predictor != "base_rate_constant"
                            else float("nan")
                        ),
                        "censored_ext_minus_base": (
                            float(row["censored_ext"]) - float(base_censored["censored_ext"])
                            if base_censored is not None and predictor != "base_rate_constant"
                            else float("nan")
                        ),
                    }
                )

    return score_rows, diagnostic_rows, main_rows, conclusion_rows


def write_csv(rows: list[dict[str, Any]], path: Path, fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_summary_json(
    path: Path,
    stop_counts: dict[str, int],
    diagnostic_rows: list[dict[str, Any]],
    main_rows: list[dict[str, Any]],
) -> None:
    primary = next(
        row for row in main_rows
        if row["predictor"] == "verbal_confidences_platt_split"
    )
    primary_diag = next(
        row for row in diagnostic_rows
        if row["predictor"] == "verbal_confidences_platt_split" and row["weight_schedule"] == "linear_front"
    )
    payload = {
        "experiment": "experiment_3_stage2",
        "dataset": "WebShop",
        "stop_counts_in_input": stop_counts,
        "parse_error_policy": "Parse-error terminations are excluded from the main analysis because they are informative censoring; this predictor file may already be pre-excluded.",
        "primary_predictor": primary["predictor"],
        "primary_score_family": primary["score_family"],
        "primary_weight_schedule": primary["weight_schedule"],
        "n_completed": primary["n_completed"],
        "n_censored": primary["n_censored"],
        "n_usable": primary["n_usable"],
        "censoring_rate": primary["censoring_rate"],
        "complete_only_log": primary["complete_only"],
        "censored_ext_log": primary["censored_ext"],
        "delta_practice_log": primary["delta_practice"],
        "delta_practice_log_CI": [primary["delta_CI_low"], primary["delta_CI_high"]],
        "selection_bias_diagnostic": primary_diag,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 3 Stage 2 natural-censoring analysis.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="WebShop predictor JSONL.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiments/experiment_3_stage_2"))
    parser.add_argument("--eps", type=float, default=DEFAULT_EPS)
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=5252)
    parser.add_argument("--expected-completed", type=int, default=163)
    parser.add_argument("--expected-censored", type=int, default=145)
    parser.add_argument(
        "--expected-parse-errors",
        type=int,
        default=None,
        help="Set to 192 when running on a raw 500-row file; default accepts pre-excluded predictor files.",
    )
    parser.add_argument(
        "--predictor",
        action="append",
        dest="predictors",
        default=None,
        help="Predictor to include. Repeatable. Defaults to calibrated WebShop predictors plus base_rate_constant.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictors = args.predictors or list(DEFAULT_PREDICTORS)
    trajectories, stop_counts = load_trajectories(args.input, predictors, eps=args.eps)
    assert_composition(
        trajectories,
        stop_counts,
        expected_completed=args.expected_completed,
        expected_censored=args.expected_censored,
        expected_parse_errors=args.expected_parse_errors,
    )
    score_rows, diagnostic_rows, main_rows, conclusion_rows = analyze(
        trajectories,
        predictors,
        bootstrap_reps=args.bootstrap_reps,
        seed=args.seed,
    )

    all_scores_path = args.output_dir / "exp3_stage2_all_scores.csv"
    main_table_path = args.output_dir / "exp3_stage2_main_table.csv"
    robustness_path = args.output_dir / "exp3_stage2_robustness.csv"
    diagnostics_path = args.output_dir / "exp3_stage2_selection_diagnostics.csv"
    conclusions_path = args.output_dir / "exp3_stage2_practical_conclusions.csv"
    summary_path = args.output_dir / "exp3_stage2_summary.json"

    write_csv(score_rows, all_scores_path)
    write_csv(
        main_rows,
        main_table_path,
        fieldnames=[
            "predictor",
            "weight_schedule",
            "complete_only",
            "censored_ext",
            "delta_practice",
            "delta_CI_low",
            "delta_CI_high",
            "n_completed",
            "n_censored",
            "n_usable",
            "censoring_rate",
        ],
    )
    write_csv(
        [
            row for row in score_rows
            if not (
                row["score_family"] == "log"
                and row["weight_schedule"] in MAIN_TABLE_WEIGHT_SCHEDULES
            )
        ],
        robustness_path,
    )
    write_csv(diagnostic_rows, diagnostics_path)
    write_csv(conclusion_rows, conclusions_path)
    write_summary_json(summary_path, stop_counts, diagnostic_rows, main_rows)

    primary = next(row for row in main_rows if row["predictor"] == "verbal_confidences_platt_split")
    print(f"input={args.input}")
    print(f"stop_counts={stop_counts}")
    print(
        "primary verbal log linear_front: "
        f"complete_only={float(primary['complete_only']):.6f}, "
        f"censored_ext={float(primary['censored_ext']):.6f}, "
        f"delta={float(primary['delta_practice']):.6f}, "
        f"CI=[{float(primary['delta_CI_low']):.6f}, {float(primary['delta_CI_high']):.6f}]"
    )
    print(f"all_scores={all_scores_path}")
    print(f"main_table={main_table_path}")
    print(f"robustness={robustness_path}")
    print(f"diagnostics={diagnostics_path}")
    print(f"conclusions={conclusions_path}")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
