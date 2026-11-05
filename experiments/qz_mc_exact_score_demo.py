"""Exact-q_Z Monte Carlo demo for continued HotpotQA censored prefixes.

The continuation branches are used only to estimate the soft continuation
success label q_Z for each original censored prefix. Scores are then computed
on the original prefix forecasts, not on continuation trajectories.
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
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluators.trajectory_scores import DEFAULT_EPS, clip_probability, score_log  # noqa: E402


DEFAULT_RAW_INPUT = Path("outputs/traces/hotpotqa-continued/auq_uam_hotpotqa_continued_mcdropout_run.jsonl")
DEFAULT_INPUT = Path("outputs/traces/gemma4-31b/auq_uam_hotpotqa_dev_fullwiki_2000_gemma_4_31b.predictors.jsonl")
DEFAULT_OUTPUT_DIR = Path("outputs/experiments/qz_mc_exact_score_demo")
DEFAULT_PREDICTORS = (
    "verbal_confidences_platt_split",
    "verbal_confidences_raw",
    "base_rate_constant",
    "completion_entropy_confidence_platt_split",
    "completion_token_probability_mean_platt_split",
    "action_span_shannon_entropy_mean_platt_split",
    "action_span_tokenprob_confidence_platt_split",
    "selfdoubt_hvr_platt_split",
    "selfdoubt_zsum_platt_split",
    "completion_entropy_confidence_raw",
    "completion_token_probability_mean_raw",
    "action_span_shannon_entropy_mean_raw",
    "action_span_tokenprob_confidence_raw",
    "selfdoubt_hvr_raw",
    "selfdoubt_zsum_raw",
    "verbal_confidences_platt_split_uniform",
    "completion_entropy_confidence_platt_split_uniform",
    "completion_token_probability_mean_platt_split_uniform",
    "action_span_shannon_entropy_mean_platt_split_uniform",
    "action_span_tokenprob_confidence_platt_split_uniform",
    "selfdoubt_hvr_platt_split_uniform",
    "selfdoubt_zsum_platt_split_uniform",
)
RESOLVED_STOP_REASONS = {"finish", "finished", "benchmark_terminated"}
UNRESOLVED_STOP_REASONS = {"max_steps"}
PARSE_ERROR_STOP_REASON = "parse_error"


@dataclass(frozen=True)
class PrefixResult:
    predictor: str
    source_episode_id: str
    m_valid: int
    m_unresolved: int
    m_parse_error: int
    m_attempted: int
    m_non_parse: int
    qhat_mc: float
    qhat_low: float
    qhat_high: float
    prefix_mean_f: float
    tps_cen_simple: float
    tps_cen_exact_mc: float
    tps_cen_exact_low: float
    tps_cen_exact_high: float
    delta_exact_minus_simple: float
    delta_low_minus_simple: float
    delta_high_minus_simple: float
    branch_avg_prefix_score: float
    identity_abs_error: float
    max_branch_prefix_forecast_abs_diff: float
    forecasts: tuple[float, ...]
    valid_outcomes: tuple[int, ...]
    unresolved_count: int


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


def linear_front_weights(length: int) -> list[float]:
    if length <= 0:
        raise ValueError("forecast prefix must be non-empty")
    raw = [float(length - idx) for idx in range(length)]
    total = sum(raw)
    return [weight / total for weight in raw]


def score_prefix(forecasts: tuple[float, ...], y: int) -> float:
    weights = linear_front_weights(len(forecasts))
    return sum(weight * score_log(forecast, y) for weight, forecast in zip(weights, forecasts))


def exact_mc_score(forecasts: tuple[float, ...], qhat: float) -> float:
    weights = linear_front_weights(len(forecasts))
    return sum(
        weight
        * (
            qhat * score_log(forecast, 1)
            + (1.0 - qhat) * score_log(forecast, 0)
        )
        for weight, forecast in zip(weights, forecasts)
    )


def is_parse_error_branch(row: dict[str, Any]) -> bool:
    if row.get("stop_reason") == PARSE_ERROR_STOP_REASON or row.get("parse_error") is True:
        return True
    return any(step.get("parse_error") is True for step in row.get("steps", []))


def predictor_values_in_order(predictor: dict[str, Any]) -> list[tuple[int, float]]:
    values = predictor.get("values")
    if not isinstance(values, dict):
        raise ValueError("predictor values must be a step-indexed object")

    indexed: list[tuple[int, float]] = []
    for key, value in values.items():
        try:
            step_idx = int(key)
            score = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid predictor step value {key!r}: {value!r}") from exc
        if math.isfinite(score):
            indexed.append((step_idx, score))
    if not indexed:
        raise ValueError("predictor has no finite step values")
    return sorted(indexed, key=lambda item: item[0])


def get_prefix_forecasts(row: dict[str, Any], predictor_name: str, forecast_field: str, eps: float) -> tuple[float, ...]:
    z = int(row.get("continuation_start_step", row.get("source_max_steps")))
    predictor_row = row.get("_source_predictor_row")
    if isinstance(predictor_row, dict):
        predictors = predictor_row.get("predictors") or {}
        predictor = predictors.get(predictor_name)
        if not isinstance(predictor, dict):
            raise KeyError(f"{row.get('episode_id')}: missing predictor {predictor_name!r}")
        forecasts = [
            clip_probability(value, eps=eps)
            for step_idx, value in predictor_values_in_order(predictor)
            if step_idx < z
        ]
        if not forecasts:
            raise ValueError(f"{row.get('episode_id')}: no prefix values for predictor {predictor_name!r}")
        return tuple(forecasts)

    forecasts: list[float] = []
    for step in row.get("steps", []):
        if int(step["step_id"]) >= z:
            continue
        value = step.get(forecast_field)
        if value is None:
            continue
        forecasts.append(clip_probability(float(value), eps=eps))
    if not forecasts:
        raise ValueError(f"{row.get('episode_id')}: no usable prefix forecasts in field {forecast_field!r}")
    return tuple(forecasts)


def valid_resolved_branch(row: dict[str, Any]) -> bool:
    return (
        isinstance(row.get("_source_predictor_row"), dict)
        and row.get("stop_reason") in RESOLVED_STOP_REASONS
        and row.get("censor_flag") is not True
        and row.get("final_outcome_Y") in (0, 1, False, True)
    )


def build_prefix_result(
    source_episode_id: str,
    branches: list[dict[str, Any]],
    predictor_name: str,
    forecast_field: str,
    eps: float,
    min_valid: int,
) -> PrefixResult | None:
    parse_error = [branch for branch in branches if is_parse_error_branch(branch)]
    non_parse = [branch for branch in branches if not is_parse_error_branch(branch)]
    valid = [branch for branch in non_parse if valid_resolved_branch(branch)]
    unresolved = [branch for branch in non_parse if branch.get("stop_reason") in UNRESOLVED_STOP_REASONS]

    if len(valid) < min_valid:
        return None

    forecasts = get_prefix_forecasts(valid[0], predictor_name, forecast_field, eps)
    max_prefix_diff = 0.0

    outcomes = tuple(int(branch["final_outcome_Y"]) for branch in valid)
    successes = sum(outcomes)
    m_valid = len(outcomes)
    m_non_parse = len(non_parse)
    qhat = successes / m_valid
    qhat_low = successes / m_non_parse
    qhat_high = (successes + len(unresolved)) / m_non_parse

    simple = score_prefix(forecasts, 0)
    exact = exact_mc_score(forecasts, qhat)
    exact_low = exact_mc_score(forecasts, qhat_low)
    exact_high = exact_mc_score(forecasts, qhat_high)
    branch_avg = sum(score_prefix(forecasts, y) for y in outcomes) / m_valid

    return PrefixResult(
        predictor=predictor_name,
        source_episode_id=source_episode_id,
        m_valid=m_valid,
        m_unresolved=len(unresolved),
        m_parse_error=len(parse_error),
        m_attempted=len(branches),
        m_non_parse=m_non_parse,
        qhat_mc=qhat,
        qhat_low=qhat_low,
        qhat_high=qhat_high,
        prefix_mean_f=sum(forecasts) / len(forecasts),
        tps_cen_simple=simple,
        tps_cen_exact_mc=exact,
        tps_cen_exact_low=exact_low,
        tps_cen_exact_high=exact_high,
        delta_exact_minus_simple=exact - simple,
        delta_low_minus_simple=exact_low - simple,
        delta_high_minus_simple=exact_high - simple,
        branch_avg_prefix_score=branch_avg,
        identity_abs_error=abs(exact - branch_avg),
        max_branch_prefix_forecast_abs_diff=max_prefix_diff,
        forecasts=forecasts,
        valid_outcomes=outcomes,
        unresolved_count=len(unresolved),
    )


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def percentile(sorted_values: list[float], q: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low
    return sorted_values[low] * (1.0 - frac) + sorted_values[high] * frac


def ci(values: list[float]) -> tuple[float, float]:
    sorted_values = sorted(values)
    return percentile(sorted_values, 0.025), percentile(sorted_values, 0.975)


def bootstrap_summary(
    rows: list[PrefixResult],
    reps: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    rng = random.Random(seed)
    metrics: dict[str, list[float]] = {
        "mean_qhat_mc": [],
        "mean_simple": [],
        "mean_exact_mc": [],
        "mean_delta": [],
        "mean_abs_delta": [],
        "mean_delta_low": [],
        "mean_delta_high": [],
    }

    for _ in range(reps):
        sampled = [rows[rng.randrange(len(rows))] for _ in rows]
        qhats: list[float] = []
        simple_scores: list[float] = []
        exact_scores: list[float] = []
        deltas: list[float] = []
        low_deltas: list[float] = []
        high_deltas: list[float] = []

        for row in sampled:
            outcomes = [row.valid_outcomes[rng.randrange(len(row.valid_outcomes))] for _ in row.valid_outcomes]
            qhat = sum(outcomes) / len(outcomes)
            exact = exact_mc_score(row.forecasts, qhat)
            simple = score_prefix(row.forecasts, 0)

            branch_statuses = [*row.valid_outcomes, *([None] * row.unresolved_count)]
            if branch_statuses:
                resampled_statuses = [branch_statuses[rng.randrange(len(branch_statuses))] for _ in branch_statuses]
                successes = sum(1 for status in resampled_statuses if status == 1)
                unresolved = sum(1 for status in resampled_statuses if status is None)
                denom = len(resampled_statuses)
                q_low = successes / denom
                q_high = (successes + unresolved) / denom
            else:
                q_low = row.qhat_low
                q_high = row.qhat_high

            qhats.append(qhat)
            simple_scores.append(simple)
            exact_scores.append(exact)
            deltas.append(exact - simple)
            low_deltas.append(exact_mc_score(row.forecasts, q_low) - simple)
            high_deltas.append(exact_mc_score(row.forecasts, q_high) - simple)

        metrics["mean_qhat_mc"].append(mean(qhats))
        metrics["mean_simple"].append(mean(simple_scores))
        metrics["mean_exact_mc"].append(mean(exact_scores))
        metrics["mean_delta"].append(mean(deltas))
        metrics["mean_abs_delta"].append(mean([abs(delta) for delta in deltas]))
        metrics["mean_delta_low"].append(mean(low_deltas))
        metrics["mean_delta_high"].append(mean(high_deltas))

    return {name: ci(values) for name, values in metrics.items()}


def write_rows(path: Path, rows: list[PrefixResult]) -> None:
    columns = [
        "predictor",
        "source_episode_id",
        "M_valid",
        "M_unresolved",
        "M_parse_error",
        "M_attempted",
        "M_non_parse",
        "qhat_mc",
        "qhat_low",
        "qhat_high",
        "prefix_mean_F",
        "tps_cen_simple",
        "tps_cen_exact_mc",
        "tps_cen_exact_low",
        "tps_cen_exact_high",
        "delta_exact_minus_simple",
        "delta_low_minus_simple",
        "delta_high_minus_simple",
        "branch_avg_prefix_score",
        "identity_abs_error",
        "max_branch_prefix_forecast_abs_diff",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "source_episode_id": row.source_episode_id,
                    "predictor": row.predictor,
                    "M_valid": row.m_valid,
                    "M_unresolved": row.m_unresolved,
                    "M_parse_error": row.m_parse_error,
                    "M_attempted": row.m_attempted,
                    "M_non_parse": row.m_non_parse,
                    "qhat_mc": row.qhat_mc,
                    "qhat_low": row.qhat_low,
                    "qhat_high": row.qhat_high,
                    "prefix_mean_F": row.prefix_mean_f,
                    "tps_cen_simple": row.tps_cen_simple,
                    "tps_cen_exact_mc": row.tps_cen_exact_mc,
                    "tps_cen_exact_low": row.tps_cen_exact_low,
                    "tps_cen_exact_high": row.tps_cen_exact_high,
                    "delta_exact_minus_simple": row.delta_exact_minus_simple,
                    "delta_low_minus_simple": row.delta_low_minus_simple,
                    "delta_high_minus_simple": row.delta_high_minus_simple,
                    "branch_avg_prefix_score": row.branch_avg_prefix_score,
                    "identity_abs_error": row.identity_abs_error,
                    "max_branch_prefix_forecast_abs_diff": row.max_branch_prefix_forecast_abs_diff,
                }
            )


def write_summary(
    path: Path,
    rows: list[PrefixResult],
    boot_cis: dict[str, tuple[float, float]],
    total_source_prefixes: int,
    predictor_name: str,
) -> dict[str, Any]:
    def mean_attr(name: str) -> float:
        return mean([float(getattr(row, name)) for row in rows])

    summary: dict[str, Any] = {
        "source_censored_prefixes_in_input": total_source_prefixes,
        "source_censored_prefixes_analyzed": len(rows),
        "intended_branches_per_prefix": 10,
        "mean_valid_resolved_branches": mean_attr("m_valid"),
        "mean_non_parse_branches": mean_attr("m_non_parse"),
        "mean_parse_error_branches": mean_attr("m_parse_error"),
        "prefixes_with_m_valid_ge_5": sum(1 for row in rows if row.m_valid >= 5),
        "mean_qhat_mc": mean_attr("qhat_mc"),
        "median_qhat_mc": percentile(sorted([row.qhat_mc for row in rows]), 0.5),
        "fraction_qhat_mc_eq_0": mean([1.0 if row.qhat_mc == 0.0 else 0.0 for row in rows]),
        "fraction_qhat_mc_gt_0_5": mean([1.0 if row.qhat_mc > 0.5 else 0.0 for row in rows]),
        "mean_tps_cen_simple": mean_attr("tps_cen_simple"),
        "mean_tps_cen_exact_mc": mean_attr("tps_cen_exact_mc"),
        "mean_delta_exact_minus_simple": mean_attr("delta_exact_minus_simple"),
        "mean_abs_delta_exact_minus_simple": mean([abs(row.delta_exact_minus_simple) for row in rows]),
        "mean_delta_low_unresolved_failure": mean_attr("delta_low_minus_simple"),
        "mean_delta_high_unresolved_success": mean_attr("delta_high_minus_simple"),
        "max_identity_abs_error": max(row.identity_abs_error for row in rows),
        "max_branch_prefix_forecast_abs_diff": max(row.max_branch_prefix_forecast_abs_diff for row in rows),
        "mean_branch_prefix_forecast_abs_diff": mean_attr("max_branch_prefix_forecast_abs_diff"),
        "parse_error_policy": "excluded from all q_Z estimates and sensitivity denominators",
        "predictor": predictor_name,
        "bootstrap_policy": "source episodes resampled with replacement; valid branches resampled within selected episode",
    }

    ci_key_map = {
        "mean_qhat_mc": "mean_qhat_mc",
        "mean_tps_cen_simple": "mean_simple",
        "mean_tps_cen_exact_mc": "mean_exact_mc",
        "mean_delta_exact_minus_simple": "mean_delta",
        "mean_abs_delta_exact_minus_simple": "mean_abs_delta",
        "mean_delta_low_unresolved_failure": "mean_delta_low",
        "mean_delta_high_unresolved_success": "mean_delta_high",
    }
    for summary_key, boot_key in ci_key_map.items():
        low, high = boot_cis[boot_key]
        summary[f"{summary_key}_ci_low"] = low
        summary[f"{summary_key}_ci_high"] = high

    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return summary


def summarize_predictor(
    rows: list[PrefixResult],
    boot_cis: dict[str, tuple[float, float]],
    total_source_prefixes: int,
    predictor_name: str,
) -> dict[str, Any]:
    def mean_attr(name: str) -> float:
        return mean([float(getattr(row, name)) for row in rows])

    summary: dict[str, Any] = {
        "predictor": predictor_name,
        "source_censored_prefixes_in_input": total_source_prefixes,
        "source_censored_prefixes_analyzed": len(rows),
        "intended_branches_per_prefix": 10,
        "mean_valid_resolved_branches": mean_attr("m_valid"),
        "mean_non_parse_branches": mean_attr("m_non_parse"),
        "mean_parse_error_branches": mean_attr("m_parse_error"),
        "prefixes_with_m_valid_ge_5": sum(1 for row in rows if row.m_valid >= 5),
        "mean_qhat_mc": mean_attr("qhat_mc"),
        "median_qhat_mc": percentile(sorted([row.qhat_mc for row in rows]), 0.5),
        "fraction_qhat_mc_eq_0": mean([1.0 if row.qhat_mc == 0.0 else 0.0 for row in rows]),
        "fraction_qhat_mc_gt_0_5": mean([1.0 if row.qhat_mc > 0.5 else 0.0 for row in rows]),
        "mean_tps_cen_simple": mean_attr("tps_cen_simple"),
        "mean_tps_cen_exact_mc": mean_attr("tps_cen_exact_mc"),
        "mean_delta_exact_minus_simple": mean_attr("delta_exact_minus_simple"),
        "mean_abs_delta_exact_minus_simple": mean([abs(row.delta_exact_minus_simple) for row in rows]),
        "mean_delta_low_unresolved_failure": mean_attr("delta_low_minus_simple"),
        "mean_delta_high_unresolved_success": mean_attr("delta_high_minus_simple"),
        "max_identity_abs_error": max(row.identity_abs_error for row in rows),
        "max_branch_prefix_forecast_abs_diff": max(row.max_branch_prefix_forecast_abs_diff for row in rows),
        "mean_branch_prefix_forecast_abs_diff": mean_attr("max_branch_prefix_forecast_abs_diff"),
    }
    ci_key_map = {
        "mean_qhat_mc": "mean_qhat_mc",
        "mean_tps_cen_simple": "mean_simple",
        "mean_tps_cen_exact_mc": "mean_exact_mc",
        "mean_delta_exact_minus_simple": "mean_delta",
        "mean_abs_delta_exact_minus_simple": "mean_abs_delta",
        "mean_delta_low_unresolved_failure": "mean_delta_low",
        "mean_delta_high_unresolved_success": "mean_delta_high",
    }
    for summary_key, boot_key in ci_key_map.items():
        low, high = boot_cis[boot_key]
        summary[f"{summary_key}_ci_low"] = low
        summary[f"{summary_key}_ci_high"] = high
    return summary


def write_predictor_summary(path: Path, summaries: list[dict[str, Any]]) -> None:
    columns = [
        "predictor",
        "source_censored_prefixes_in_input",
        "source_censored_prefixes_analyzed",
        "mean_valid_resolved_branches",
        "mean_non_parse_branches",
        "mean_parse_error_branches",
        "mean_qhat_mc",
        "mean_qhat_mc_ci_low",
        "mean_qhat_mc_ci_high",
        "median_qhat_mc",
        "fraction_qhat_mc_eq_0",
        "fraction_qhat_mc_gt_0_5",
        "mean_tps_cen_simple",
        "mean_tps_cen_simple_ci_low",
        "mean_tps_cen_simple_ci_high",
        "mean_tps_cen_exact_mc",
        "mean_tps_cen_exact_mc_ci_low",
        "mean_tps_cen_exact_mc_ci_high",
        "mean_delta_exact_minus_simple",
        "mean_delta_exact_minus_simple_ci_low",
        "mean_delta_exact_minus_simple_ci_high",
        "mean_abs_delta_exact_minus_simple",
        "mean_abs_delta_exact_minus_simple_ci_low",
        "mean_abs_delta_exact_minus_simple_ci_high",
        "mean_delta_low_unresolved_failure",
        "mean_delta_low_unresolved_failure_ci_low",
        "mean_delta_low_unresolved_failure_ci_high",
        "mean_delta_high_unresolved_success",
        "mean_delta_high_unresolved_success_ci_low",
        "mean_delta_high_unresolved_success_ci_high",
        "max_identity_abs_error",
        "max_branch_prefix_forecast_abs_diff",
        "mean_branch_prefix_forecast_abs_diff",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({column: summary.get(column, "") for column in columns})


def write_table(path: Path, summary: dict[str, Any]) -> None:
    table_rows = [
        ("Primary predictor", summary["predictor"]),
        ("Source censored prefixes in input", summary["source_censored_prefixes_in_input"]),
        ("Source censored prefixes analyzed", summary["source_censored_prefixes_analyzed"]),
        ("Intended branches per prefix", summary["intended_branches_per_prefix"]),
        ("Mean valid resolved branches", summary["mean_valid_resolved_branches"]),
        ("Mean non-parse branches", summary["mean_non_parse_branches"]),
        ("Mean parse-error branches excluded", summary["mean_parse_error_branches"]),
        ("Prefixes with M_valid >= 5", summary["prefixes_with_m_valid_ge_5"]),
        ("Mean qhat_Z_MC", summary["mean_qhat_mc"]),
        ("Median qhat_Z_MC", summary["median_qhat_mc"]),
        ("Fraction qhat_Z_MC = 0", summary["fraction_qhat_mc_eq_0"]),
        ("Fraction qhat_Z_MC > 0.5", summary["fraction_qhat_mc_gt_0_5"]),
        ("Mean TPS_cen_simple", summary["mean_tps_cen_simple"]),
        ("Mean TPS_cen_exact_MC", summary["mean_tps_cen_exact_mc"]),
        ("Mean delta exact-simple", summary["mean_delta_exact_minus_simple"]),
        ("Mean abs(delta exact-simple)", summary["mean_abs_delta_exact_minus_simple"]),
        ("Lower-bound delta, unresolved=failure", summary["mean_delta_low_unresolved_failure"]),
        ("Upper-bound delta, unresolved=success", summary["mean_delta_high_unresolved_success"]),
        ("Max identity abs error", summary["max_identity_abs_error"]),
        ("Max branch prefix forecast abs diff", summary["max_branch_prefix_forecast_abs_diff"]),
        ("Mean branch prefix forecast abs diff", summary["mean_branch_prefix_forecast_abs_diff"]),
    ]
    ci_lookup = {
        "Mean qhat_Z_MC": "mean_qhat_mc",
        "Mean TPS_cen_simple": "mean_tps_cen_simple",
        "Mean TPS_cen_exact_MC": "mean_tps_cen_exact_mc",
        "Mean delta exact-simple": "mean_delta_exact_minus_simple",
        "Mean abs(delta exact-simple)": "mean_abs_delta_exact_minus_simple",
        "Lower-bound delta, unresolved=failure": "mean_delta_low_unresolved_failure",
        "Upper-bound delta, unresolved=success": "mean_delta_high_unresolved_success",
    }
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["quantity", "value", "ci_low", "ci_high"])
        writer.writeheader()
        for quantity, value in table_rows:
            ci_key = ci_lookup.get(quantity)
            writer.writerow(
                {
                    "quantity": quantity,
                    "value": value,
                    "ci_low": summary.get(f"{ci_key}_ci_low") if ci_key else "",
                    "ci_high": summary.get(f"{ci_key}_ci_high") if ci_key else "",
                }
            )


def write_figure(path: Path, rows: list[PrefixResult]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#c43b3b" if row.prefix_mean_f > 0.5 else "#2f6f9f" for row in rows]
    plt.figure(figsize=(6.2, 4.2))
    plt.scatter(
        [row.qhat_mc for row in rows],
        [row.delta_exact_minus_simple for row in rows],
        c=colors,
        s=28,
        alpha=0.8,
        linewidths=0.3,
        edgecolors="#222222",
    )
    plt.axhline(0.0, color="#333333", linewidth=1.0)
    plt.xlabel(r"$\hat{q}^{MC}_Z$")
    plt.ylabel(r"$\Delta$ TPS exact-MC - simple")
    plt.title("HotpotQA censored-prefix exact-q_Z audit")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def run(args: argparse.Namespace) -> None:
    input_path = Path(args.input)
    raw_input_path = Path(args.raw_input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_predictor_rows = read_jsonl(input_path)
    source_predictors_by_episode: dict[str, dict[str, Any]] = {}
    for row in source_predictor_rows:
        episode_id = row.get("episode_id")
        if not episode_id:
            raise ValueError("predictor row missing episode_id")
        source_predictors_by_episode[str(episode_id)] = row

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in read_jsonl(raw_input_path):
        episode_id = str(row.get("episode_id"))
        source_id = row.get("source_episode_id")
        if not source_id:
            raise ValueError(f"{row.get('episode_id')}: missing source_episode_id")
        source_predictor_row = source_predictors_by_episode.get(str(source_id))
        if source_predictor_row is not None:
            row = dict(row)
            row["_source_predictor_row"] = source_predictor_row
        groups.setdefault(str(source_id), []).append(row)

    predictor_names = args.predictor or list(DEFAULT_PREDICTORS)
    all_results: list[PrefixResult] = []
    summaries: list[dict[str, Any]] = []
    skipped_predictors: dict[str, str] = {}

    for predictor_idx, predictor_name in enumerate(predictor_names):
        results: list[PrefixResult] = []
        try:
            for source_id, branches in sorted(groups.items()):
                result = build_prefix_result(
                    source_id,
                    branches,
                    predictor_name=predictor_name,
                    forecast_field=args.forecast_field,
                    eps=args.eps,
                    min_valid=args.min_valid_branches,
                )
                if result is not None:
                    results.append(result)
        except (KeyError, ValueError) as exc:
            skipped_predictors[predictor_name] = str(exc)
            continue

        if not results:
            skipped_predictors[predictor_name] = "No prefixes survived the valid-branch threshold"
            continue

        boot_cis = bootstrap_summary(
            results,
            reps=args.bootstrap_reps,
            seed=args.seed + (1009 * predictor_idx),
        )
        summaries.append(
            summarize_predictor(
                results,
                boot_cis,
                total_source_prefixes=len(groups),
                predictor_name=predictor_name,
            )
        )
        all_results.extend(results)

    if not summaries:
        raise ValueError(f"No predictors could be analyzed; skipped={skipped_predictors}")

    primary = next(
        (summary for summary in summaries if summary["predictor"] == "verbal_confidences_platt_split"),
        summaries[0],
    )
    primary_summary = dict(primary)
    primary_summary.update(
        {
            "predictors_analyzed": [summary["predictor"] for summary in summaries],
            "skipped_predictors": skipped_predictors,
            "source_predictor_input": str(input_path),
            "continued_branch_input": str(raw_input_path),
            "prefix_forecast_policy": "canonical original-source predictor stream joined by source_episode_id",
            "parse_error_policy": "excluded from all q_Z estimates and sensitivity denominators",
            "bootstrap_policy": "source episodes resampled with replacement; valid branches resampled within selected episode",
        }
    )
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(primary_summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with (output_dir / "predictor_summaries.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "summaries": summaries,
                "skipped_predictors": skipped_predictors,
                "source_predictor_input": str(input_path),
                "continued_branch_input": str(raw_input_path),
                "prefix_forecast_policy": "canonical original-source predictor stream joined by source_episode_id",
                "parse_error_policy": "excluded from all q_Z estimates and sensitivity denominators",
                "bootstrap_policy": "source episodes resampled with replacement; valid branches resampled within selected episode",
            },
            handle,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")

    write_table(output_dir / "table.csv", primary_summary)
    write_predictor_summary(output_dir / "predictor_summary.csv", summaries)
    write_rows(output_dir / "prefix_scores.csv", all_results)
    primary_results = [row for row in all_results if row.predictor == primary["predictor"]]
    write_figure(output_dir / "qhat_vs_delta.png", primary_results)

    print(json.dumps(primary_summary, indent=2, sort_keys=True))
    print(f"Wrote {output_dir / 'prefix_scores.csv'}")
    print(f"Wrote {output_dir / 'table.csv'}")
    print(f"Wrote {output_dir / 'predictor_summary.csv'}")
    print(f"Wrote {output_dir / 'predictor_summaries.json'}")
    print(f"Wrote {output_dir / 'summary.json'}")
    print(f"Wrote {output_dir / 'qhat_vs_delta.png'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Canonical original-source predictor JSONL from predictors/convert_traces.py.",
    )
    parser.add_argument("--raw-input", type=Path, default=DEFAULT_RAW_INPUT, help="Raw continued trace JSONL with source metadata.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--predictor",
        action="append",
        default=None,
        help="Predictor to analyze. Repeatable. Defaults to all stepwise raw/Platt predictors.",
    )
    parser.add_argument("--forecast-field", default="verbalized_confidence")
    parser.add_argument("--min-valid-branches", type=int, default=5)
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eps", type=float, default=DEFAULT_EPS)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
