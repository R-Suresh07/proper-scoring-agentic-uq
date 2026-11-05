"""Estimate q_Z sensitivity to M = 2, 5, 7, and 10 cached rollouts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.qz_mc_exact_score_demo import (  # noqa: E402
    PrefixResult,
    build_prefix_result,
    read_jsonl,
)


DEFAULT_PREDICTOR_INPUT = Path(
    "outputs/traces/gemma4-31b/"
    "auq_uam_hotpotqa_dev_fullwiki_2000_gemma_4_31b.predictors.jsonl"
)
DEFAULT_CONTINUATION_INPUT = Path(
    "outputs/traces/hotpotqa-continued/"
    "auq_uam_hotpotqa_continued_mcdropout_run.jsonl"
)
DEFAULT_OUTPUT_DIR = Path("rebuttal/qz_rollout_sensitivity/outputs")
PREDICTOR = "verbal_confidences_platt_split"
M_VALUES = (2, 5, 7, 10)


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean requires values")
    return sum(values) / len(values)


def percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise ValueError("percentile requires values")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = quantile * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def weighted_logit_coefficient(forecasts: Sequence[float]) -> float:
    length = len(forecasts)
    raw_weights = [float(length - index) for index in range(length)]
    total = sum(raw_weights)
    return sum(
        (weight / total) * math.log(probability / (1.0 - probability))
        for weight, probability in zip(raw_weights, forecasts)
    )


def load_prefix_results(
    predictor_input: Path,
    continuation_input: Path,
) -> list[PrefixResult]:
    source_rows = read_jsonl(predictor_input)
    source_by_episode = {
        str(row["episode_id"]): row
        for row in source_rows
        if row.get("episode_id")
    }
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for branch in read_jsonl(continuation_input):
        source_id = branch.get("source_episode_id")
        if not source_id:
            raise ValueError(f"{branch.get('episode_id')}: missing source_episode_id")
        joined = dict(branch)
        source_row = source_by_episode.get(str(source_id))
        if source_row is not None:
            joined["_source_predictor_row"] = source_row
        groups[str(source_id)].append(joined)

    results: list[PrefixResult] = []
    for source_id, branches in sorted(groups.items()):
        result = build_prefix_result(
            source_id,
            branches,
            predictor_name=PREDICTOR,
            forecast_field="verbalized_confidence",
            eps=1e-6,
            min_valid=5,
        )
        if result is not None:
            results.append(result)
    if len(results) != 87:
        raise RuntimeError(f"expected 87 retained prefixes, found {len(results)}")
    return results


def sample_qhat_without_replacement(
    row: PrefixResult,
    m: int,
    rng: random.Random,
) -> float:
    if m > len(row.valid_outcomes):
        raise ValueError("M exceeds valid outcomes")
    return sum(rng.sample(list(row.valid_outcomes), m)) / m


def sample_qhat_with_replacement(
    row: PrefixResult,
    m: int,
    rng: random.Random,
) -> float:
    return mean([float(rng.choice(row.valid_outcomes)) for _ in range(m)])


def aggregate_for_qhats(
    rows: Sequence[PrefixResult],
    qhats: Sequence[float],
    coefficients: dict[str, float],
) -> tuple[float, float, float]:
    mean_qhat = mean(qhats)
    mean_simple = mean([row.tps_cen_simple for row in rows])
    corrections = [
        qhat * coefficients[row.source_episode_id]
        for row, qhat in zip(rows, qhats)
    ]
    delta = mean(corrections)
    return mean_qhat, mean_simple + delta, delta


def rollout_subsampling_distribution(
    rows: Sequence[PrefixResult],
    m: int,
    coefficients: dict[str, float],
    reps: int,
    rng: random.Random,
) -> dict[str, list[float]]:
    distribution = {"mean_qhat": [], "mean_exact_tps": [], "mean_delta": []}
    for _ in range(reps):
        qhats = [
            sample_qhat_without_replacement(row, m, rng)
            for row in rows
        ]
        qhat, exact, delta = aggregate_for_qhats(rows, qhats, coefficients)
        distribution["mean_qhat"].append(qhat)
        distribution["mean_exact_tps"].append(exact)
        distribution["mean_delta"].append(delta)
    return distribution


def nested_bootstrap_distribution(
    rows: Sequence[PrefixResult],
    m: int,
    coefficients: dict[str, float],
    reps: int,
    rng: random.Random,
) -> dict[str, list[float]]:
    distribution = {"mean_qhat": [], "mean_exact_tps": [], "mean_delta": []}
    for _ in range(reps):
        sampled_rows = [rng.choice(rows) for _ in rows]
        qhats = [
            sample_qhat_with_replacement(row, m, rng)
            for row in sampled_rows
        ]
        qhat, exact, delta = aggregate_for_qhats(
            sampled_rows,
            qhats,
            coefficients,
        )
        distribution["mean_qhat"].append(qhat)
        distribution["mean_exact_tps"].append(exact)
        distribution["mean_delta"].append(delta)
    return distribution


def endpoint_summary(
    rows: Sequence[PrefixResult],
    coefficients: dict[str, float],
) -> dict[str, float]:
    simple = mean([row.tps_cen_simple for row in rows])
    lower_corrections = [
        min(0.0, coefficients[row.source_episode_id])
        for row in rows
    ]
    upper_corrections = [
        max(0.0, coefficients[row.source_episode_id])
        for row in rows
    ]
    return {
        "mean_simple_tps": simple,
        "aggregate_correction_lower_qz_0_1": mean(lower_corrections),
        "aggregate_correction_upper_qz_0_1": mean(upper_corrections),
        "aggregate_exact_tps_lower_qz_0_1": (
            simple + mean(lower_corrections)
        ),
        "aggregate_exact_tps_upper_qz_0_1": (
            simple + mean(upper_corrections)
        ),
    }


def analyze_cell(
    cohort: str,
    rows: Sequence[PrefixResult],
    m: int,
    coefficients: dict[str, float],
    subsample_reps: int,
    bootstrap_reps: int,
    seed: int,
) -> dict[str, Any]:
    rng_subsample = random.Random(seed)
    rng_bootstrap = random.Random(seed + 1_000_003)
    subsampling = rollout_subsampling_distribution(
        rows,
        m,
        coefficients,
        subsample_reps,
        rng_subsample,
    )
    bootstrap = nested_bootstrap_distribution(
        rows,
        m,
        coefficients,
        bootstrap_reps,
        rng_bootstrap,
    )
    # The expected value over all size-M subsamples is each prefix's empirical
    # success rate. Use that exact expectation for the reported point estimate;
    # use the draws only to describe finite-M variability.
    expected_qhats = [row.qhat_mc for row in rows]
    mean_qhat, mean_exact, mean_delta = aggregate_for_qhats(
        rows,
        expected_qhats,
        coefficients,
    )
    mean_simple = mean([row.tps_cen_simple for row in rows])
    row = {
        "cohort": cohort,
        "M": m,
        "n_prefixes": len(rows),
        "mean_available_valid_branches": mean(
            [float(result.m_valid) for result in rows]
        ),
        "mean_simple_tps": mean_simple,
        "mean_qhat": mean_qhat,
        "mean_exact_tps": mean_exact,
        "mean_delta_exact_minus_simple": mean_delta,
        "qhat_subsample_p05": percentile(subsampling["mean_qhat"], 0.05),
        "qhat_subsample_p95": percentile(subsampling["mean_qhat"], 0.95),
        "delta_subsample_p05": percentile(subsampling["mean_delta"], 0.05),
        "delta_subsample_p95": percentile(subsampling["mean_delta"], 0.95),
        "qhat_ci_low": percentile(bootstrap["mean_qhat"], 0.025),
        "qhat_ci_high": percentile(bootstrap["mean_qhat"], 0.975),
        "qhat_ci_width": (
            percentile(bootstrap["mean_qhat"], 0.975)
            - percentile(bootstrap["mean_qhat"], 0.025)
        ),
        "exact_tps_ci_low": percentile(bootstrap["mean_exact_tps"], 0.025),
        "exact_tps_ci_high": percentile(bootstrap["mean_exact_tps"], 0.975),
        "exact_tps_ci_width": (
            percentile(bootstrap["mean_exact_tps"], 0.975)
            - percentile(bootstrap["mean_exact_tps"], 0.025)
        ),
        "delta_ci_low": percentile(bootstrap["mean_delta"], 0.025),
        "delta_ci_high": percentile(bootstrap["mean_delta"], 0.975),
        "delta_ci_width": (
            percentile(bootstrap["mean_delta"], 0.975)
            - percentile(bootstrap["mean_delta"], 0.025)
        ),
        "probability_delta_negative_subsampling": mean(
            [1.0 if value < 0.0 else 0.0 for value in subsampling["mean_delta"]]
        ),
        "probability_joint_qualitative_subsampling": mean(
            [
                1.0 if qhat > 0.0 and delta < 0.0 else 0.0
                for qhat, delta in zip(
                    subsampling["mean_qhat"],
                    subsampling["mean_delta"],
                )
            ]
        ),
        "subsample_reps": subsample_reps,
        "bootstrap_reps": bootstrap_reps,
    }
    row.update(endpoint_summary(rows, coefficients))
    return row


def write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: Sequence[dict[str, Any]], path: Path) -> None:
    lines = [
        "| Cohort | M | Prefixes | Mean q_Z | 95% CI | Exact TPS | 95% CI (width) | Δ exact−simple | 95% CI | P(Δ<0) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['cohort']} | {row['M']} | {row['n_prefixes']} "
            f"| {row['mean_qhat']:.4f} "
            f"| [{row['qhat_ci_low']:.4f}, {row['qhat_ci_high']:.4f}] "
            f"| {row['mean_exact_tps']:.4f} "
            f"| [{row['exact_tps_ci_low']:.4f}, "
            f"{row['exact_tps_ci_high']:.4f}] "
            f"({row['exact_tps_ci_width']:.4f}) "
            f"| {row['mean_delta_exact_minus_simple']:+.4f} "
            f"| [{row['delta_ci_low']:+.4f}, {row['delta_ci_high']:+.4f}] "
            f"| {row['probability_delta_negative_subsampling']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run cached HotpotQA q_Z sensitivity for M=2,5,7,10."
    )
    parser.add_argument(
        "--predictor-input",
        type=Path,
        default=DEFAULT_PREDICTOR_INPUT,
    )
    parser.add_argument(
        "--continuation-input",
        type=Path,
        default=DEFAULT_CONTINUATION_INPUT,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--subsample-reps", type=int, default=5000)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260728)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = load_prefix_results(
        args.predictor_input,
        args.continuation_input,
    )
    coefficients = {
        row.source_episode_id: weighted_logit_coefficient(row.forecasts)
        for row in results
    }
    fixed = [row for row in results if row.m_valid >= max(M_VALUES)]

    rows: list[dict[str, Any]] = []
    for index, m in enumerate(M_VALUES):
        rows.append(
            analyze_cell(
                "fixed_M_ge_10",
                fixed,
                m,
                coefficients,
                args.subsample_reps,
                args.bootstrap_reps,
                args.seed + 10_000 * index,
            )
        )
    for index, m in enumerate(M_VALUES):
        eligible = [row for row in results if row.m_valid >= m]
        rows.append(
            analyze_cell(
                "all_eligible",
                eligible,
                m,
                coefficients,
                args.subsample_reps,
                args.bootstrap_reps,
                args.seed + 100_000 + 10_000 * index,
            )
        )

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, output_dir / "summary.csv")
    write_markdown(rows, output_dir / "table.md")
    coefficient_rows = []
    for row in results:
        coefficient = coefficients[row.source_episode_id]
        coefficient_rows.append(
            {
                "source_episode_id": row.source_episode_id,
                "M_valid": row.m_valid,
                "successes": sum(row.valid_outcomes),
                "qhat_all_valid": row.qhat_mc,
                "A_weighted_prefix_logit": coefficient,
                "correction_lower_qz_0_1": min(0.0, coefficient),
                "correction_upper_qz_0_1": max(0.0, coefficient),
                "simple_tps": row.tps_cen_simple,
                "exact_tps_lower_qz_0_1": (
                    row.tps_cen_simple + min(0.0, coefficient)
                ),
                "exact_tps_upper_qz_0_1": (
                    row.tps_cen_simple + max(0.0, coefficient)
                ),
            }
        )
    write_csv(coefficient_rows, output_dir / "prefix_coefficients.csv")

    coefficient_values = list(coefficients.values())
    all_valid_qhats = [row.qhat_mc for row in results]
    original_qhat, original_exact, original_delta = aggregate_for_qhats(
        results,
        all_valid_qhats,
        coefficients,
    )
    metadata = {
        "predictor": PREDICTOR,
        "M_values": list(M_VALUES),
        "n_retained_prefixes": len(results),
        "n_fixed_M_ge_10": len(fixed),
        "eligible_prefixes": {
            str(m): sum(row.m_valid >= m for row in results)
            for m in M_VALUES
        },
        "valid_branch_distribution": {
            str(m): sum(row.m_valid == m for row in results)
            for m in sorted({row.m_valid for row in results})
        },
        "A_distribution": {
            "mean": mean(coefficient_values),
            "median": percentile(coefficient_values, 0.5),
            "p05": percentile(coefficient_values, 0.05),
            "p95": percentile(coefficient_values, 0.95),
            "min": min(coefficient_values),
            "max": max(coefficient_values),
            "fraction_negative": mean(
                [1.0 if value < 0.0 else 0.0 for value in coefficient_values]
            ),
            "fraction_positive": mean(
                [1.0 if value > 0.0 else 0.0 for value in coefficient_values]
            ),
        },
        "original_all_valid_anchor": {
            "n_prefixes": len(results),
            "mean_qhat": original_qhat,
            "mean_simple_tps": mean(
                [row.tps_cen_simple for row in results]
            ),
            "mean_exact_tps": original_exact,
            "mean_delta_exact_minus_simple": original_delta,
        },
        "point_estimate_policy": (
            "exact expectation over size-M subsamples from each cached outcome "
            "pool; finite-M variation is reported separately"
        ),
        "subsampling_policy": (
            "M cached valid outcomes sampled without replacement within prefix"
        ),
        "bootstrap_policy": (
            "prefixes sampled with replacement; M valid outcomes sampled with "
            "replacement within each selected prefix"
        ),
        "new_model_calls": 0,
        "subsample_reps": args.subsample_reps,
        "bootstrap_reps": args.bootstrap_reps,
        "seed": args.seed,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"retained_prefixes={len(results)}")
    print(f"fixed_cohort={len(fixed)}")
    print(f"table={output_dir / 'table.md'}")


if __name__ == "__main__":
    main()
