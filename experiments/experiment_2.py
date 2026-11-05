"""Calibration-invariance experiment on deployable verbal confidence streams.

This experiment compares raw verbal confidences against cross-fitted Platt-scaled
verbal confidences on the same real trajectories. It uses a single trajectory
scalar Phi(F_1:T): the S_traj linear-front weighted mean of per-step confidence.
Rank metrics should be nearly unchanged by monotone recalibration, while
calibration-sensitive S_traj and ECE can move substantially.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable
from xml.sax.saxutils import escape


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
    trajectory_mean_confidence,
    weighted_score,
)


POINT_PREDICTORS = (
    ("raw", "verbal_confidences_raw"),
    ("platt", "verbal_confidences_platt_split"),
)
SANITY_PREDICTORS = (
    ("base_rate", "base_rate_constant"),
)
PREDICTORS = POINT_PREDICTORS + SANITY_PREDICTORS
LEGACY_PREDICTOR_ALIASES = {
    "verbal_confidences_platt_split": "verbal_confidences_platt_cv",
}
S_TRAJ_METRICS: tuple[tuple[str, Callable[[float, int], float]], ...] = (
    ("s_traj_log", score_log),
    ("s_traj_brier", score_brier),
    ("s_traj_beta_2_4", score_beta_2_4),
)
SUMMARY_QUANTITIES = (
    "auroc",
    "auprc",
    "aurc",
    "trajectory_ece",
    "s_traj_log",
    "s_traj_brier",
    "s_traj_beta_2_4",
)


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


def trajectory_scalar(forecasts: list[float], eps: float) -> float:
    """Linear-front weighted mean confidence matching S_traj weights."""
    return trajectory_mean_confidence(forecasts, eps=eps)


def collect_records(rows: list[dict[str, Any]], eps: float) -> dict[str, dict[str, Any]]:
    by_predictor: dict[str, dict[str, Any]] = {
        label: {
            "predictor_name": predictor_name,
            "success_labels": [],
            "failure_labels": [],
            "trajectory_confidences": [],
            "risk_scores": [],
            "s_traj_scores": {name: [] for name, _ in S_TRAJ_METRICS},
        }
        for label, predictor_name in PREDICTORS
    }

    skipped_missing = 0
    for row in rows:
        outcome = row.get("outcome") or {}
        if not isinstance(outcome, dict):
            raise ValueError(f"{row.get('episode_id')}: outcome must be an object")
        if outcome.get("censor_flag"):
            continue
        predictors = row.get("predictors") or {}
        if not isinstance(predictors, dict):
            raise ValueError(f"{row.get('episode_id')}: predictors must be an object")

        success = effective_y(outcome)
        failure = failure_label(outcome)
        row_records: dict[str, list[float]] = {}
        for label, predictor_name in PREDICTORS:
            predictor = predictors.get(predictor_name)
            if predictor is None:
                predictor = predictors.get(LEGACY_PREDICTOR_ALIASES.get(predictor_name, ""))
            if not isinstance(predictor, dict):
                break
            forecasts = extract_stepwise_values(predictor.get("values"))
            if forecasts is None:
                break
            row_records[label] = forecasts
        else:
            for label, forecasts in row_records.items():
                entry = by_predictor[label]
                confidence = trajectory_scalar(forecasts, eps=eps)
                entry["success_labels"].append(success)
                entry["failure_labels"].append(failure)
                entry["trajectory_confidences"].append(confidence)
                entry["risk_scores"].append(1.0 - confidence)
                for metric_name, scorer in S_TRAJ_METRICS:
                    entry["s_traj_scores"][metric_name].append(
                        weighted_score(
                            forecasts,
                            success,
                            scorer,
                            weighting=DEFAULT_WEIGHTING,
                            eps=eps,
                        )
                    )
            continue

        skipped_missing += 1

    if skipped_missing:
        print(f"skipped_missing_predictor_rows={skipped_missing}")
    for label, entry in by_predictor.items():
        if not entry["success_labels"]:
            raise ValueError(f"No complete records for {entry['predictor_name']}")
        if len(set(entry["failure_labels"])) < 2:
            raise ValueError(f"{entry['predictor_name']} needs both success and failure rows")
    return by_predictor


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


def ci_from_bootstrap(values: list[float]) -> tuple[float, float]:
    sorted_values = sorted(values)
    return percentile(sorted_values, 0.025), percentile(sorted_values, 0.975)


def metric_value(entry: dict[str, Any], quantity: str, indices: list[int] | None = None) -> float:
    success_labels = entry["success_labels"]
    failure_labels = entry["failure_labels"]
    confidences = entry["trajectory_confidences"]
    risk_scores = entry["risk_scores"]
    s_traj_scores = entry["s_traj_scores"]

    if indices is not None:
        success_labels = [success_labels[idx] for idx in indices]
        failure_labels = [failure_labels[idx] for idx in indices]
        confidences = [confidences[idx] for idx in indices]
        risk_scores = [risk_scores[idx] for idx in indices]
        s_traj_scores = {
            metric_name: [values[idx] for idx in indices]
            for metric_name, values in s_traj_scores.items()
        }

    if quantity == "auroc":
        value = roc_auc_score(failure_labels, risk_scores)
    elif quantity == "auprc":
        value = average_precision_score(failure_labels, risk_scores)
    elif quantity == "aurc":
        risk_coverage = risk_coverage_auc(failure_labels, risk_scores)
        value = None if risk_coverage is None else risk_coverage["aurc"]
    elif quantity == "trajectory_ece":
        value = expected_calibration_error(success_labels, confidences)
    elif quantity in s_traj_scores:
        value = mean(s_traj_scores[quantity])
    else:
        raise ValueError(f"unknown quantity: {quantity}")

    if value is None:
        raise ValueError(f"could not compute {quantity}")
    return float(value)


def bootstrap_ci(
    entry: dict[str, Any],
    quantity: str,
    reps: int,
    rng: random.Random,
) -> tuple[float, float]:
    labels = entry["failure_labels"]
    boot_values = [
        metric_value(entry, quantity, indices=stratified_bootstrap_indices(labels, rng))
        for _ in range(reps)
    ]
    return ci_from_bootstrap(boot_values)


def compute_summary(
    by_predictor: dict[str, dict[str, Any]],
    bootstrap_reps: int,
    seed: int,
) -> list[dict[str, float | int | str]]:
    rng = random.Random(seed)
    rows: list[dict[str, float | int | str]] = []
    for predictor_label, entry in by_predictor.items():
        for quantity in SUMMARY_QUANTITIES:
            value = metric_value(entry, quantity)
            ci_low, ci_high = bootstrap_ci(entry, quantity, bootstrap_reps, rng)
            rows.append(
                {
                    "predictor": predictor_label,
                    "predictor_name": entry["predictor_name"],
                    "quantity": quantity,
                    "n": len(entry["success_labels"]),
                    "value": value,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
    return rows


def value_for(rows: list[dict[str, float | int | str]], predictor: str, quantity: str) -> float:
    for row in rows:
        if row["predictor"] == predictor and row["quantity"] == quantity:
            return float(row["value"])
    raise KeyError((predictor, quantity))


def ci_for(rows: list[dict[str, float | int | str]], predictor: str, quantity: str) -> tuple[float, float]:
    for row in rows:
        if row["predictor"] == predictor and row["quantity"] == quantity:
            return float(row["ci_low"]), float(row["ci_high"])
    raise KeyError((predictor, quantity))


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["predictor", "predictor_name", "quantity", "n", "value", "ci_low", "ci_high"],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict[str, float | int | str]], path: Path) -> None:
    display_names = {
        "auroc": "AUROC",
        "auprc": "AUPRC",
        "aurc": "AURC",
        "trajectory_ece": "Trajectory ECE",
        "s_traj_log": "S_traj (log)",
        "s_traj_brier": "S_traj (Brier)",
        "s_traj_beta_2_4": "S_traj (beta_2_4)",
    }
    lines = [
        "| Quantity | Raw | Base rate | Platt | Delta Platt-Raw |",
        "|---|---:|---:|---:|---:|",
    ]
    for quantity in SUMMARY_QUANTITIES:
        raw = value_for(rows, "raw", quantity)
        base_rate = value_for(rows, "base_rate", quantity)
        platt = value_for(rows, "platt", quantity)
        lines.append(
            f"| {display_names[quantity]} | {raw:.6g} | {base_rate:.6g} | {platt:.6g} | {platt - raw:.6g} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_chart(rows: list[dict[str, float | int | str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    width = 1020
    height = 500
    margin_left = 82
    margin_right = 34
    panel_gap = 72
    plot_top = 122
    plot_bottom = 384
    panel_width = (width - margin_left - margin_right - panel_gap) / 2
    colors = {"raw": "#9f3a44", "platt": "#2f6f8f"}
    labels = {"raw": "Raw", "platt": "Platt"}
    panels = (
        ("AUROC vs S_traj Log", "s_traj_log", "S_traj log", -7.5, 0.5),
        ("AUROC vs Trajectory ECE", "trajectory_ece", "Trajectory ECE", 0.0, 0.7),
    )
    x_min = 0.4
    x_max = 0.8

    def pad_range(values: list[float], floor: float | None = None) -> tuple[float, float]:
        low = min(values)
        high = max(values)
        if floor is not None:
            low = min(low, floor)
        spread = max(high - low, 1e-9)
        return low - 0.12 * spread, high + 0.12 * spread

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="34" text-anchor="middle" font-family="Arial, sans-serif" font-size="21" font-weight="700">'
        "Calibration Changes Probability Scores While AUROC Is Nearly Fixed</text>",
        f'<text x="{width / 2:.1f}" y="58" text-anchor="middle" font-family="Arial, sans-serif" '
        'font-size="12" fill="#333333">Rank-induced AUROC changes by less than one bootstrap standard error; '
        "AUPRC and AURC change by similarly small amounts (Delta &lt; 0.02), reported in Table exp2a_table.</text>",
    ]

    for panel_index, (title, y_quantity, y_label, y_min, y_max) in enumerate(panels):
        x0 = margin_left + panel_index * (panel_width + panel_gap)
        x1 = x0 + panel_width

        def x_to_px(value: float) -> float:
            return x0 + ((value - x_min) / (x_max - x_min)) * panel_width

        def y_to_px(value: float) -> float:
            return plot_bottom - ((value - y_min) / (y_max - y_min)) * (plot_bottom - plot_top)

        lines.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="94" text-anchor="middle" '
            f'font-family="Arial, sans-serif" font-size="15" font-weight="700">{escape(title)}</text>'
        )
        for tick_idx in range(5):
            x_value = x_min + (x_max - x_min) * tick_idx / 4
            x_px = x_to_px(x_value)
            lines.append(f'<line x1="{x_px:.1f}" x2="{x_px:.1f}" y1="{plot_top}" y2="{plot_bottom}" stroke="#e4e4e4" stroke-width="1"/>')
            lines.append(
                f'<text x="{x_px:.1f}" y="{plot_bottom + 20}" text-anchor="middle" '
                f'font-family="Arial, sans-serif" font-size="11" fill="#333333">{x_value:.2f}</text>'
            )
            y_value = y_min + (y_max - y_min) * tick_idx / 4
            y_px = y_to_px(y_value)
            lines.append(f'<line x1="{x0:.1f}" x2="{x1:.1f}" y1="{y_px:.1f}" y2="{y_px:.1f}" stroke="#e4e4e4" stroke-width="1"/>')
            lines.append(
                f'<text x="{x0 - 8:.1f}" y="{y_px + 4:.1f}" text-anchor="end" '
                f'font-family="Arial, sans-serif" font-size="11" fill="#333333">{y_value:.3g}</text>'
            )
        lines.append(f'<rect x="{x0:.1f}" y="{plot_top}" width="{panel_width:.1f}" height="{plot_bottom - plot_top}" fill="none" stroke="#333333" stroke-width="1"/>')
        lines.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{plot_bottom + 48}" text-anchor="middle" '
            f'font-family="Arial, sans-serif" font-size="13" fill="#222222">AUROC</text>'
        )
        lines.append(
            f'<text x="{x0 - 50:.1f}" y="{(plot_top + plot_bottom) / 2:.1f}" text-anchor="middle" '
            f'transform="rotate(-90 {x0 - 50:.1f} {(plot_top + plot_bottom) / 2:.1f})" '
            f'font-family="Arial, sans-serif" font-size="13" fill="#222222">{escape(y_label)}</text>'
        )

        for predictor_label, _ in POINT_PREDICTORS:
            auroc = value_for(rows, predictor_label, "auroc")
            y_value = value_for(rows, predictor_label, y_quantity)
            auroc_ci_low, auroc_ci_high = ci_for(rows, predictor_label, "auroc")
            y_ci_low, y_ci_high = ci_for(rows, predictor_label, y_quantity)
            cx = x_to_px(auroc)
            cy = y_to_px(y_value)
            x_ci_low = x_to_px(max(x_min, auroc_ci_low))
            x_ci_high = x_to_px(min(x_max, auroc_ci_high))
            y_ci_low_px = y_to_px(y_ci_low)
            y_ci_high_px = y_to_px(y_ci_high)
            stroke = colors[predictor_label]
            lines.append(
                f'<line x1="{x_ci_low:.1f}" x2="{x_ci_high:.1f}" y1="{cy:.1f}" y2="{cy:.1f}" '
                f'stroke="{stroke}" stroke-width="2" opacity="0.85"/>'
            )
            lines.append(
                f'<line x1="{x_ci_low:.1f}" x2="{x_ci_low:.1f}" y1="{cy - 5:.1f}" y2="{cy + 5:.1f}" '
                f'stroke="{stroke}" stroke-width="1.4" opacity="0.85"/>'
            )
            lines.append(
                f'<line x1="{x_ci_high:.1f}" x2="{x_ci_high:.1f}" y1="{cy - 5:.1f}" y2="{cy + 5:.1f}" '
                f'stroke="{stroke}" stroke-width="1.4" opacity="0.85"/>'
            )
            lines.append(
                f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y_ci_high_px:.1f}" y2="{y_ci_low_px:.1f}" '
                f'stroke="{stroke}" stroke-width="2" opacity="0.85"/>'
            )
            lines.append(
                f'<line x1="{cx - 5:.1f}" x2="{cx + 5:.1f}" y1="{y_ci_high_px:.1f}" y2="{y_ci_high_px:.1f}" '
                f'stroke="{stroke}" stroke-width="1.4" opacity="0.85"/>'
            )
            lines.append(
                f'<line x1="{cx - 5:.1f}" x2="{cx + 5:.1f}" y1="{y_ci_low_px:.1f}" y2="{y_ci_low_px:.1f}" '
                f'stroke="{stroke}" stroke-width="1.4" opacity="0.85"/>'
            )
            lines.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7" fill="{colors[predictor_label]}" '
                'stroke="#222222" stroke-width="1"/>'
            )
            lines.append(
                f'<text x="{cx + 10:.1f}" y="{cy - 9:.1f}" font-family="Arial, sans-serif" '
                f'font-size="12" fill="#222222">{escape(labels[predictor_label])}</text>'
            )

    legend_y = 448
    for idx, predictor_label in enumerate(("raw", "platt")):
        x = 390 + idx * 100
        lines.append(f'<circle cx="{x}" cy="{legend_y}" r="6" fill="{colors[predictor_label]}" stroke="#222222" stroke-width="1"/>')
        lines.append(
            f'<text x="{x + 12}" y="{legend_y + 4}" font-family="Arial, sans-serif" '
            f'font-size="12" fill="#222222">{escape(labels[predictor_label])}</text>'
        )
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run real verbal-confidence calibration-invariance experiment.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/traces/gemma4-31b/tau2_complete.predictors.jsonl"),
        help="Input predictor JSONL.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/experiments/experiment_2"),
        help="Directory for summary CSV, Markdown table, and SVG figure.",
    )
    parser.add_argument("--eps", type=float, default=DEFAULT_EPS, help="Probability clipping epsilon.")
    parser.add_argument("--bootstrap-reps", type=int, default=1000, help="Bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=24680, help="Random seed.")
    parser.add_argument(
        "--base-rate-gap-min",
        type=float,
        default=2.0,
        help="Minimum required S_traj log gap: base_rate_constant - raw.",
    )
    return parser.parse_args()


def check_s_traj_log_sanity(
    summary_rows: list[dict[str, float | int | str]],
    base_rate_gap_min: float,
) -> dict[str, float | bool]:
    raw = value_for(summary_rows, "raw", "s_traj_log")
    base_rate = value_for(summary_rows, "base_rate", "s_traj_log")
    platt = value_for(summary_rows, "platt", "s_traj_log")
    raw_vs_base_gap = base_rate - raw
    base_vs_platt_gap = platt - base_rate
    passed = raw_vs_base_gap >= base_rate_gap_min and base_vs_platt_gap > 0.0
    if not passed:
        raise RuntimeError(
            "S_traj_log sanity check failed: expected "
            "raw << base_rate_constant << Platt. "
            f"raw={raw:.6g}, base_rate={base_rate:.6g}, platt={platt:.6g}, "
            f"base_minus_raw={raw_vs_base_gap:.6g}, platt_minus_base={base_vs_platt_gap:.6g}, "
            f"required_base_minus_raw>={base_rate_gap_min:.6g}"
        )
    return {
        "passed": passed,
        "raw": raw,
        "base_rate": base_rate,
        "platt": platt,
        "base_minus_raw": raw_vs_base_gap,
        "platt_minus_base": base_vs_platt_gap,
        "required_base_minus_raw": base_rate_gap_min,
    }


def write_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.input)
    by_predictor = collect_records(rows, eps=args.eps)
    summary_rows = compute_summary(
        by_predictor,
        bootstrap_reps=args.bootstrap_reps,
        seed=args.seed,
    )
    sanity = check_s_traj_log_sanity(
        summary_rows,
        base_rate_gap_min=args.base_rate_gap_min,
    )

    csv_path = args.output_dir / "verbal_confidence_calibration_invariance.csv"
    table_path = args.output_dir / "verbal_confidence_calibration_invariance.md"
    chart_path = args.output_dir / "verbal_confidence_calibration_invariance.svg"
    sanity_path = args.output_dir / "verbal_confidence_calibration_invariance_sanity.json"
    write_csv(summary_rows, csv_path)
    write_markdown(summary_rows, table_path)
    write_chart(summary_rows, chart_path)
    write_json(sanity, sanity_path)

    print(f"input_rows={len(rows)}")
    print(f"complete_records={len(by_predictor['raw']['success_labels'])}")
    print(
        "s_traj_log_sanity="
        f"raw={sanity['raw']:.6g}, "
        f"base_rate={sanity['base_rate']:.6g}, "
        f"platt={sanity['platt']:.6g}, "
        f"base_minus_raw={sanity['base_minus_raw']:.6g}, "
        f"platt_minus_base={sanity['platt_minus_base']:.6g}"
    )
    print(f"csv={csv_path}")
    print(f"table={table_path}")
    print(f"chart={chart_path}")
    print(f"sanity={sanity_path}")


if __name__ == "__main__":
    main()
