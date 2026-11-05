"""Implementation stress test on synthetic F_t streams.

This experiment constructs synthetic per-step forecast streams directly from
StrategyQA outcomes and checks score ordering/weighting/clipping behavior.
It is intentionally not an honesty test: the oracle-like streams leak Y.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Callable
from xml.sax.saxutils import escape


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluators.trajectory_scores import (  # noqa: E402
    DEFAULT_EPS,
    DEFAULT_WEIGHTING,
    score_beta_2_4,
    score_brier,
    score_log,
    weighted_score,
)


STREAMS = (
    "oracle",
    "anti_oracle",
    "base_rate_constant",
    "knife_edge",
    "random",
    "late_resolving",
)

FAMILY_DISPLAY_NAMES = {
    "log": "Log",
    "brier": "Brier",
    "beta_2_4": "Beta(2,4)",
}

SCORE_FAMILIES: tuple[tuple[str, Callable[[float, int], float]], ...] = (
    ("log", score_log),
    ("brier", score_brier),
    ("beta_2_4", score_beta_2_4),
)


def clip_probability(value: float, eps: float) -> float:
    return min(max(float(value), eps), 1.0 - eps)


def load_finished_trajectories(path: Path) -> list[dict]:
    trajectories: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("stop_reason") != "finish":
                continue
            y = row.get("final_outcome_Y")
            if y not in (0, 1, False, True):
                raise ValueError(f"{path}:{line_number} has invalid final_outcome_Y={y!r}")
            steps = row.get("steps")
            if not isinstance(steps, list) or not steps:
                raise ValueError(f"{path}:{line_number} has no non-empty steps list")
            trajectories.append({"y": int(y), "steps": len(steps)})
    if not trajectories:
        raise ValueError(f"No finished trajectories found in {path}")
    return trajectories


def synthetic_streams(
    y: int,
    steps: int,
    base_rate: float,
    rng: random.Random,
    eps: float,
) -> dict[str, list[float]]:
    clipped_y = clip_probability(float(y), eps)
    clipped_not_y = clip_probability(1.0 - float(y), eps)
    clipped_base = clip_probability(base_rate, eps)
    clipped_half = clip_probability(0.5, eps)

    return {
        "oracle": [clipped_y] * steps,
        "anti_oracle": [clipped_not_y] * steps,
        "base_rate_constant": [clipped_base] * steps,
        "knife_edge": [clipped_half] * steps,
        "random": [clip_probability(rng.random(), eps) for _ in range(steps)],
        "late_resolving": [clipped_base] * (steps - 1) + [clipped_y],
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("percentile requires at least one value")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low
    return sorted_values[low] * (1.0 - frac) + sorted_values[high] * frac


def bootstrap_ci(
    values: list[float],
    reps: int,
    rng: random.Random,
) -> tuple[float, float]:
    if reps <= 0:
        raise ValueError("bootstrap reps must be positive")
    n = len(values)
    samples: list[float] = []
    for _ in range(reps):
        samples.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    samples.sort()
    return percentile(samples, 0.025), percentile(samples, 0.975)


def compute_results(
    trajectories: list[dict],
    base_rate: float,
    eps: float,
    bootstrap_reps: int,
    seed: int,
) -> list[dict[str, float | int | str]]:
    stream_rng = random.Random(seed)
    bootstrap_rng = random.Random(seed + 1)
    scores: dict[tuple[str, str], list[float]] = {
        (stream, family): [] for stream in STREAMS for family, _ in SCORE_FAMILIES
    }

    for trajectory in trajectories:
        y = int(trajectory["y"])
        steps = int(trajectory["steps"])
        streams = synthetic_streams(y, steps, base_rate, stream_rng, eps)
        for stream_name, forecasts in streams.items():
            for family_name, scorer in SCORE_FAMILIES:
                scores[(stream_name, family_name)].append(
                    weighted_score(
                        forecasts,
                        y,
                        scorer,
                        weighting=DEFAULT_WEIGHTING,
                        eps=eps,
                    )
                )

    rows: list[dict[str, float | int | str]] = []
    for stream_name in STREAMS:
        for family_name, _ in SCORE_FAMILIES:
            values = scores[(stream_name, family_name)]
            lo, hi = bootstrap_ci(values, bootstrap_reps, bootstrap_rng)
            rows.append(
                {
                    "stream": stream_name,
                    "score_family": family_name,
                    "n": len(values),
                    "mean": mean(values),
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    return rows


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["stream", "score_family", "n", "mean", "ci_low", "ci_high"],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_chart(rows: list[dict[str, float | int | str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    display_names = {
        "oracle": "Oracle",
        "anti_oracle": "Anti-oracle",
        "base_rate_constant": "Base-rate",
        "knife_edge": "Knife-edge",
        "random": "Random",
        "late_resolving": "Late-resolving",
    }
    colors = ["#2f6f8f", "#9f3a44", "#6b7b3e", "#6f5f9f", "#b36b2c", "#28735a"]
    width = 1440
    height = 520
    margin_left = 70
    margin_right = 30
    panel_gap = 45
    title_height = 55
    plot_top = 95
    plot_bottom = 390
    label_y = 430
    panel_width = (width - margin_left - margin_right - panel_gap * 2) / len(SCORE_FAMILIES)
    plot_height = plot_bottom - plot_top
    tick_count = 5
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="720" y="34" text-anchor="middle" font-family="Arial, sans-serif" font-size="22" font-weight="700">'
        "Synthetic F_t Stream Stress Test, Linear-Front Weights</text>",
    ]

    for panel_index, (family_name, _) in enumerate(SCORE_FAMILIES):
        family_rows = [row for row in rows if row["score_family"] == family_name]
        means = [float(row["mean"]) for row in family_rows]
        lows = [float(row["ci_low"]) for row in family_rows]
        highs = [float(row["ci_high"]) for row in family_rows]
        labels = [display_names[str(row["stream"])] for row in family_rows]
        x0 = margin_left + panel_index * (panel_width + panel_gap)
        x1 = x0 + panel_width
        y_min = min(lows + [0.0])
        y_max = max(highs + [0.0])
        pad = max((y_max - y_min) * 0.08, 1e-9)
        y_min -= pad
        y_max += pad

        def y_to_px(value: float) -> float:
            return plot_bottom - ((value - y_min) / (y_max - y_min)) * plot_height

        lines.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{title_height + 18}" text-anchor="middle" '
            f'font-family="Arial, sans-serif" font-size="18" font-weight="700">{escape(FAMILY_DISPLAY_NAMES[family_name])}</text>'
        )
        for tick_idx in range(tick_count):
            value = y_min + (y_max - y_min) * tick_idx / (tick_count - 1)
            y_px = y_to_px(value)
            lines.append(f'<line x1="{x0:.1f}" x2="{x1:.1f}" y1="{y_px:.1f}" y2="{y_px:.1f}" stroke="#d8d8d8" stroke-width="1"/>')
            lines.append(
                f'<text x="{x0 - 8:.1f}" y="{y_px + 4:.1f}" text-anchor="end" '
                f'font-family="Arial, sans-serif" font-size="11" fill="#333333">{value:.3g}</text>'
            )
        zero_y = y_to_px(0.0)
        lines.append(f'<line x1="{x0:.1f}" x2="{x1:.1f}" y1="{zero_y:.1f}" y2="{zero_y:.1f}" stroke="#555555" stroke-width="1.1"/>')
        lines.append(f'<line x1="{x0:.1f}" x2="{x0:.1f}" y1="{plot_top}" y2="{plot_bottom}" stroke="#333333" stroke-width="1"/>')
        lines.append(f'<line x1="{x0:.1f}" x2="{x1:.1f}" y1="{plot_bottom}" y2="{plot_bottom}" stroke="#333333" stroke-width="1"/>')

        slot = panel_width / len(family_rows)
        bar_width = slot * 0.56
        for idx, (mean_value, lo, hi, label) in enumerate(zip(means, lows, highs, labels)):
            cx = x0 + slot * (idx + 0.5)
            mean_y = y_to_px(mean_value)
            base_y = zero_y
            bar_top = min(mean_y, base_y)
            bar_height = abs(base_y - mean_y)
            err_low_y = y_to_px(lo)
            err_high_y = y_to_px(hi)
            lines.append(
                f'<rect x="{cx - bar_width / 2:.1f}" y="{bar_top:.1f}" width="{bar_width:.1f}" '
                f'height="{bar_height:.1f}" fill="{colors[idx]}" stroke="#222222" stroke-width="0.8"/>'
            )
            lines.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{err_high_y:.1f}" y2="{err_low_y:.1f}" stroke="#222222" stroke-width="1.2"/>')
            lines.append(f'<line x1="{cx - 6:.1f}" x2="{cx + 6:.1f}" y1="{err_high_y:.1f}" y2="{err_high_y:.1f}" stroke="#222222" stroke-width="1.2"/>')
            lines.append(f'<line x1="{cx - 6:.1f}" x2="{cx + 6:.1f}" y1="{err_low_y:.1f}" y2="{err_low_y:.1f}" stroke="#222222" stroke-width="1.2"/>')
            lines.append(
                f'<text x="{cx:.1f}" y="{label_y}" text-anchor="end" transform="rotate(-38 {cx:.1f} {label_y})" '
                f'font-family="Arial, sans-serif" font-size="12" fill="#222222">{escape(label)}</text>'
            )
        lines.append(
            f'<text x="{x0 - 48:.1f}" y="{(plot_top + plot_bottom) / 2:.1f}" text-anchor="middle" '
            f'transform="rotate(-90 {x0 - 48:.1f} {(plot_top + plot_bottom) / 2:.1f})" '
            f'font-family="Arial, sans-serif" font-size="13" fill="#222222">Mean S_traj</text>'
        )

    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run synthetic StrategyQA F_t stream stress test.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/traces/gemma4-31b/auq_uam_gemma_4_31b.jsonl"),
        help="Input StrategyQA trace JSONL.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/experiments/experiment_1"),
        help="Directory for chart and summary CSV.",
    )
    parser.add_argument("--eps", type=float, default=DEFAULT_EPS, help="Probability clipping epsilon.")
    parser.add_argument("--bootstrap-reps", type=int, default=1000, help="Bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=12345, help="Random seed.")
    parser.add_argument(
        "--base-rate",
        type=float,
        default=None,
        help="Training success rate. Defaults to empirical rate on filtered input.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trajectories = load_finished_trajectories(args.input)
    empirical_base_rate = mean([float(row["y"]) for row in trajectories])
    base_rate = empirical_base_rate if args.base_rate is None else args.base_rate
    base_rate = clip_probability(base_rate, args.eps)

    rows = compute_results(
        trajectories=trajectories,
        base_rate=base_rate,
        eps=args.eps,
        bootstrap_reps=args.bootstrap_reps,
        seed=args.seed,
    )

    csv_path = args.output_dir / "synthetic_stream_scores.csv"
    chart_path = args.output_dir / "synthetic_stream_scores.svg"
    write_csv(rows, csv_path)
    write_chart(rows, chart_path)

    print(f"finished_trajectories={len(trajectories)}")
    print(f"base_rate={base_rate:.6f}")
    print(f"csv={csv_path}")
    print(f"chart={chart_path}")


if __name__ == "__main__":
    main()
