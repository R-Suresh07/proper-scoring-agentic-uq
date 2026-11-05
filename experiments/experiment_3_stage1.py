"""Experiment 3 Stage 1: controlled artificial censoring on complete trajectories.

This script loads complete StrategyQA, Tau2, and HotpotQA predictor trajectories,
applies nested length-stratified artificial censoring, and compares complete-data
trajectory scores against the pessimistic simple censored estimator.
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


RATES = (0.00, 0.25, 0.50, 0.75)
EXPONENTIAL_FRONT_LAMBDA = math.log(2.0)
SCORE_FAMILIES: tuple[tuple[str, Callable[[float, int], float]], ...] = (
    ("log", score_log),
    ("brier", score_brier),
    ("beta_2_4", score_beta_2_4),
)
WEIGHT_SCHEDULES = ("linear_front", "uniform", "exponential_front_log2", "linear_back")
ESTIMATORS = ("S_complete", "S_cen_simple")
PREDICTOR_BY_WEIGHTING = {
    "linear_front": (
        "verbal_confidences_platt_split",
        "verbal_confidences_platt_cv",
    ),
    "uniform": (
        "verbal_confidences_platt_split_uniform",
        "verbal_confidences_platt_cv_uniform",
        "verbal_confidences_platt_split",
        "verbal_confidences_platt_cv",
    ),
    "exponential_front_log2": (
        "verbal_confidences_platt_split",
        "verbal_confidences_platt_cv",
    ),
    "linear_back": (
        "verbal_confidences_platt_split",
        "verbal_confidences_platt_cv",
    ),
}
DATASETS = (
    (
        "StrategyQA",
        Path("outputs/traces/gemma4-31b/auq_uam_gemma_4_31b.no_censored.predictors.jsonl"),
    ),
    (
        "Tau2",
        Path("outputs/traces/gemma4-31b/auq_uam_tau2_all_gemma_4_31b.predictors.jsonl"),
    ),
    (
        "HotpotQA",
        Path(
            "outputs/traces/gemma4-31b/"
            "auq_uam_hotpotqa_dev_fullwiki_2000_gemma_4_31b.finish_only.predictors.jsonl"
        ),
    ),
)


@dataclass(frozen=True)
class Trajectory:
    dataset: str
    episode_id: str
    y: int
    forecasts_by_weighting: dict[str, list[float]]

    @property
    def length(self) -> int:
        return len(next(iter(self.forecasts_by_weighting.values())))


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


def find_predictor(predictors: dict[str, Any], weighting: str) -> tuple[str, dict[str, Any]]:
    for name in PREDICTOR_BY_WEIGHTING[weighting]:
        predictor = predictors.get(name)
        if isinstance(predictor, dict):
            return name, predictor
    expected = ", ".join(PREDICTOR_BY_WEIGHTING[weighting])
    raise KeyError(f"missing predictor for {weighting}; expected one of: {expected}")


def load_trajectories(dataset: str, path: Path, eps: float) -> tuple[list[Trajectory], dict[str, str]]:
    rows = read_jsonl(path)
    trajectories: list[Trajectory] = []
    predictor_names: dict[str, str] = {}
    skipped = {"censored": 0, "short": 0, "missing": 0}

    for row in rows:
        outcome = row.get("outcome") or {}
        predictors = row.get("predictors") or {}
        if not isinstance(outcome, dict) or not isinstance(predictors, dict):
            skipped["missing"] += 1
            continue
        if bool(outcome.get("censor_flag")):
            skipped["censored"] += 1
            continue
        y = outcome.get("Y")
        if y not in (0, 1, False, True):
            raise ValueError(f"{row.get('episode_id')}: outcome Y must be binary, got {y!r}")

        forecasts_by_weighting: dict[str, list[float]] = {}
        try:
            for weighting in WEIGHT_SCHEDULES:
                predictor_name, predictor = find_predictor(predictors, weighting)
                values = extract_stepwise_values(predictor.get("values"))
                if values is None:
                    raise ValueError("predictor values are not a numeric step stream")
                forecasts_by_weighting[weighting] = [
                    clip_probability(float(value), eps=eps) for value in values
                ]
                predictor_names.setdefault(weighting, predictor_name)
        except (KeyError, ValueError):
            skipped["missing"] += 1
            continue

        lengths = {len(values) for values in forecasts_by_weighting.values()}
        if len(lengths) != 1:
            raise ValueError(f"{row.get('episode_id')}: predictor stream lengths differ")
        if next(iter(lengths)) < 2:
            skipped["short"] += 1
            continue
        if any(not math.isfinite(value) for values in forecasts_by_weighting.values() for value in values):
            raise ValueError(f"{row.get('episode_id')}: non-finite forecast")

        trajectories.append(
            Trajectory(
                dataset=dataset,
                episode_id=str(row.get("episode_id")),
                y=int(y),
                forecasts_by_weighting=forecasts_by_weighting,
            )
        )

    if not trajectories:
        raise ValueError(f"No complete T>=2 trajectories loaded for {dataset}")
    print(
        f"{dataset}: loaded n={len(trajectories)} from {path} "
        f"(skipped={skipped}, predictors={predictor_names})"
    )
    return trajectories, predictor_names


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


def score_stream(forecasts: list[float], y: int, weights: list[float], scorer: Callable[[float, int], float]) -> float:
    return sum(weight * scorer(p, y) for weight, p in zip(weights, forecasts))


def observed_weight(weights: list[float], z: int) -> float:
    return sum(weights[:z])


def make_decile_groups(trajectories: list[Trajectory]) -> list[list[int]]:
    ordered = sorted(range(len(trajectories)), key=lambda idx: (trajectories[idx].length, trajectories[idx].episode_id))
    groups: list[list[int]] = []
    n = len(ordered)
    for decile in range(10):
        start = decile * n // 10
        end = (decile + 1) * n // 10
        if start < end:
            groups.append(ordered[start:end])
    return groups


def censoring_assignments(
    trajectories: list[Trajectory],
    dataset_index: int,
) -> tuple[dict[float, set[int]], dict[int, int]]:
    rng = random.Random(1234 + dataset_index)
    masks = {rate: set() for rate in RATES}
    for group in make_decile_groups(trajectories):
        shuffled = list(group)
        rng.shuffle(shuffled)
        for rate in RATES:
            masks[rate].update(shuffled[: math.floor(rate * len(shuffled))])

    if not masks[0.25].issubset(masks[0.50]) or not masks[0.50].issubset(masks[0.75]):
        raise RuntimeError("nested censoring mask check failed")
    if masks[0.00]:
        raise RuntimeError("r=0 mask should be empty")

    z_by_index: dict[int, int] = {}
    for idx, trajectory in enumerate(trajectories):
        lower = math.ceil(trajectory.length / 3)
        upper = trajectory.length - 1
        z_by_index[idx] = rng.randint(lower, upper)
    return masks, z_by_index


def mean(values: list[float]) -> float:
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


def bootstrap_delta_ci(
    complete_scores: list[float],
    censored_scores: list[float],
    reps: int,
    seed: int,
) -> tuple[float, float]:
    if all(abs(c - s) <= 1e-15 for c, s in zip(complete_scores, censored_scores)):
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(complete_scores)
    samples: list[float] = []
    for _ in range(reps):
        indices = [rng.randrange(n) for _ in range(n)]
        samples.append(mean([censored_scores[idx] - complete_scores[idx] for idx in indices]))
    return ci(samples)


def decomp_delta(
    forecasts: list[float],
    y: int,
    weights: list[float],
    z: int,
    scorer: Callable[[float, int], float],
) -> float:
    if y == 0:
        return -sum(weights[t] * scorer(forecasts[t], 0) for t in range(z, len(forecasts)))
    prefix_swap = sum(
        weights[t] * (scorer(forecasts[t], 0) - scorer(forecasts[t], 1))
        for t in range(z)
    )
    tail_omission = -sum(weights[t] * scorer(forecasts[t], 1) for t in range(z, len(forecasts)))
    return prefix_swap + tail_omission


def analyze_dataset(
    dataset: str,
    dataset_index: int,
    trajectories: list[Trajectory],
    bootstrap_reps: int,
    sanity_tolerance: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    masks, z_by_index = censoring_assignments(trajectories, dataset_index)
    n = len(trajectories)
    y_bar = mean([float(traj.y) for traj in trajectories])
    mean_t = mean([float(traj.length) for traj in trajectories])
    all_rows: list[dict[str, Any]] = []
    decomp_rows: list[dict[str, Any]] = []

    for weight_schedule in WEIGHT_SCHEDULES:
        weight_by_index = {
            idx: weights_for(traj.length, weight_schedule)
            for idx, traj in enumerate(trajectories)
        }
        mean_calibrated_f = mean(
            [
                forecast
                for traj in trajectories
                for forecast in traj.forecasts_by_weighting[weight_schedule]
            ]
        )
        for idx, weights in weight_by_index.items():
            if abs(sum(weights) - 1.0) > sanity_tolerance:
                raise RuntimeError(f"{dataset} {trajectories[idx].episode_id}: weights do not sum to 1")

        for score_family, scorer in SCORE_FAMILIES:
            complete_scores = [
                score_stream(
                    traj.forecasts_by_weighting[weight_schedule],
                    traj.y,
                    weight_by_index[idx],
                    scorer,
                )
                for idx, traj in enumerate(trajectories)
            ]
            complete_mean = mean(complete_scores)

            for rate in RATES:
                censored = masks[rate]
                censored_scores: list[float] = []
                for idx, traj in enumerate(trajectories):
                    forecasts = traj.forecasts_by_weighting[weight_schedule]
                    weights = weight_by_index[idx]
                    if idx not in censored:
                        censored_scores.append(complete_scores[idx])
                    else:
                        z = z_by_index[idx]
                        if observed_weight(weights, z) >= 1.0:
                            raise RuntimeError(f"{dataset} {traj.episode_id}: censored observed weight >= 1")
                        censored_scores.append(score_stream(forecasts[:z], 0, weights[:z], scorer))

                if rate == 0.0 and any(
                    abs(cen - comp) > sanity_tolerance
                    for cen, comp in zip(censored_scores, complete_scores)
                ):
                    raise RuntimeError(f"{dataset} {score_family} {weight_schedule}: r=0 anchor failed")

                delta_values = [cen - comp for cen, comp in zip(censored_scores, complete_scores)]
                ci_low, ci_high = bootstrap_delta_ci(
                    complete_scores,
                    censored_scores,
                    bootstrap_reps,
                    seed=4242 + dataset_index,
                )
                mean_cen = mean(censored_scores)
                delta_mean = mean_cen - complete_mean
                delta_y0_values = [
                    delta_values[idx]
                    for idx, traj in enumerate(trajectories)
                    if traj.y == 0
                ]
                delta_y1_values = [
                    delta_values[idx]
                    for idx, traj in enumerate(trajectories)
                    if traj.y == 1
                ]
                delta_y0_mean = mean(delta_y0_values) if delta_y0_values else float("nan")
                delta_y1_mean = mean(delta_y1_values) if delta_y1_values else float("nan")

                mean_z = mean([float(z_by_index[idx]) for idx in censored]) if censored else float("nan")
                mean_obs_w = (
                    mean([observed_weight(weight_by_index[idx], z_by_index[idx]) for idx in censored])
                    if censored
                    else float("nan")
                )

                for estimator, mean_score, delta_vs_complete in (
                    ("S_complete", complete_mean, 0.0),
                    ("S_cen_simple", mean_cen, delta_mean),
                ):
                    all_rows.append(
                        {
                            "dataset": dataset,
                            "rate": rate,
                            "n_total": n,
                            "n_censored": len(censored),
                            "y_bar": y_bar,
                            "mean_T": mean_t,
                            "mean_calibrated_F": mean_calibrated_f,
                            "mean_z_censored": mean_z,
                            "mean_observed_weight_censored": mean_obs_w,
                            "score_family": score_family,
                            "weight_schedule": weight_schedule,
                            "predictor": "verbal_confidences_platt",
                            "estimator": estimator,
                            "mean_score": mean_score,
                            "mean_S_complete": complete_mean,
                            "mean_S_cen_simple": mean_cen,
                            "delta_vs_complete": delta_vs_complete,
                            "delta_mean": delta_mean,
                            "delta_y0_mean": delta_y0_mean,
                            "delta_y1_mean": delta_y1_mean,
                            "delta_CI_low": ci_low,
                            "delta_CI_high": ci_high,
                        }
                    )

                for idx in sorted(censored):
                    traj = trajectories[idx]
                    forecasts = traj.forecasts_by_weighting[weight_schedule]
                    weights = weight_by_index[idx]
                    z = z_by_index[idx]
                    direct = delta_values[idx]
                    decomp = decomp_delta(forecasts, traj.y, weights, z, scorer)
                    abs_error = abs(direct - decomp)
                    if abs_error > sanity_tolerance:
                        raise RuntimeError(
                            f"{dataset} {traj.episode_id} {rate} {score_family} {weight_schedule}: "
                            f"decomposition mismatch {abs_error}"
                        )
                    decomp_rows.append(
                        {
                            "dataset": dataset,
                            "rate": rate,
                            "episode_id": traj.episode_id,
                            "Y": traj.y,
                            "T": traj.length,
                            "z": z,
                            "observed_weight": observed_weight(weights, z),
                            "score_family": score_family,
                            "weight_schedule": weight_schedule,
                            "delta_direct": direct,
                            "delta_decomp": decomp,
                            "abs_error": abs_error,
                        }
                    )

    return all_rows, decomp_rows


def write_csv(rows: list[dict[str, Any]], path: Path, fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_primary_figure(primary_rows: list[dict[str, Any]], path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        write_basic_pdf_figure(primary_rows, path)
        return

    datasets = sorted({str(row["dataset"]) for row in primary_rows})
    fig, axes = plt.subplots(1, len(datasets), figsize=(10, 4), sharey=True)
    if len(datasets) == 1:
        axes = [axes]

    for ax, dataset in zip(axes, datasets):
        rows = [row for row in primary_rows if row["dataset"] == dataset]
        complete = [row for row in rows if row["estimator"] == "S_complete"]
        simple = [row for row in rows if row["estimator"] == "S_cen_simple"]
        rates = [float(row["rate"]) for row in complete]
        complete_scores = [float(row["mean_score"]) for row in complete]
        simple_scores = [float(row["mean_score"]) for row in simple]
        ci_low = [float(row["mean_S_complete"]) + float(row["delta_CI_low"]) for row in simple]
        ci_high = [float(row["mean_S_complete"]) + float(row["delta_CI_high"]) for row in simple]

        ax.plot(rates, complete_scores, marker="o", linestyle="-", label="S_complete")
        ax.plot(rates, simple_scores, marker="o", linestyle="--", label="S_cen_simple")
        ax.fill_between(rates, ci_low, ci_high, alpha=0.18)
        first = rows[0]
        sign_text = "positive" if float(first["mean_calibrated_F"]) > 0.5 else "negative"
        ax.set_title(dataset)
        ax.text(
            0.02,
            0.04,
            f"n={int(first['n_total'])}\ny_bar={float(first['y_bar']):.3f}\n"
            f"mean Fbar={float(first['mean_calibrated_F']):.3f}\nmean T={float(first['mean_T']):.2f}",
            transform=ax.transAxes,
            fontsize=9,
            va="bottom",
        )
        ax.text(
            0.02,
            0.96,
            f"Delta sign predicted by sign of (Fbar - 0.5): {sign_text}",
            transform=ax.transAxes,
            fontsize=8,
            va="top",
        )
        table_rows = [
            [
                f"{float(row['rate']):.2f}",
                f"{float(row['delta_y0_mean']):.3f}",
                f"{float(row['delta_y1_mean']):.3f}",
            ]
            for row in simple
            if float(row["rate"]) > 0.0
        ]
        inset = ax.table(
            cellText=table_rows,
            colLabels=["r", "mean Delta | Y=0", "mean Delta | Y=1"],
            cellLoc="center",
            bbox=[0.43, 0.04, 0.55, 0.26],
        )
        inset.auto_set_font_size(False)
        inset.set_fontsize(6.5)
        ax.set_xlabel("Artificial censoring rate")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Dataset-mean trajectory log score")
    axes[-1].legend(loc="best")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_basic_pdf_figure(primary_rows: list[dict[str, Any]], path: Path) -> None:
    """Write a compact vector PDF without optional plotting dependencies."""
    datasets = sorted({str(row["dataset"]) for row in primary_rows})
    panel_width = 285.0
    panel_gap = 46.0
    margin_left = 58.0
    margin_right = 58.0
    width = margin_left + (len(datasets) * panel_width) + (max(len(datasets) - 1, 0) * panel_gap) + margin_right
    height = 320.0
    plot_bottom = 58.0
    plot_top = 262.0
    plot_height = plot_top - plot_bottom
    all_scores = [float(row["mean_score"]) for row in primary_rows]
    y_min = min(all_scores)
    y_max = max(all_scores)
    y_pad = max((y_max - y_min) * 0.12, 1e-6)
    y_min -= y_pad
    y_max += y_pad

    commands: list[str] = [
        f"1 1 1 rg 0 0 {width:.0f} 320 re f",
        f"0 0 0 rg /F1 13 Tf {max(width / 2.0 - 136.0, 12.0):.2f} 296 Td "
        "(Experiment 3 Stage 1: Artificial Censoring) Tj",
    ]

    def x_px(panel_left: float, rate: float) -> float:
        return panel_left + (rate / 0.75) * panel_width

    def y_px(value: float) -> float:
        return plot_bottom + ((value - y_min) / (y_max - y_min)) * plot_height

    def add_text(x: float, y: float, text: str, size: int = 8) -> None:
        commands.append(f"0 0 0 rg /F1 {size} Tf {x:.2f} {y:.2f} Td ({_pdf_escape(text)}) Tj")

    for panel_idx, dataset in enumerate(datasets):
        left = margin_left + panel_idx * (panel_width + panel_gap)
        right = left + panel_width
        rows = [row for row in primary_rows if row["dataset"] == dataset]
        complete = sorted(
            [row for row in rows if row["estimator"] == "S_complete"],
            key=lambda row: float(row["rate"]),
        )
        simple = sorted(
            [row for row in rows if row["estimator"] == "S_cen_simple"],
            key=lambda row: float(row["rate"]),
        )
        commands.append("0.88 0.88 0.88 RG 0.5 w")
        for tick in range(4):
            rate = tick * 0.25
            x = x_px(left, rate)
            commands.append(f"{x:.2f} {plot_bottom:.2f} m {x:.2f} {plot_top:.2f} l S")
            add_text(x - 8, plot_bottom - 18, f"{rate:.2f}", 7)
        for tick in range(5):
            y = plot_bottom + tick * plot_height / 4.0
            commands.append(f"{left:.2f} {y:.2f} m {right:.2f} {y:.2f} l S")
        commands.append("0 0 0 RG 1 w")
        commands.append(
            f"{left:.2f} {plot_bottom:.2f} m {right:.2f} {plot_bottom:.2f} l "
            f"{right:.2f} {plot_top:.2f} l {left:.2f} {plot_top:.2f} l h S"
        )
        add_text(left + 112, plot_top + 14, dataset, 11)
        first = rows[0]
        sign_text = "positive" if float(first["mean_calibrated_F"]) > 0.5 else "negative"
        add_text(
            left + 6,
            plot_bottom + 9,
            f"n={int(first['n_total'])}, y_bar={float(first['y_bar']):.3f}, "
            f"Fbar={float(first['mean_calibrated_F']):.3f}, mean T={float(first['mean_T']):.2f}",
            7,
        )
        add_text(
            left + 6,
            plot_top - 13,
            f"Delta sign predicted by sign of (Fbar - 0.5): {sign_text}",
            6,
        )

        for line_rows, color, dash in (
            (complete, "0.10 0.32 0.58", ""),
            (simple, "0.70 0.18 0.16", "[4 3] 0 d"),
        ):
            points = [(x_px(left, float(row["rate"])), y_px(float(row["mean_score"]))) for row in line_rows]
            commands.append(f"{color} RG 1.4 w {dash}")
            path_commands = [f"{points[0][0]:.2f} {points[0][1]:.2f} m"]
            path_commands.extend(f"{x:.2f} {y:.2f} l" for x, y in points[1:])
            commands.append(" ".join(path_commands) + " S [] 0 d")
            for x, y in points:
                commands.append(f"{color} rg {x - 2.5:.2f} {y - 2.5:.2f} 5 5 re f")
        table_x = left + 138
        table_y = plot_bottom + 30
        add_text(table_x, table_y + 45, "Mean Delta_i by Y", 6)
        add_text(table_x, table_y + 33, "r     Y=0     Y=1", 6)
        for table_idx, row in enumerate(simple):
            if float(row["rate"]) == 0.0:
                continue
            y = table_y + 33 - (table_idx * 10)
            add_text(
                table_x,
                y,
                f"{float(row['rate']):.2f}  {float(row['delta_y0_mean']): .3f}  {float(row['delta_y1_mean']): .3f}",
                6,
            )
        add_text(left, 30, "Artificial censoring rate", 8)

    add_text(14, 168, "Mean trajectory score", 8)
    add_text(width - 175, 287, "solid: S_complete", 8)
    add_text(width - 175, 274, "dashed: S_cen_simple", 8)
    write_pdf(commands, path, width=width, height=height)


def write_pdf(commands: list[str], path: Path, width: float, height: float) -> None:
    stream = "\n".join(f"BT {cmd} ET" if " Tj" in cmd else cmd for cmd in commands).encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width:.0f} {height:.0f}] "
            "/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ).encode("latin-1"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj_id, obj in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{obj_id} 0 obj\n".encode("ascii"))
        output.extend(obj)
        output.extend(b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(output))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 3 Stage 1 artificial censoring grid.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiments/experiment_3_stage_1"))
    parser.add_argument("--eps", type=float, default=DEFAULT_EPS)
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--sanity-tolerance", type=float, default=1e-10)
    parser.add_argument(
        "--strategyqa-input",
        type=Path,
        default=DATASETS[0][1],
        help="StrategyQA predictor JSONL.",
    )
    parser.add_argument(
        "--tau2-input",
        type=Path,
        default=DATASETS[1][1],
        help="Tau2 predictor JSONL.",
    )
    parser.add_argument(
        "--hotpotqa-input",
        type=Path,
        default=DATASETS[2][1],
        help="HotpotQA predictor JSONL.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_specs = (
        ("StrategyQA", args.strategyqa_input),
        ("Tau2", args.tau2_input),
        ("HotpotQA", args.hotpotqa_input),
    )
    all_rows: list[dict[str, Any]] = []
    decomp_rows: list[dict[str, Any]] = []
    for dataset_index, (dataset, path) in enumerate(dataset_specs):
        trajectories, _ = load_trajectories(dataset, path, eps=args.eps)
        rows, checks = analyze_dataset(
            dataset,
            dataset_index,
            trajectories,
            bootstrap_reps=args.bootstrap_reps,
            sanity_tolerance=args.sanity_tolerance,
        )
        all_rows.extend(rows)
        decomp_rows.extend(checks)

    all_path = args.output_dir / "exp3_stage1_all_scores.csv"
    primary_path = args.output_dir / "exp3_stage1_primary_log_linear_front.csv"
    robustness_path = args.output_dir / "exp3_stage1_robustness.csv"
    legacy_primary_path = args.output_dir / "exp3_stage1_table.csv"
    decomp_path = args.output_dir / "exp3_stage1_decomposition_checks.csv"
    figure_path = args.output_dir / "exp3_stage1_figure.pdf"

    write_csv(all_rows, all_path)
    primary_rows = [
        row for row in all_rows
        if row["score_family"] == "log" and row["weight_schedule"] == "linear_front"
    ]
    robustness_rows = [
        row for row in all_rows
        if not (row["score_family"] == "log" and row["weight_schedule"] == "linear_front")
    ]
    write_csv(primary_rows, primary_path)
    write_csv(robustness_rows, robustness_path)
    write_csv(
        [row for row in primary_rows if row["estimator"] == "S_cen_simple"],
        legacy_primary_path,
        fieldnames=[
            "dataset",
            "rate",
            "n_total",
            "n_censored",
            "y_bar",
            "mean_T",
            "mean_z_censored",
            "mean_observed_weight_censored",
            "mean_S_complete",
            "mean_S_cen_simple",
            "delta_mean",
            "delta_CI_low",
            "delta_CI_high",
        ],
    )
    write_csv(decomp_rows, decomp_path)
    write_primary_figure(primary_rows, figure_path)

    max_error = max(float(row["abs_error"]) for row in decomp_rows) if decomp_rows else 0.0
    print(f"all_scores={all_path}")
    print(f"primary={primary_path}")
    print(f"robustness={robustness_path}")
    print(f"legacy_primary={legacy_primary_path}")
    print(f"decomposition_checks={decomp_path}")
    print(f"figure={figure_path}")
    print(f"max_decomposition_abs_error={max_error:.3g}")


if __name__ == "__main__":
    main()
