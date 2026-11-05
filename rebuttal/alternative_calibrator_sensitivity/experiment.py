"""Alternative-calibrator sensitivity for the Tau2 calibration-gap result."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluators.trajectory_scores import (  # noqa: E402
    DEFAULT_EPS,
    clip_probability,
    extract_stepwise_values,
    roc_auc_score,
    score_log,
    trajectory_weights,
    weighted_score,
)
from rebuttal.alternative_calibrator_sensitivity.calibrators import (  # noqa: E402
    Calibrator,
    make_calibrator,
)


CALIBRATORS = ("platt", "isotonic", "beta")
METRICS = ("auroc", "tps_log")


@dataclass(frozen=True)
class Episode:
    episode_id: str
    group_id: str
    y: int
    raw: tuple[float, ...]
    source_row: dict[str, Any]


def read_episodes(
    path: Path,
    predictor_name: str,
    group_field: str,
    group_map: dict[str, str] | None,
) -> list[Episode]:
    episodes: list[Episode] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            outcome = row.get("outcome") or {}
            if bool(outcome.get("censor_flag")):
                continue
            y = outcome.get("Y")
            if y not in (0, 1, False, True):
                raise ValueError(f"{path}:{line_number}: invalid outcome Y={y!r}")
            episode_id = str(row.get("episode_id") or "")
            if not episode_id:
                raise ValueError(f"{path}:{line_number}: missing episode_id")
            predictor = (row.get("predictors") or {}).get(predictor_name)
            if not isinstance(predictor, dict):
                continue
            values = extract_stepwise_values(predictor.get("values"))
            if not values:
                continue
            if group_map is not None:
                try:
                    group_id = group_map[episode_id]
                except KeyError as exc:
                    raise ValueError(
                        f"group map has no entry for episode {episode_id}"
                    ) from exc
            else:
                raw_group = row.get(group_field)
                if raw_group is None:
                    raise ValueError(
                        f"{path}:{line_number}: missing group field {group_field!r}"
                    )
                group_id = str(raw_group)
            episodes.append(
                Episode(
                    episode_id=episode_id,
                    group_id=group_id,
                    y=int(y),
                    raw=tuple(float(value) for value in values),
                    source_row=row,
                )
            )
    if not episodes:
        raise ValueError(f"no eligible complete episodes found in {path}")
    if len({episode.episode_id for episode in episodes}) != len(episodes):
        raise ValueError("episode_id must be unique")
    if len({episode.y for episode in episodes}) < 2:
        raise ValueError("both outcome classes are required")
    return episodes


def read_group_map(path: Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"episode_id", "group_id"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("group map CSV needs episode_id and group_id columns")
        for row in reader:
            mapping[str(row["episode_id"])] = str(row["group_id"])
    return mapping


def make_two_group_folds(episodes: Sequence[Episode]) -> dict[str, int]:
    """Assign every group to one of two deterministic, approximately balanced folds."""
    groups: dict[str, list[Episode]] = defaultdict(list)
    for episode in episodes:
        groups[episode.group_id].append(episode)
    if len(groups) < 4:
        raise ValueError("at least four groups are required for two-fold cross-fitting")

    # This exactly matches the submitted pipeline when each group is one episode.
    if all(len(rows) == 1 for rows in groups.values()):
        assignment: dict[str, int] = {}
        for label in (0, 1):
            ids = sorted(
                group_id
                for group_id, rows in groups.items()
                if rows[0].y == label
            )
            if len(ids) < 2:
                raise ValueError("each class needs at least two groups")
            for index, group_id in enumerate(ids):
                assignment[group_id] = index % 2
        return assignment

    summaries = []
    for group_id, rows in groups.items():
        positives = sum(row.y for row in rows)
        summaries.append((group_id, len(rows), positives, len(rows) - positives))
    summaries.sort(
        key=lambda item: (
            -item[1],
            -abs(item[2] - item[3]),
            item[0],
        )
    )
    counts = [
        {"episodes": 0, "positive": 0, "negative": 0, "groups": 0},
        {"episodes": 0, "positive": 0, "negative": 0, "groups": 0},
    ]
    assignment = {}
    for group_id, size, positive, negative in summaries:
        candidates = []
        for fold in (0, 1):
            projected = counts[fold]
            candidates.append(
                (
                    projected["episodes"],
                    projected["positive"] if positive else projected["negative"],
                    projected["groups"],
                    fold,
                )
            )
        fold = min(candidates)[-1]
        assignment[group_id] = fold
        counts[fold]["episodes"] += size
        counts[fold]["positive"] += positive
        counts[fold]["negative"] += negative
        counts[fold]["groups"] += 1

    for heldout_fold in (0, 1):
        train_labels = {
            episode.y
            for episode in episodes
            if assignment[episode.group_id] != heldout_fold
        }
        if train_labels != {0, 1}:
            raise ValueError(
                "grouped folds do not leave both labels in every training half"
            )
    return assignment


def step_weighted_training_rows(
    episodes: Sequence[Episode],
) -> tuple[list[float], list[int], list[float]]:
    probabilities: list[float] = []
    labels: list[int] = []
    weights: list[float] = []
    for episode in episodes:
        episode_weights = trajectory_weights(
            len(episode.raw),
            weighting="linear_front",
        )
        probabilities.extend(episode.raw)
        labels.extend([episode.y] * len(episode.raw))
        weights.extend(episode_weights)
    return probabilities, labels, weights


def cross_fit(
    episodes: Sequence[Episode],
    fold_by_group: dict[str, int],
) -> tuple[dict[str, dict[str, tuple[float, ...]]], dict[str, Any]]:
    predictions: dict[str, dict[str, tuple[float, ...]]] = {
        name: {} for name in CALIBRATORS
    }
    diagnostics: dict[str, Any] = {}
    for calibrator_name in CALIBRATORS:
        diagnostics[calibrator_name] = []
        for heldout_fold in (0, 1):
            training = [
                episode
                for episode in episodes
                if fold_by_group[episode.group_id] != heldout_fold
            ]
            heldout = [
                episode
                for episode in episodes
                if fold_by_group[episode.group_id] == heldout_fold
            ]
            train_p, train_y, train_w = step_weighted_training_rows(training)
            calibrator: Calibrator = make_calibrator(calibrator_name)
            calibrator.fit(train_p, train_y, train_w)
            heldout_values: list[float] = []
            for episode in heldout:
                values = tuple(calibrator.predict(value) for value in episode.raw)
                predictions[calibrator_name][episode.episode_id] = values
                heldout_values.extend(values)
            diagnostics[calibrator_name].append(
                {
                    "heldout_fold": heldout_fold,
                    "n_train_episodes": len(training),
                    "n_heldout_episodes": len(heldout),
                    "n_train_groups": len(
                        {episode.group_id for episode in training}
                    ),
                    "n_heldout_groups": len(
                        {episode.group_id for episode in heldout}
                    ),
                    "train_success_rate": sum(ep.y for ep in training)
                    / len(training),
                    "heldout_success_rate": sum(ep.y for ep in heldout)
                    / len(heldout),
                    "min_heldout_probability": min(heldout_values),
                    "max_heldout_probability": max(heldout_values),
                    **calibrator.diagnostics(),
                }
            )
    expected = {episode.episode_id for episode in episodes}
    for name, by_episode in predictions.items():
        if set(by_episode) != expected:
            raise RuntimeError(f"{name} did not produce every held-out prediction")
    return predictions, diagnostics


def trajectory_scalar(values: Sequence[float]) -> float:
    from evaluators.trajectory_scores import trajectory_mean_confidence
    return trajectory_mean_confidence(values, eps=DEFAULT_EPS)


def metric_value(
    episodes: Sequence[Episode],
    streams: dict[str, tuple[float, ...]],
    metric: str,
    indices: Sequence[int] | None = None,
) -> float:
    selected = (
        [episodes[index] for index in indices]
        if indices is not None
        else list(episodes)
    )
    if metric == "auroc":
        failure_labels = [1 - episode.y for episode in selected]
        risks = [
            1.0 - trajectory_scalar(streams[episode.episode_id])
            for episode in selected
        ]
        result = roc_auc_score(failure_labels, risks)
        if result is None:
            raise ValueError("AUROC requires both classes")
        return float(result)
    if metric == "tps_log":
        scores = [
            weighted_score(
                streams[episode.episode_id],
                episode.y,
                score_log,
                weighting="linear_front",
                eps=DEFAULT_EPS,
            )
            for episode in selected
        ]
        return sum(scores) / len(scores)
    raise ValueError(f"unknown metric: {metric}")


def grouped_bootstrap_indices(
    episodes: Sequence[Episode],
    rng: random.Random,
) -> list[int]:
    indices_by_group: dict[str, list[int]] = defaultdict(list)
    for index, episode in enumerate(episodes):
        indices_by_group[episode.group_id].append(index)
    homogeneous = all(
        len({episodes[index].y for index in indices}) == 1
        for indices in indices_by_group.values()
    )
    if homogeneous:
        groups_by_label = {
            label: [
                group_id
                for group_id, indices in indices_by_group.items()
                if episodes[indices[0]].y == label
            ]
            for label in (0, 1)
        }
        sampled_groups = [
            rng.choice(groups_by_label[label])
            for label in (0, 1)
            for _ in groups_by_label[label]
        ]
    else:
        group_ids = sorted(indices_by_group)
        sampled_groups = [rng.choice(group_ids) for _ in group_ids]
    return [
        index
        for group_id in sampled_groups
        for index in indices_by_group[group_id]
    ]


def percentile(sorted_values: Sequence[float], quantile: float) -> float:
    position = quantile * (len(sorted_values) - 1)
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    fraction = position - low
    return (
        sorted_values[low] * (1.0 - fraction)
        + sorted_values[high] * fraction
    )


def summarize(
    episodes: Sequence[Episode],
    predictions: dict[str, dict[str, tuple[float, ...]]],
    bootstrap_reps: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_streams = {episode.episode_id: episode.raw for episode in episodes}
    streams_by_name = {"raw": raw_streams, **predictions}
    estimates: list[dict[str, Any]] = []
    deltas: list[dict[str, Any]] = []
    rng = random.Random(seed)

    point_values: dict[tuple[str, str], float] = {}
    for name, streams in streams_by_name.items():
        for metric in METRICS:
            value = metric_value(episodes, streams, metric)
            point_values[(name, metric)] = value
            estimates.append(
                {
                    "calibrator": name,
                    "metric": metric,
                    "n_episodes": len(episodes),
                    "n_groups": len({episode.group_id for episode in episodes}),
                    "value": value,
                }
            )

    bootstrap_indices = [
        grouped_bootstrap_indices(episodes, rng)
        for _ in range(bootstrap_reps)
    ]
    for calibrator_name in CALIBRATORS:
        for metric in METRICS:
            boot_deltas: list[float] = []
            for indices in bootstrap_indices:
                try:
                    raw_value = metric_value(
                        episodes,
                        raw_streams,
                        metric,
                        indices,
                    )
                    calibrated_value = metric_value(
                        episodes,
                        predictions[calibrator_name],
                        metric,
                        indices,
                    )
                except ValueError:
                    continue
                boot_deltas.append(calibrated_value - raw_value)
            if len(boot_deltas) < max(20, int(0.9 * bootstrap_reps)):
                raise RuntimeError(
                    f"too few valid bootstrap replicates for "
                    f"{calibrator_name}/{metric}: {len(boot_deltas)}"
                )
            sorted_deltas = sorted(boot_deltas)
            mean_boot = sum(boot_deltas) / len(boot_deltas)
            if len(boot_deltas) > 1:
                variance = sum(
                    (value - mean_boot) ** 2 for value in boot_deltas
                ) / (len(boot_deltas) - 1)
                standard_error = math.sqrt(variance)
            else:
                standard_error = 0.0
            raw_value = point_values[("raw", metric)]
            calibrated_value = point_values[(calibrator_name, metric)]
            deltas.append(
                {
                    "calibrator": calibrator_name,
                    "metric": metric,
                    "n_episodes": len(episodes),
                    "n_groups": len({episode.group_id for episode in episodes}),
                    "raw_value": raw_value,
                    "calibrated_value": calibrated_value,
                    "delta": calibrated_value - raw_value,
                    "bootstrap_se": standard_error,
                    "ci_low": percentile(sorted_deltas, 0.025),
                    "ci_high": percentile(sorted_deltas, 0.975),
                    "bootstrap_reps": len(boot_deltas),
                }
            )
    return estimates, deltas


def write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_predictions(
    episodes: Sequence[Episode],
    predictions: dict[str, dict[str, tuple[float, ...]]],
    fold_by_group: dict[str, int],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for episode in episodes:
            row = {
                "episode_id": episode.episode_id,
                "group_id": episode.group_id,
                "fold": fold_by_group[episode.group_id],
                "Y": episode.y,
                "raw": list(episode.raw),
                **{
                    name: list(predictions[name][episode.episode_id])
                    for name in CALIBRATORS
                },
            }
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_markdown(deltas: Sequence[dict[str, Any]], path: Path) -> None:
    lookup = {
        (row["calibrator"], row["metric"]): row
        for row in deltas
    }
    lines = [
        "| Calibrator | Raw→calibrated ΔAUROC | 95% CI | Raw→calibrated ΔTPS-log | 95% CI |",
        "|---|---:|---:|---:|---:|",
    ]
    display = {"platt": "Platt", "isotonic": "Isotonic", "beta": "Beta"}
    for name in CALIBRATORS:
        auroc = lookup[(name, "auroc")]
        tps = lookup[(name, "tps_log")]
        lines.append(
            f"| {display[name]} "
            f"| {auroc['delta']:+.4f} "
            f"| [{auroc['ci_low']:+.4f}, {auroc['ci_high']:+.4f}] "
            f"| {tps['delta']:+.4f} "
            f"| [{tps['ci_low']:+.4f}, {tps['ci_high']:+.4f}] |"
        )
    lines.extend(
        [
            "",
            "Intervals use paired task resampling conditional on the fixed "
            "cross-fitting assignment and fitted calibration maps; they do "
            "not include calibrator-refitting uncertainty.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the rebuttal alternative-calibrator sensitivity analysis."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "outputs/traces/gemma4-31b/"
            "auq_uam_tau2_all_gemma_4_31b.predictors.jsonl"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "rebuttal/alternative_calibrator_sensitivity/outputs"
        ),
    )
    parser.add_argument(
        "--predictor",
        default="verbal_confidences_raw",
    )
    parser.add_argument(
        "--group-field",
        default="episode_id",
        help=(
            "Predictor-JSONL field defining independent groups. The default "
            "reproduces the submitted episode-level split."
        ),
    )
    parser.add_argument(
        "--group-map",
        type=Path,
        default=None,
        help=(
            "Optional CSV with episode_id,group_id columns. Overrides "
            "--group-field and enables externally supplied task clusters."
        ),
    )
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=24680)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    group_map = read_group_map(args.group_map)
    episodes = read_episodes(
        args.input,
        predictor_name=args.predictor,
        group_field=args.group_field,
        group_map=group_map,
    )
    folds = make_two_group_folds(episodes)
    predictions, calibrator_diagnostics = cross_fit(episodes, folds)
    estimates, deltas = summarize(
        episodes,
        predictions,
        bootstrap_reps=args.bootstrap_reps,
        seed=args.seed,
    )

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(estimates, output_dir / "estimates.csv")
    write_csv(deltas, output_dir / "paired_deltas.csv")
    write_predictions(
        episodes,
        predictions,
        folds,
        output_dir / "cross_fitted_predictions.jsonl",
    )
    write_markdown(deltas, output_dir / "table.md")
    diagnostics = {
        "input": str(args.input),
        "predictor": args.predictor,
        "group_field": None if group_map else args.group_field,
        "group_map": str(args.group_map) if args.group_map else None,
        "n_episodes": len(episodes),
        "n_groups": len({episode.group_id for episode in episodes}),
        "groups_are_unique_per_episode": (
            len({episode.group_id for episode in episodes}) == len(episodes)
        ),
        "fold_group_overlap": len(
            {
                episode.group_id
                for episode in episodes
                if folds[episode.group_id] == 0
            }
            & {
                episode.group_id
                for episode in episodes
                if folds[episode.group_id] == 1
            }
        ),
        "bootstrap_unit": "group",
        "bootstrap_reps": args.bootstrap_reps,
        "seed": args.seed,
        "calibrators": calibrator_diagnostics,
    }
    (output_dir / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"episodes={len(episodes)}")
    print(f"groups={diagnostics['n_groups']}")
    print(f"table={output_dir / 'table.md'}")
    print(f"deltas={output_dir / 'paired_deltas.csv'}")
    print(f"diagnostics={output_dir / 'diagnostics.json'}")


if __name__ == "__main__":
    main()
