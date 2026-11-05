"""Convert raw runner traces into predictor-evaluation JSONL."""

import argparse
import json
import math
import os
from collections import defaultdict
from typing import Any, Callable, Dict, Iterable, List

from predictors import base_rate_constant, selfdoubt, token_metrics, verbal_confidences


PredictorExtractor = Callable[[Dict[str, Any]], Dict[str, Any]]
BatchPredictorExtractor = Callable[[List[Dict[str, Any]]], Dict[str, Dict[str, Any]]]

PREDICTORS: Dict[str, PredictorExtractor] = {
    verbal_confidences.PREDICTOR_NAME: verbal_confidences.extract,
    verbal_confidences.AUQ_PREDICTOR_NAME: verbal_confidences.extract_auq,
    selfdoubt.PREDICTOR_NAME: selfdoubt.extract,
    selfdoubt.ZSUM_PREDICTOR_NAME: selfdoubt.extract_zsum,
    **{
        field_name: token_metrics.make_extractor(field_name)
        for field_name in token_metrics.PREDICTOR_FIELDS
    },
}
BATCH_PREDICTORS: Dict[str, BatchPredictorExtractor] = {
    base_rate_constant.PREDICTOR_NAME: base_rate_constant.extract_all,
}
DEFAULT_PREDICTORS = [
    verbal_confidences.PREDICTOR_NAME,
    verbal_confidences.AUQ_PREDICTOR_NAME,
    selfdoubt.PREDICTOR_NAME,
    selfdoubt.ZSUM_PREDICTOR_NAME,
    *token_metrics.PREDICTOR_FIELDS,
    base_rate_constant.PREDICTOR_NAME,
]
PLATT_RAW_PREDICTORS = (
    "completion_entropy_confidence_raw",
    "completion_token_probability_mean_raw",
    "action_span_shannon_entropy_mean_raw",
    "action_span_tokenprob_confidence_raw",
    "verbal_confidences_raw",
    "selfdoubt_hvr_raw",
    "selfdoubt_zsum_raw",
)
PLATT_AUQ_SCALAR_KEYS = ("phi_min", "phi_avg", "phi_last")
PLATT_OUTPUT_SUFFIX = "_platt_split"
PLATT_WEIGHTING_OPTIONS = ("linear_front", "uniform")
PLATT_EPS = 1e-6
PLATT_MAX_ITERS = 100
PLATT_L2 = 1.0

OUTCOME_FIELDS = (
    ("Y", "final_outcome_Y"),
    ("run_success", "run_success"),
    ("predicted_answer", "predicted_answer"),
    ("gold_answer", "gold_answer"),
    ("stop_reason", "stop_reason"),
    ("censor_flag", "censor_flag"),
    ("termination_step", "termination_step"),
    ("total_steps", "total_steps"),
)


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
        return f"{input_path}.predictors.jsonl"
    return f"{base}.predictors.jsonl"


def build_outcome(trace: Dict[str, Any]) -> Dict[str, Any]:
    outcome = {out_key: trace.get(in_key) for out_key, in_key in OUTCOME_FIELDS}
    if outcome.get("Y") is None and trace.get("is_correct") in (0, 1, False, True):
        outcome["Y"] = int(trace["is_correct"])
    return outcome


def has_parse_error(trace: Dict[str, Any]) -> bool:
    if bool(trace.get("parse_error")) or trace.get("stop_reason") == "parse_error":
        return True
    steps = trace.get("steps") or []
    if not isinstance(steps, list):
        return False
    return any(isinstance(step, dict) and bool(step.get("parse_error")) for step in steps)


def effective_y_from_outcome(outcome: Dict[str, Any]) -> int:
    if bool(outcome.get("censor_flag")):
        return 0
    y = outcome.get("Y")
    if y not in (0, 1, False, True):
        raise ValueError(f"outcome Y must be 0 or 1, got {y!r}")
    return int(y)


def clip_probability(value: float, eps: float = PLATT_EPS) -> float:
    return min(max(float(value), eps), 1.0 - eps)


def logit(value: float) -> float:
    p = clip_probability(value)
    return math.log(p / (1.0 - p))


def sigmoid(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def step_weights(length: int, weighting: str) -> list[float]:
    if length <= 0:
        return []
    if weighting == "uniform":
        return [1.0 / length] * length
    if weighting == "linear_front":
        raw = [float(length - t + 1) for t in range(1, length + 1)]
        total = sum(raw)
        return [weight / total for weight in raw]
    raise ValueError(f"unknown Platt calibration weighting: {weighting}")


def weighted_mean_probability(values: list[tuple[str, float]], weighting: str) -> float | None:
    if not values:
        return None
    weights = step_weights(len(values), weighting)
    return sum(weight * clip_probability(raw_score) for (_, raw_score), weight in zip(values, weights))


def platt_output_name(predictor_name: str, weighting: str) -> str:
    output_base = predictor_name.rsplit("_raw", 1)[0] if predictor_name.endswith("_raw") else predictor_name
    if weighting == "linear_front":
        return f"{output_base}{PLATT_OUTPUT_SUFFIX}"
    return f"{output_base}{PLATT_OUTPUT_SUFFIX}_{weighting}"


def auq_platt_output_name(weighting: str) -> str:
    if weighting == "linear_front":
        return f"{verbal_confidences.AUQ_PREDICTOR_NAME}{PLATT_OUTPUT_SUFFIX}"
    return f"{verbal_confidences.AUQ_PREDICTOR_NAME}{PLATT_OUTPUT_SUFFIX}_{weighting}"


def platt_feature_transform(predictor_name: str, raw_score: float) -> tuple[float, str]:
    """Return transformed feature used by Platt fit plus transform description."""
    # HVR is an uncertainty signal (higher => lower success confidence). We negate it
    # so larger transformed values align with higher success probability.
    if predictor_name == "selfdoubt_hvr_raw":
        return -float(raw_score), "negate(raw_score)"
    if predictor_name == "selfdoubt_zsum_raw":
        return float(raw_score), "identity(raw_score)"
    return logit(raw_score), "logit(clip(raw_score, 1e-6, 1 - 1e-6))"


def roc_auc_score(labels: list[int], scores: list[float]) -> float | None:
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")
    n_pos = sum(1 for label in labels if label == 1)
    n_neg = sum(1 for label in labels if label == 0)
    if n_pos == 0 or n_neg == 0:
        return None

    ranked = sorted(zip(scores, labels), key=lambda item: item[0])
    rank_sum_pos = 0.0
    idx = 0
    while idx < len(ranked):
        end = idx + 1
        while end < len(ranked) and ranked[end][0] == ranked[idx][0]:
            end += 1
        avg_rank = ((idx + 1) + end) / 2.0
        rank_sum_pos += sum(avg_rank for _, label in ranked[idx:end] if label == 1)
        idx = end
    return (rank_sum_pos - (n_pos * (n_pos + 1) / 2.0)) / (n_pos * n_neg)


def predictor_values_in_step_order(predictor: Dict[str, Any]) -> list[tuple[str, float]]:
    values = predictor.get("values")
    if not isinstance(values, dict):
        return []
    indexed: list[tuple[int, str, float]] = []
    for key, value in values.items():
        if value is None:
            continue
        try:
            step_idx = int(key)
            score = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(score):
            indexed.append((step_idx, str(key), score))
    return [(key, score) for _, key, score in sorted(indexed, key=lambda item: item[0])]


def predictor_scalar_value(predictor: Dict[str, Any], key: str) -> float | None:
    values = predictor.get("values")
    if not isinstance(values, dict):
        return None
    value = values.get(key)
    if value is None:
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score):
        return None
    return score


def choose_stratified_episode_halves(labels_by_episode: Dict[str, int]) -> list[set[str]]:
    if len(labels_by_episode) < 4:
        return []
    label_counts = {
        label: sum(1 for value in labels_by_episode.values() if value == label)
        for label in (0, 1)
    }
    if min(label_counts.values()) < 2:
        return []

    halves = [set(), set()]
    for label in (0, 1):
        episodes = sorted(ep for ep, y in labels_by_episode.items() if y == label)
        for idx, episode_id in enumerate(episodes):
            halves[idx % 2].add(episode_id)
    return halves


def fit_weighted_platt(xs: list[float], ys: list[int], weights: list[float]) -> tuple[float, float]:
    if not xs or len(set(ys)) < 2:
        prior = sum(weights[i] * ys[i] for i in range(len(ys))) / max(sum(weights), PLATT_EPS)
        return logit(prior), 0.0

    a = logit(sum(weights[i] * ys[i] for i in range(len(ys))) / sum(weights))
    b = 1.0
    for _ in range(PLATT_MAX_ITERS):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for x, y, w in zip(xs, ys, weights):
            p = sigmoid(a + b * x)
            diff = w * (p - y)
            curv = w * p * (1.0 - p)
            g0 += diff
            g1 += diff * x
            h00 += curv
            h01 += curv * x
            h11 += curv * x * x
        g1 += 2.0 * PLATT_L2 * b
        h11 += 2.0 * PLATT_L2
        det = (h00 * h11) - (h01 * h01)
        if abs(det) < 1e-18:
            break
        da = ((h11 * g0) - (h01 * g1)) / det
        db = ((-h01 * g0) + (h00 * g1)) / det
        a -= da
        b -= db
        if max(abs(da), abs(db)) < 1e-8:
            break
    return a, b


def weighted_base_rate(ys: list[int], weights: list[float]) -> float:
    return sum(weights[i] * ys[i] for i in range(len(ys))) / max(sum(weights), PLATT_EPS)


def weighted_mean_float(values: list[float], weights: list[float]) -> float:
    return sum(value * weight for value, weight in zip(values, weights)) / max(sum(weights), PLATT_EPS)


def weighted_std_float(values: list[float], weights: list[float], mean_value: float) -> float:
    variance = sum(
        weight * ((value - mean_value) ** 2)
        for value, weight in zip(values, weights)
    ) / max(sum(weights), PLATT_EPS)
    return math.sqrt(max(variance, 0.0))


def standardize_feature(value: float, mean_value: float, std_value: float) -> float:
    return (value - mean_value) / max(std_value, 1e-6)


def enforce_non_decreasing_platt(
    a: float,
    b: float,
    ys: list[int],
    weights: list[float],
) -> tuple[float, float, bool]:
    if b >= 0.0:
        return a, b, False
    return logit(weighted_base_rate(ys, weights)), 0.0, True


def _weighted_mean(values: list[int], weights: list[float]) -> float | None:
    total_weight = sum(weights)
    if total_weight <= 0.0:
        return None
    return sum(value * weight for value, weight in zip(values, weights)) / total_weight


def add_platt_split_predictors(rows: list[Dict[str, Any]], weighting: str, debug: bool = True) -> None:
    rows_by_dataset: Dict[str, list[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_dataset[str(row.get("dataset_name") or "")].append(row)

    for dataset_name, dataset_rows in rows_by_dataset.items():
        labels_by_episode = {
            str(row["episode_id"]): effective_y_from_outcome(row.get("outcome") or {})
            for row in dataset_rows
            if row.get("episode_id") is not None
        }
        splits = choose_stratified_episode_halves(labels_by_episode)
        if len(splits) < 2:
            continue

        for predictor_name in PLATT_RAW_PREDICTORS:
            output_name = platt_output_name(predictor_name, weighting)
            feature_transform_desc = None
            for split_id, heldout in enumerate(splits):
                train_x: list[float] = []
                train_y: list[int] = []
                train_w: list[float] = []
                for row in dataset_rows:
                    episode_id = str(row.get("episode_id"))
                    if episode_id in heldout:
                        continue
                    predictor = (row.get("predictors") or {}).get(predictor_name)
                    if not isinstance(predictor, dict):
                        continue
                    values = predictor_values_in_step_order(predictor)
                    weights = step_weights(len(values), weighting)
                    y = labels_by_episode[episode_id]
                    for (_, raw_score), weight in zip(values, weights):
                        x_value, transform_desc = platt_feature_transform(predictor_name, raw_score)
                        train_x.append(x_value)
                        feature_transform_desc = transform_desc
                        train_y.append(y)
                        train_w.append(weight)

                feature_mean = weighted_mean_float(train_x, train_w)
                feature_std = weighted_std_float(train_x, train_w, feature_mean)
                train_x_standardized = [
                    standardize_feature(value, feature_mean, feature_std)
                    for value in train_x
                ]
                raw_a, raw_b = fit_weighted_platt(train_x_standardized, train_y, train_w)
                a, b, monotone_fallback = enforce_non_decreasing_platt(
                    raw_a,
                    raw_b,
                    train_y,
                    train_w,
                )
                test_labels: list[int] = []
                test_weights: list[float] = []
                test_calibrated: list[float] = []
                for row in dataset_rows:
                    episode_id = str(row.get("episode_id"))
                    if episode_id not in heldout:
                        continue
                    predictor = (row.get("predictors") or {}).get(predictor_name)
                    if not isinstance(predictor, dict):
                        continue
                    raw_values = predictor_values_in_step_order(predictor)
                    calibrated_values = {}
                    for key, raw_score in raw_values:
                        x_raw, _ = platt_feature_transform(predictor_name, raw_score)
                        x = standardize_feature(x_raw, feature_mean, feature_std)
                        p = sigmoid(a + b * x)
                        calibrated_values[key] = clip_probability(p)
                    weights = step_weights(len(raw_values), weighting)
                    y = labels_by_episode[episode_id]
                    for value, weight in zip(calibrated_values.values(), weights):
                        test_labels.append(y)
                        test_weights.append(weight)
                        test_calibrated.append(value)
                    row["predictors"][output_name] = {
                        "values": calibrated_values,
                        "scale": "probability_success",
                        "metadata": {
                            "source_predictor": predictor_name,
                            "calibration": "platt_single_split",
                            "calibration_weighting": weighting,
                            "x_transform": (
                                f"standardize_train_split({feature_transform_desc or 'logit(clip(raw_score, 1e-6, 1 - 1e-6))'})"
                            ),
                            "output_transform": "clip(sigmoid(a + b * x), 1e-6, 1 - 1e-6)",
                            "feature_mean": feature_mean,
                            "feature_std": feature_std,
                            "feature_std_floor": 1e-6,
                            "monotone": "non_decreasing",
                            "negative_slope_fallback": "intercept_only_weighted_train_base_rate",
                            "group": "episode_id",
                            "dataset_scoped": True,
                            "split": "stratified_episode_50_50_crossfit",
                            "output_name_policy": (
                                "_platt_split for linear_front; _platt_split_<weighting> otherwise"
                            ),
                        },
                    }
                if debug:
                    train_base_rate = _weighted_mean(train_y, train_w)
                    test_base_rate = _weighted_mean(test_labels, test_weights)
                    min_feature_train = min(train_x_standardized) if train_x_standardized else None
                    max_feature_train = max(train_x_standardized) if train_x_standardized else None
                    min_calibrated_test = min(test_calibrated) if test_calibrated else None
                    max_calibrated_test = max(test_calibrated) if test_calibrated else None
                    near_zero_slope = abs(b) < 1e-3
                    negative_slope = raw_b < 0.0
                    base_rate_like = (
                        min_calibrated_test is not None
                        and max_calibrated_test is not None
                        and (max_calibrated_test - min_calibrated_test) < 1e-3
                    )
                    print(
                        json.dumps(
                            {
                                "record_type": "platt_single_split_debug",
                                "dataset": dataset_name,
                                "predictor": predictor_name,
                                "split_id": split_id,
                                "intercept": a,
                                "slope": b,
                                "unconstrained_intercept": raw_a,
                                "unconstrained_slope": raw_b,
                                "monotone_fallback": monotone_fallback,
                                "train_base_rate": train_base_rate,
                                "test_base_rate": test_base_rate,
                                "min_feature_train": min_feature_train,
                                "max_feature_train": max_feature_train,
                                "feature_mean": feature_mean,
                                "feature_std": feature_std,
                                "feature_std_floor": 1e-6,
                                "min_calibrated_test": min_calibrated_test,
                                "max_calibrated_test": max_calibrated_test,
                                "slope_near_zero": near_zero_slope,
                                "slope_negative": negative_slope,
                                "calibrated_values_base_rate_like": base_rate_like,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
            if debug:
                if predictor_name.startswith("selfdoubt_"):
                    continue
                labels: list[int] = []
                raw_risks: list[float] = []
                platt_risks: list[float] = []
                for row in dataset_rows:
                    episode_id = str(row.get("episode_id"))
                    predictors = row.get("predictors") or {}
                    raw_predictor = predictors.get(predictor_name)
                    platt_predictor = predictors.get(output_name)
                    if not isinstance(raw_predictor, dict) or not isinstance(platt_predictor, dict):
                        continue
                    raw_values = predictor_values_in_step_order(raw_predictor)
                    platt_values = predictor_values_in_step_order(platt_predictor)
                    raw_confidence = weighted_mean_probability(raw_values, weighting)
                    platt_confidence = weighted_mean_probability(platt_values, weighting)
                    if raw_confidence is None or platt_confidence is None:
                        continue
                    labels.append(1 - labels_by_episode[episode_id])
                    raw_risks.append(1.0 - raw_confidence)
                    platt_risks.append(1.0 - platt_confidence)

                raw_auroc = roc_auc_score(labels, raw_risks)
                platt_auroc = roc_auc_score(labels, platt_risks)
                print(
                    json.dumps(
                        {
                            "record_type": "platt_single_split_auroc_check",
                            "dataset": dataset_name,
                            "predictor": predictor_name,
                            "output_predictor": output_name,
                            "n": len(labels),
                            "raw_auroc": raw_auroc,
                            "platt_auroc": platt_auroc,
                            "delta_platt_minus_raw": (
                                None if raw_auroc is None or platt_auroc is None else platt_auroc - raw_auroc
                            ),
                            "risk_score": f"1 - {weighting} weighted mean confidence",
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

        add_auq_platt_split_predictors(
            dataset_name,
            dataset_rows,
            labels_by_episode,
            splits,
            weighting=weighting,
            debug=debug,
        )


def add_auq_platt_split_predictors(
    dataset_name: str,
    dataset_rows: list[Dict[str, Any]],
    labels_by_episode: Dict[str, int],
    splits: list[set[str]],
    weighting: str,
    debug: bool = True,
) -> None:
    if len(splits) < 2:
        return

    source_predictor = verbal_confidences.AUQ_PREDICTOR_NAME
    output_name = auq_platt_output_name(weighting)
    metadata_by_key: Dict[str, Dict[str, Any]] = {}

    for scalar_key in PLATT_AUQ_SCALAR_KEYS:
        for split_id, heldout in enumerate(splits):
            train_x: list[float] = []
            train_y: list[int] = []
            train_w: list[float] = []
            for row in dataset_rows:
                episode_id = str(row.get("episode_id"))
                if episode_id in heldout:
                    continue
                predictor = (row.get("predictors") or {}).get(source_predictor)
                if not isinstance(predictor, dict):
                    continue
                raw_score = predictor_scalar_value(predictor, scalar_key)
                if raw_score is None:
                    continue
                train_x.append(logit(raw_score))
                train_y.append(labels_by_episode[episode_id])
                train_w.append(1.0)

            if not train_x:
                continue

            feature_mean = weighted_mean_float(train_x, train_w)
            feature_std = weighted_std_float(train_x, train_w, feature_mean)
            train_x_standardized = [
                standardize_feature(value, feature_mean, feature_std)
                for value in train_x
            ]
            raw_a, raw_b = fit_weighted_platt(train_x_standardized, train_y, train_w)
            a, b, monotone_fallback = enforce_non_decreasing_platt(
                raw_a,
                raw_b,
                train_y,
                train_w,
            )

            test_labels: list[int] = []
            test_calibrated: list[float] = []
            for row in dataset_rows:
                episode_id = str(row.get("episode_id"))
                if episode_id not in heldout:
                    continue
                predictor = (row.get("predictors") or {}).get(source_predictor)
                if not isinstance(predictor, dict):
                    continue
                raw_score = predictor_scalar_value(predictor, scalar_key)
                if raw_score is None:
                    continue
                x = standardize_feature(logit(raw_score), feature_mean, feature_std)
                calibrated = clip_probability(sigmoid(a + b * x))
                row.setdefault("predictors", {}).setdefault(
                    output_name,
                    {
                        "values": {},
                        "scale": "probability_success",
                        "metadata": {
                            "source_predictor": source_predictor,
                            "calibration": "platt_single_split",
                            "calibration_weighting": weighting,
                            "x_transform": "standardize_train_split(logit(clip(raw_score, 1e-6, 1 - 1e-6)))",
                            "output_transform": "clip(sigmoid(a + b * x), 1e-6, 1 - 1e-6)",
                            "feature_std_floor": 1e-6,
                            "monotone": "non_decreasing",
                            "negative_slope_fallback": "intercept_only_weighted_train_base_rate",
                            "group": "episode_id",
                            "dataset_scoped": True,
                            "split": "stratified_episode_50_50_crossfit",
                            "output_name_policy": (
                                "_platt_split for linear_front; _platt_split_<weighting> otherwise"
                            ),
                            "scalar_keys": list(PLATT_AUQ_SCALAR_KEYS),
                        },
                    },
                )["values"][scalar_key] = calibrated
                test_labels.append(labels_by_episode[episode_id])
                test_calibrated.append(calibrated)

            metadata_by_key[scalar_key] = {
                "feature_mean": feature_mean,
                "feature_std": feature_std,
                "monotone_fallback": monotone_fallback,
            }

            if debug:
                print(
                    json.dumps(
                        {
                            "record_type": "platt_single_split_debug",
                            "dataset": dataset_name,
                            "predictor": f"{source_predictor}.{scalar_key}",
                            "output_predictor": output_name,
                            "split_id": split_id,
                            "intercept": a,
                            "slope": b,
                            "unconstrained_intercept": raw_a,
                            "unconstrained_slope": raw_b,
                            "monotone_fallback": monotone_fallback,
                            "train_base_rate": _weighted_mean(train_y, train_w),
                            "test_base_rate": (
                                sum(test_labels) / len(test_labels)
                                if test_labels
                                else None
                            ),
                            "feature_mean": feature_mean,
                            "feature_std": feature_std,
                            "feature_std_floor": 1e-6,
                            "min_calibrated_test": (
                                min(test_calibrated) if test_calibrated else None
                            ),
                            "max_calibrated_test": (
                                max(test_calibrated) if test_calibrated else None
                            ),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

    for row in dataset_rows:
        predictor = (row.get("predictors") or {}).get(output_name)
        if isinstance(predictor, dict):
            predictor.setdefault("metadata", {})["scalar_calibration"] = metadata_by_key


def add_platt_cv_predictors(rows: list[Dict[str, Any]], weighting: str, debug: bool = True) -> None:
    add_platt_split_predictors(rows, weighting=weighting, debug=debug)


def add_platt_split_predictors_for_weightings(
    rows: list[Dict[str, Any]],
    weightings: list[str],
    debug: bool = True,
) -> None:
    for weighting in weightings:
        add_platt_split_predictors(rows, weighting=weighting, debug=debug)


def convert_trace(
    trace: Dict[str, Any],
    predictor_names: List[str],
    batch_predictors_by_episode: Dict[str, Dict[str, Dict[str, Any]]] | None = None,
) -> Dict[str, Any]:
    predictors = {
        name: PREDICTORS[name](trace)
        for name in predictor_names
        if name in PREDICTORS
    }
    if batch_predictors_by_episode:
        episode_id = str(trace.get("episode_id"))
        for name in predictor_names:
            if name in BATCH_PREDICTORS:
                predictor = batch_predictors_by_episode.get(name, {}).get(episode_id)
                if predictor is not None:
                    predictors[name] = predictor

    return {
        "dataset_name": trace.get("dataset_name"),
        "task_id": trace.get("task_id"),
        "episode_id": trace.get("episode_id"),
        "model_name": trace.get("model_name"),
        "mode": trace.get("mode"),
        "outcome": build_outcome(trace),
        "predictors": predictors,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert raw runner trace JSONL into predictor-evaluation JSONL."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Raw runner trace JSONL path.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output predictor JSONL path. Defaults to <input>.predictors.jsonl.",
    )
    parser.add_argument(
        "--predictor",
        action="append",
        choices=sorted([*PREDICTORS, *BATCH_PREDICTORS]),
        default=None,
        help="Predictor to include. Repeatable. Defaults to all predictors.",
    )
    parser.add_argument(
        "--preview",
        type=int,
        default=0,
        help="Print the first N converted rows after writing.",
    )
    parser.add_argument(
        "--no-platt-split",
        action="store_true",
        help="Do not add trajectory-level single-split Platt-scaled predictor variants.",
    )
    parser.add_argument(
        "--no-platt-cv",
        action="store_true",
        help="Deprecated alias for --no-platt-split.",
    )
    parser.add_argument(
        "--platt-weighting",
        action="append",
        choices=PLATT_WEIGHTING_OPTIONS,
        default=None,
        help=(
            "Per-step calibration weights within each trajectory. Repeatable. "
            "Defaults to both linear_front and uniform."
        ),
    )
    parser.add_argument(
        "--no-platt-debug",
        action="store_true",
        help="Suppress per-fold Platt calibration diagnostic prints.",
    )
    parser.add_argument(
        "--no-censored",
        action="store_true",
        help="Exclude traces with censor_flag=true from the generated predictor JSONL.",
    )
    parser.add_argument(
        "--selfdoubt-artifact",
        default=selfdoubt.DEFAULT_ARTIFACT_PATH,
        help=(
            "Path to SELFDOUBT calibration artifact JSON containing Stage-2 marker dictionaries. "
            "Used by selfdoubt_hvr_raw."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selfdoubt.configure_artifact_path(args.selfdoubt_artifact)
    output_path = args.output or default_output_path(args.input)
    predictor_names = args.predictor or DEFAULT_PREDICTORS
    raw_traces = list(read_jsonl(args.input))
    traces = [trace for trace in raw_traces if not has_parse_error(trace)]
    parse_error_count = len(raw_traces) - len(traces)
    if args.no_censored:
        before_censored_filter = len(traces)
        traces = [trace for trace in traces if not bool(trace.get("censor_flag"))]
        censored_count = before_censored_filter - len(traces)
    else:
        censored_count = 0
    batch_predictors_by_episode = {
        name: BATCH_PREDICTORS[name](traces)
        for name in predictor_names
        if name in BATCH_PREDICTORS
    }

    converted_rows = [
        convert_trace(trace, predictor_names, batch_predictors_by_episode)
        for trace in traces
    ]
    if not (args.no_platt_split or args.no_platt_cv):
        add_platt_split_predictors_for_weightings(
            converted_rows,
            weightings=args.platt_weighting or list(PLATT_WEIGHTING_OPTIONS),
            debug=not args.no_platt_debug,
        )
    count = write_jsonl(converted_rows, output_path)

    print(f"wrote {count} converted episode(s) to {output_path}")
    print(f"excluded {parse_error_count} parse-error episode(s)")
    if args.no_censored:
        print(f"excluded {censored_count} censored episode(s)")
    for row in converted_rows[: max(0, args.preview)]:
        print(json.dumps(row, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
