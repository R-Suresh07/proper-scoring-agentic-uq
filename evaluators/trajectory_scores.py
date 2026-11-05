"""Stepwise trajectory scoring metrics."""

import math
from typing import Any, Dict, Iterable, List, Sequence, Tuple


DEFAULT_EPS = 1e-6
DEFAULT_WEIGHTING = "linear_front"
WEIGHTING_OPTIONS = ("linear_front", "uniform")
CONSTANT_RISK_ATOL = 1e-15


def _is_numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def extract_stepwise_values(values: Any) -> List[float] | None:
    """Return ordered numeric step values, or None when values are not stepwise."""
    if isinstance(values, list):
        if not values or not all(_is_numeric(value) for value in values):
            return None
        return [float(value) for value in values]

    if isinstance(values, dict):
        indexed_values: List[Tuple[int, float]] = []
        for key, value in values.items():
            try:
                step_idx = int(key)
            except (TypeError, ValueError):
                return None
            if not _is_numeric(value):
                return None
            indexed_values.append((step_idx, float(value)))

        if not indexed_values:
            return None
        return [value for _, value in sorted(indexed_values, key=lambda item: item[0])]

    return None


def trajectory_weights(z: int, weighting: str = DEFAULT_WEIGHTING) -> List[float]:
    if z <= 0:
        raise ValueError("z must be positive")
    if weighting == "uniform":
        return [1.0 / z] * z
    if weighting == "linear_front":
        raw = [float(z - t + 1) for t in range(1, z + 1)]
        total = sum(raw)
        return [weight / total for weight in raw]
    raise ValueError(f"unknown weighting: {weighting}")


def clip_probability(value: float, eps: float = DEFAULT_EPS) -> float:
    if eps <= 0.0 or eps >= 0.5:
        raise ValueError("eps must be in (0, 0.5)")
    return min(max(value, eps), 1.0 - eps)


def trajectory_mean_confidence(
    forecasts: Sequence[float], eps: float = DEFAULT_EPS,
    weighting: str = DEFAULT_WEIGHTING,
) -> float:
    """Weighted rank input; constant streams stay tied at every length.

    Summing normalized floating-point weights can perturb a constant by one
    ulp and introduce artificial rankings based on trajectory length.
    """
    if not forecasts:
        raise ValueError("forecasts must be non-empty")
    clipped = [clip_probability(value, eps) for value in forecasts]
    if all(value == clipped[0] for value in clipped):
        return clipped[0]
    weights = trajectory_weights(len(clipped), weighting=weighting)
    return sum(weight * value for weight, value in zip(weights, clipped))


def effective_y(outcome: Dict[str, Any]) -> int:
    if bool(outcome.get("censor_flag")):
        return 0

    y = outcome.get("Y")
    if y not in (0, 1, False, True):
        raise ValueError(f"uncensored outcome Y must be 0 or 1, got {y!r}")
    return int(y)


def failure_label(outcome: Dict[str, Any]) -> int:
    if bool(outcome.get("censor_flag")):
        return 1

    y = outcome.get("Y")
    if y not in (0, 1, False, True):
        raise ValueError(f"uncensored outcome Y must be 0 or 1, got {y!r}")
    return 1 - int(y)


def rms_risk(forecasts: Iterable[float], eps: float = DEFAULT_EPS) -> float:
    risks = [1.0 - clip_probability(float(value), eps=eps) for value in forecasts]
    z = len(risks)
    if z <= 0:
        raise ValueError("forecasts must be non-empty")
    if _is_constant_risk_sequence(risks):
        return float(risks[0])
    return math.sqrt(sum(risk ** 2 for risk in risks) / z)


def _is_constant_risk_sequence(risks: Sequence[float]) -> bool:
    first = risks[0]
    return all(abs(risk - first) <= CONSTANT_RISK_ATOL for risk in risks)


def weighted_rms_risk(
    forecasts: Iterable[float],
    weighting: str,
    eps: float = DEFAULT_EPS,
) -> float:
    risks = [1.0 - clip_probability(float(value), eps=eps) for value in forecasts]
    z = len(risks)
    if z <= 0:
        raise ValueError("forecasts must be non-empty")
    if _is_constant_risk_sequence(risks):
        return float(risks[0])
    weights = trajectory_weights(z, weighting=weighting)
    return math.sqrt(sum(weight * (risk ** 2) for weight, risk in zip(weights, risks)))


def late_weighted_rms_risk(forecasts: Iterable[float], eps: float = DEFAULT_EPS) -> float:
    risks = [1.0 - clip_probability(float(value), eps=eps) for value in forecasts]
    z = len(risks)
    if z <= 0:
        raise ValueError("forecasts must be non-empty")
    if _is_constant_risk_sequence(risks):
        return float(risks[0])
    raw_weights = [float(t) for t in range(1, z + 1)]
    total = sum(raw_weights)
    weights = [weight / total for weight in raw_weights]
    return math.sqrt(sum(weight * (risk ** 2) for weight, risk in zip(weights, risks)))


def roc_auc_score(labels: Sequence[int], scores: Sequence[float]) -> float | None:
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


def average_precision_score(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Threshold-based average precision for binary labels."""
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")

    n_pos = sum(1 for label in labels if label == 1)
    if n_pos == 0:
        return None

    ranked = sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)

    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0

    idx = 0
    while idx < len(ranked):
        score_value = ranked[idx][0]
        end = idx + 1

        while end < len(ranked) and ranked[end][0] == score_value:
            end += 1

        group_labels = [label for _, label in ranked[idx:end]]
        tp += sum(1 for label in group_labels if label == 1)
        fp += sum(1 for label in group_labels if label == 0)

        precision = tp / (tp + fp)
        recall = tp / n_pos

        ap += (recall - prev_recall) * precision
        prev_recall = recall

        idx = end

    return ap


def expected_calibration_error(
    labels: Sequence[int],
    confidences: Sequence[float],
    n_bins: int = 10,
) -> float | None:
    """Tie-aware quantile-binned ECE for binary success labels and confidences."""
    if len(labels) != len(confidences):
        raise ValueError("labels and confidences must have the same length")
    if not labels:
        return None
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")

    ranked = sorted(zip(confidences, labels), key=lambda item: item[0])
    n = len(ranked)

    # Clean quantile boundaries, roughly equal-sized.
    boundaries = [
        round(k * n / n_bins)
        for k in range(n_bins + 1)
    ]
    boundaries[0] = 0
    boundaries[-1] = n

    ece = 0.0
    start = 0
    bin_idx = 1

    while start < n:
        # Move to the next nominal quantile boundary.
        while bin_idx < len(boundaries) and boundaries[bin_idx] <= start:
            bin_idx += 1

        target_end = boundaries[bin_idx] if bin_idx < len(boundaries) else n
        end = max(start + 1, target_end)

        # Do not split tied confidence values across bins.
        while end < n and ranked[end][0] == ranked[end - 1][0]:
            end += 1

        bin_rows = ranked[start:end]
        bin_size = len(bin_rows)

        mean_confidence = sum(confidence for confidence, _ in bin_rows) / bin_size
        mean_accuracy = sum(label for _, label in bin_rows) / bin_size

        ece += (bin_size / n) * abs(mean_accuracy - mean_confidence)

        start = end

    return ece


def brier_score(labels: Sequence[int], confidences: Sequence[float]) -> float | None:
    """Trajectory-level Brier score for binary success labels."""
    if len(labels) != len(confidences):
        raise ValueError("labels and confidences must have the same length")
    if not labels:
        return None

    return sum(
        (float(confidence) - int(label)) ** 2
        for label, confidence in zip(labels, confidences)
    ) / len(labels)


def risk_coverage_auc(
    failure_labels: Sequence[int],
    risk_scores: Sequence[float],
) -> Dict[str, float] | None:
    """Tie-aware area under risk-coverage and accuracy-coverage curves."""
    if len(failure_labels) != len(risk_scores):
        raise ValueError("failure_labels and risk_scores must have the same length")
    if not failure_labels:
        return None

    n = len(failure_labels)
    ranked = sorted(
        zip(risk_scores, failure_labels),
        key=lambda item: item[0],
    )

    cum_count = 0
    cum_failures = 0
    aurc = 0.0
    auarc = 0.0

    idx = 0
    while idx < n:
        score_value = ranked[idx][0]
        end = idx + 1

        while end < n and ranked[end][0] == score_value:
            end += 1

        group = ranked[idx:end]
        group_size = len(group)
        group_failures = sum(label for _, label in group)

        cum_count += group_size
        cum_failures += group_failures

        selective_risk = cum_failures / cum_count
        coverage_width = group_size / n

        aurc += coverage_width * selective_risk
        auarc += coverage_width * (1.0 - selective_risk)

        idx = end

    return {
        "aurc": aurc,
        "auarc": auarc,
    }


def oracle_aurc(failure_labels: Sequence[int]) -> float | None:
    """Best possible tie-aware AURC: successes accepted before failures."""
    if not failure_labels:
        return None
    scores = [float(label) for label in failure_labels]
    values = risk_coverage_auc(failure_labels, scores)
    if values is None:
        return None
    return values["aurc"]


def score_log(p: float, y: int) -> float:
    return math.log(p) if y == 1 else math.log(1.0 - p)


def score_brier(p: float, y: int) -> float:
    return -((p - y) ** 2)


def score_beta_1_2(p: float, y: int) -> float:
    if y == 1:
        return -(((1.0 - p) ** 3) / 3.0)
    return -(((p ** 2) / 2.0) - ((p ** 3) / 3.0))


def score_beta_2_2(p: float, y: int) -> float:
    if y == 1:
        q = 1.0 - p
        return -(((q ** 3) / 3.0) - ((q ** 4) / 4.0))
    return -(((p ** 3) / 3.0) - ((p ** 4) / 4.0))


def score_beta_1_3(p: float, y: int) -> float:
    if y == 1:
        return -(((1.0 - p) ** 4) / 4.0)
    return -(((p ** 2) / 2.0) - ((2.0 * p ** 3) / 3.0) + ((p ** 4) / 4.0))


def score_beta_2_4(p: float, y: int) -> float:
    if y == 1:
        q = 1.0 - p
        return -(((q ** 5) / 5.0) - ((q ** 6) / 6.0))
    return -(((p ** 3) / 3.0) - ((3.0 * p ** 4) / 4.0) + ((3.0 * p ** 5) / 5.0) - ((p ** 6) / 6.0))


def weighted_score(
    forecasts: Iterable[float],
    y: int,
    scorer,
    weighting: str = DEFAULT_WEIGHTING,
    eps: float = DEFAULT_EPS,
) -> float:
    clipped = [clip_probability(float(value), eps=eps) for value in forecasts]
    weights = trajectory_weights(len(clipped), weighting=weighting)
    return sum(weight * scorer(p, y) for weight, p in zip(weights, clipped))


def evaluate_forecasts(
    forecasts: Iterable[float],
    y: int,
    weighting: str = DEFAULT_WEIGHTING,
    eps: float = DEFAULT_EPS,
) -> Dict[str, float]:
    forecast_list = list(forecasts)
    return {
        "s_traj_log_cen_simple": weighted_score(forecast_list, y, score_log, weighting, eps),
        "s_traj_brier_cen_simple": weighted_score(forecast_list, y, score_brier, weighting, eps),
        "s_traj_beta_1_2_cen_simple": weighted_score(
            forecast_list,
            y,
            score_beta_1_2,
            weighting,
            eps,
        ),
        "s_traj_beta_2_2_cen_simple": weighted_score(
            forecast_list,
            y,
            score_beta_2_2,
            weighting,
            eps,
        ),
        "s_traj_beta_1_3_cen_simple": weighted_score(
            forecast_list,
            y,
            score_beta_1_3,
            weighting,
            eps,
        ),
        "s_traj_beta_2_4_cen_simple": weighted_score(
            forecast_list,
            y,
            score_beta_2_4,
            weighting,
            eps,
        ),
    }
