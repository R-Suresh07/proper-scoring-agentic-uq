"""Dependency-free probability calibrators used by the rebuttal analysis."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence


EPS = 1e-6
MAX_ITERS = 100
L2 = 1.0


def clip_probability(value: float, eps: float = EPS) -> float:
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


def weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    total = sum(weights)
    if total <= 0.0:
        raise ValueError("weights must have positive total")
    return sum(value * weight for value, weight in zip(values, weights)) / total


def weighted_std(
    values: Sequence[float],
    weights: Sequence[float],
    mean_value: float,
) -> float:
    total = sum(weights)
    if total <= 0.0:
        raise ValueError("weights must have positive total")
    variance = sum(
        weight * ((value - mean_value) ** 2)
        for value, weight in zip(values, weights)
    ) / total
    return math.sqrt(max(variance, 0.0))


class Calibrator(Protocol):
    name: str

    def fit(
        self,
        probabilities: Sequence[float],
        labels: Sequence[int],
        weights: Sequence[float],
    ) -> None: ...

    def predict(self, probability: float) -> float: ...

    def diagnostics(self) -> dict[str, object]: ...


@dataclass
class PlattCalibrator:
    """The same regularized, monotone Platt map used in the paper pipeline."""

    name: str = "platt"
    intercept: float = 0.0
    slope: float = 0.0
    feature_mean: float = 0.0
    feature_std: float = 1.0
    monotone_fallback: bool = False

    def fit(
        self,
        probabilities: Sequence[float],
        labels: Sequence[int],
        weights: Sequence[float],
    ) -> None:
        _validate_training_data(probabilities, labels, weights)
        features = [logit(value) for value in probabilities]
        self.feature_mean = weighted_mean(features, weights)
        self.feature_std = weighted_std(features, weights, self.feature_mean)
        xs = [
            (value - self.feature_mean) / max(self.feature_std, EPS)
            for value in features
        ]

        prior = weighted_mean([float(label) for label in labels], weights)
        a = logit(prior)
        b = 1.0
        for _ in range(MAX_ITERS):
            g0 = g1 = h00 = h01 = h11 = 0.0
            for x, y, weight in zip(xs, labels, weights):
                probability = sigmoid(a + b * x)
                diff = weight * (probability - y)
                curvature = weight * probability * (1.0 - probability)
                g0 += diff
                g1 += diff * x
                h00 += curvature
                h01 += curvature * x
                h11 += curvature * x * x
            g1 += 2.0 * L2 * b
            h11 += 2.0 * L2
            determinant = h00 * h11 - h01 * h01
            if abs(determinant) < 1e-18:
                break
            delta_a = (h11 * g0 - h01 * g1) / determinant
            delta_b = (-h01 * g0 + h00 * g1) / determinant
            a -= delta_a
            b -= delta_b
            if max(abs(delta_a), abs(delta_b)) < 1e-8:
                break

        if b < 0.0:
            self.intercept = logit(prior)
            self.slope = 0.0
            self.monotone_fallback = True
        else:
            self.intercept = a
            self.slope = b
            self.monotone_fallback = False

    def predict(self, probability: float) -> float:
        feature = logit(probability)
        standardized = (
            feature - self.feature_mean
        ) / max(self.feature_std, EPS)
        return clip_probability(sigmoid(self.intercept + self.slope * standardized))

    def diagnostics(self) -> dict[str, object]:
        return {
            "intercept": self.intercept,
            "slope": self.slope,
            "feature_mean": self.feature_mean,
            "feature_std": self.feature_std,
            "monotone_fallback": self.monotone_fallback,
            "l2_slopes": L2,
        }


@dataclass
class IsotonicCalibrator:
    """Weighted PAV isotonic regression with linear interpolation."""

    name: str = "isotonic"
    thresholds: list[float] | None = None
    fitted_values: list[float] | None = None

    def fit(
        self,
        probabilities: Sequence[float],
        labels: Sequence[int],
        weights: Sequence[float],
    ) -> None:
        _validate_training_data(probabilities, labels, weights)
        grouped: dict[float, tuple[float, float]] = {}
        for raw, label, weight in zip(probabilities, labels, weights):
            x = clip_probability(raw)
            success_weight, total_weight = grouped.get(x, (0.0, 0.0))
            grouped[x] = (
                success_weight + weight * label,
                total_weight + weight,
            )

        blocks: list[dict[str, float | list[float]]] = []
        for x in sorted(grouped):
            success_weight, total_weight = grouped[x]
            blocks.append(
                {
                    "xs": [x],
                    "success_weight": success_weight,
                    "weight": total_weight,
                    "value": success_weight / total_weight,
                }
            )
            while (
                len(blocks) >= 2
                and float(blocks[-2]["value"]) > float(blocks[-1]["value"])
            ):
                right = blocks.pop()
                left = blocks.pop()
                combined_success = float(left["success_weight"]) + float(
                    right["success_weight"]
                )
                combined_weight = float(left["weight"]) + float(right["weight"])
                blocks.append(
                    {
                        "xs": list(left["xs"]) + list(right["xs"]),
                        "success_weight": combined_success,
                        "weight": combined_weight,
                        "value": combined_success / combined_weight,
                    }
                )

        thresholds: list[float] = []
        fitted: list[float] = []
        for block in blocks:
            value = clip_probability(float(block["value"]))
            for x in block["xs"]:
                thresholds.append(float(x))
                fitted.append(value)
        self.thresholds = thresholds
        self.fitted_values = fitted

    def predict(self, probability: float) -> float:
        if not self.thresholds or not self.fitted_values:
            raise RuntimeError("isotonic calibrator has not been fitted")
        x = clip_probability(probability)
        if x <= self.thresholds[0]:
            return self.fitted_values[0]
        if x >= self.thresholds[-1]:
            return self.fitted_values[-1]
        low = 0
        high = len(self.thresholds) - 1
        while high - low > 1:
            middle = (low + high) // 2
            if self.thresholds[middle] <= x:
                low = middle
            else:
                high = middle
        x0, x1 = self.thresholds[low], self.thresholds[high]
        y0, y1 = self.fitted_values[low], self.fitted_values[high]
        if x1 == x0:
            return y1
        fraction = (x - x0) / (x1 - x0)
        return clip_probability(y0 + fraction * (y1 - y0))

    def diagnostics(self) -> dict[str, object]:
        return {
            "n_thresholds": len(self.thresholds or []),
            "n_fitted_levels": len(set(self.fitted_values or [])),
            "thresholds": self.thresholds or [],
            "fitted_values": self.fitted_values or [],
            "out_of_bounds": "clip",
        }


@dataclass
class BetaCalibrator:
    """Monotone regularized beta calibration.

    The fitted map is sigmoid(c + a*z1 + b*z2), where z1 is standardized
    log(p), z2 is standardized -log(1-p), and a,b are constrained nonnegative.
    This is equivalent to the usual beta-calibration form up to positive
    feature rescaling and an intercept adjustment.
    """

    name: str = "beta"
    intercept: float = 0.0
    coefficient_log_p: float = 0.0
    coefficient_neg_log_one_minus_p: float = 0.0
    feature_means: tuple[float, float] = (0.0, 0.0)
    feature_stds: tuple[float, float] = (1.0, 1.0)
    iterations: int = 0
    converged: bool = False

    def fit(
        self,
        probabilities: Sequence[float],
        labels: Sequence[int],
        weights: Sequence[float],
    ) -> None:
        _validate_training_data(probabilities, labels, weights)
        raw_features = [_beta_features(value) for value in probabilities]
        first = [row[0] for row in raw_features]
        second = [row[1] for row in raw_features]
        mean_first = weighted_mean(first, weights)
        mean_second = weighted_mean(second, weights)
        std_first = weighted_std(first, weights, mean_first)
        std_second = weighted_std(second, weights, mean_second)
        self.feature_means = (mean_first, mean_second)
        self.feature_stds = (std_first, std_second)
        xs = [
            (
                (row[0] - mean_first) / max(std_first, EPS),
                (row[1] - mean_second) / max(std_second, EPS),
            )
            for row in raw_features
        ]

        prior = weighted_mean([float(label) for label in labels], weights)
        params = [logit(prior), 0.5, 0.5]
        previous_loss = _beta_loss(params, xs, labels, weights)
        for iteration in range(1, MAX_ITERS + 1):
            gradient = [0.0, 0.0, 0.0]
            hessian = [[0.0] * 3 for _ in range(3)]
            for (x1, x2), label, weight in zip(xs, labels, weights):
                design = (1.0, x1, x2)
                fitted = sigmoid(sum(p * x for p, x in zip(params, design)))
                diff = weight * (fitted - label)
                curvature = weight * fitted * (1.0 - fitted)
                for row in range(3):
                    gradient[row] += diff * design[row]
                    for column in range(3):
                        hessian[row][column] += (
                            curvature * design[row] * design[column]
                        )
            for index in (1, 2):
                gradient[index] += 2.0 * L2 * params[index]
                hessian[index][index] += 2.0 * L2

            # A nonnegative coefficient at zero with positive gradient is an
            # active constraint: the unconstrained descent direction would be
            # negative. Remove it from the Newton system and optimize the
            # remaining free parameters.
            free = [0] + [
                index
                for index in (1, 2)
                if not (params[index] <= 1e-12 and gradient[index] >= 0.0)
            ]
            projected_gradient = [
                gradient[index]
                for index in free
            ]
            if max(abs(value) for value in projected_gradient) < 1e-8:
                self.iterations = iteration
                self.converged = True
                break
            reduced_hessian = [
                [hessian[row][column] for column in free]
                for row in free
            ]
            reduced_step = _solve_linear_system(
                reduced_hessian,
                projected_gradient,
            )
            if reduced_step is None:
                break
            step = [0.0, 0.0, 0.0]
            for index, value in zip(free, reduced_step):
                step[index] = value
            accepted = False
            scale = 1.0
            candidate = params
            candidate_loss = previous_loss
            while scale >= 1e-8:
                candidate = [
                    params[0] - scale * step[0],
                    max(0.0, params[1] - scale * step[1]),
                    max(0.0, params[2] - scale * step[2]),
                ]
                candidate_loss = _beta_loss(candidate, xs, labels, weights)
                if candidate_loss <= previous_loss + 1e-12:
                    accepted = True
                    break
                scale *= 0.5
            if not accepted:
                break
            change = max(abs(new - old) for new, old in zip(candidate, params))
            params = candidate
            previous_loss = candidate_loss
            self.iterations = iteration
            if change < 1e-8:
                self.converged = True
                break

        self.intercept = params[0]
        self.coefficient_log_p = params[1]
        self.coefficient_neg_log_one_minus_p = params[2]

    def predict(self, probability: float) -> float:
        raw_first, raw_second = _beta_features(probability)
        first = (
            raw_first - self.feature_means[0]
        ) / max(self.feature_stds[0], EPS)
        second = (
            raw_second - self.feature_means[1]
        ) / max(self.feature_stds[1], EPS)
        linear = (
            self.intercept
            + self.coefficient_log_p * first
            + self.coefficient_neg_log_one_minus_p * second
        )
        return clip_probability(sigmoid(linear))

    def diagnostics(self) -> dict[str, object]:
        return {
            "intercept": self.intercept,
            "coefficient_log_p": self.coefficient_log_p,
            "coefficient_neg_log_one_minus_p": (
                self.coefficient_neg_log_one_minus_p
            ),
            "feature_means": list(self.feature_means),
            "feature_stds": list(self.feature_stds),
            "monotone": True,
            "l2_slopes": L2,
            "iterations": self.iterations,
            "converged": self.converged,
        }


def make_calibrator(name: str) -> Calibrator:
    if name == "platt":
        return PlattCalibrator()
    if name == "isotonic":
        return IsotonicCalibrator()
    if name == "beta":
        return BetaCalibrator()
    raise ValueError(f"unknown calibrator: {name}")


def _validate_training_data(
    probabilities: Sequence[float],
    labels: Sequence[int],
    weights: Sequence[float],
) -> None:
    if not probabilities:
        raise ValueError("calibrator training data is empty")
    if not (len(probabilities) == len(labels) == len(weights)):
        raise ValueError("probabilities, labels, and weights must have equal length")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("calibration labels must be binary")
    if any(weight < 0.0 for weight in weights) or sum(weights) <= 0.0:
        raise ValueError("calibration weights must be nonnegative with positive total")


def _beta_features(probability: float) -> tuple[float, float]:
    p = clip_probability(probability)
    return math.log(p), -math.log1p(-p)


def _beta_loss(
    params: Sequence[float],
    features: Sequence[tuple[float, float]],
    labels: Sequence[int],
    weights: Sequence[float],
) -> float:
    loss = L2 * (params[1] ** 2 + params[2] ** 2)
    for (x1, x2), label, weight in zip(features, labels, weights):
        linear = params[0] + params[1] * x1 + params[2] * x2
        if linear >= 0.0:
            log_one_plus_exp = linear + math.log1p(math.exp(-linear))
        else:
            log_one_plus_exp = math.log1p(math.exp(linear))
        loss += weight * (log_one_plus_exp - label * linear)
    return loss


def _solve_linear_system(
    matrix: Sequence[Sequence[float]],
    vector: Sequence[float],
) -> list[float] | None:
    size = len(vector)
    if size == 0 or len(matrix) != size:
        return None
    augmented = [
        [float(matrix[row][column]) for column in range(size)]
        + [float(vector[row])]
        for row in range(size)
    ]
    for column in range(size):
        pivot = max(
            range(column, size),
            key=lambda row: abs(augmented[row][column]),
        )
        if abs(augmented[pivot][column]) < 1e-18:
            return None
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        augmented[column] = [value / pivot_value for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                current - factor * pivot_current
                for current, pivot_current in zip(
                    augmented[row],
                    augmented[column],
                )
            ]
    return [augmented[row][size] for row in range(size)]
