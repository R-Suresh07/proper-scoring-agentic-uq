"""Static global base-rate predictor."""

from typing import Any, Dict, List


PREDICTOR_NAME = "base_rate_constant"


def _effective_y(trace: Dict[str, Any]) -> int:
    if bool(trace.get("censor_flag")):
        return 0

    y = trace.get("final_outcome_Y")
    if y not in (0, 1, False, True):
        raise ValueError(f"{trace.get('episode_id')}: final_outcome_Y must be 0 or 1")
    return int(y)


def _step_values(trace: Dict[str, Any], value: float) -> Dict[str, float]:
    values: Dict[str, float] = {}
    for idx, step in enumerate(trace.get("steps") or []):
        if not isinstance(step, dict):
            continue
        values[str(step.get("step_id", idx))] = value
    return values


def extract_all(traces: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Return episode_id -> static global base-rate predictor payload."""
    predictors_by_episode: Dict[str, Dict[str, Any]] = {}
    labels = [_effective_y(trace) for trace in traces]
    if not labels:
        return predictors_by_episode

    base_rate = sum(labels) / len(labels)
    metadata = {
        "kind": "constant_base_rate",
        "fitting": "global_in_sample_base_rate",
        "base_rate": float(base_rate),
        "note": "Same F_t at every step and every trajectory; ignores trajectory content.",
    }

    for trace in traces:
        episode_id = trace.get("episode_id")
        if episode_id is None:
            continue
        predictors_by_episode[str(episode_id)] = {
            "values": _step_values(trace, float(base_rate)),
            "scale": "probability",
            "metadata": metadata,
        }

    return predictors_by_episode
