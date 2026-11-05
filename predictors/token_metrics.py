"""Token probability and entropy predictor extraction."""

import math
from typing import Any, Dict


ENTROPY_NORMALIZATION_K = 5
ENTROPY_NORMALIZER = math.log(ENTROPY_NORMALIZATION_K)
RAW_CONFIDENCE_SCALE = "raw_confidence_proxy"
INTENDED_DIRECTION = "higher means more confident / lower risk"

PREDICTOR_SPECS = {
    "action_span_tokenprob_confidence_raw": {
        "source_field": "action_span_token_probability_mean",
        "kind": "token_probability",
    },
    "action_span_shannon_entropy_mean_raw": {
        "source_field": "action_span_shannon_entropy_mean",
        "kind": "entropy_confidence",
    },
    "completion_token_probability_mean_raw": {
        "source_field": "completion_token_probability_mean",
        "kind": "token_probability",
    },
    "completion_entropy_confidence_raw": {
        "source_field": "completion_shannon_entropy_mean",
        "kind": "entropy_confidence",
    },
}
PREDICTOR_FIELDS = tuple(PREDICTOR_SPECS)


def _is_entropy_field(field_name: str) -> bool:
    return PREDICTOR_SPECS[field_name]["kind"] == "entropy_confidence"


def _transform_value(field_name: str, value: Any) -> float | None:
    if value is None:
        return None

    raw_value = float(value)
    if _is_entropy_field(field_name):
        return 1.0 - (raw_value / ENTROPY_NORMALIZER)
    return raw_value


def extract_field(trace: Dict[str, Any], field_name: str) -> Dict[str, Any]:
    """Map each step_id to a scalar token metric from that step."""
    values: Dict[str, float | None] = {}
    spec = PREDICTOR_SPECS[field_name]
    source_field = spec["source_field"]

    for idx, step in enumerate(trace.get("steps") or []):
        if not isinstance(step, dict):
            continue

        raw_step_id = step.get("step_id", idx)
        step_id = str(raw_step_id)
        value = step.get(source_field)
        values[step_id] = _transform_value(field_name, value)

    is_entropy = _is_entropy_field(field_name)
    transform = "1 - H / ln(5)" if is_entropy else "mean chosen-token probability"
    return {
        "values": values,
        "scale": RAW_CONFIDENCE_SCALE,
        "metadata": {
            "source_field": source_field,
            "scale": RAW_CONFIDENCE_SCALE,
            "transform": transform,
            "intended_direction": INTENDED_DIRECTION,
            **(
                {
                    "raw_scale": "mean_shannon_entropy",
                    "K": ENTROPY_NORMALIZATION_K,
                }
                if is_entropy
                else {}
            ),
        },
    }


def make_extractor(field_name: str):
    def extract(trace: Dict[str, Any]) -> Dict[str, Any]:
        return extract_field(trace, field_name)

    return extract
