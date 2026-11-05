"""Verbal confidence predictor extraction."""

from typing import Any, Dict


PREDICTOR_NAME = "verbal_confidences_raw"
AUQ_PREDICTOR_NAME = "auq"


def extract(trace: Dict[str, Any]) -> Dict[str, Any]:
    """Map each step_id to its verbalized_confidence value."""
    values: Dict[str, float | None] = {}

    for idx, step in enumerate(trace.get("steps") or []):
        if not isinstance(step, dict):
            continue

        raw_step_id = step.get("step_id", idx)
        step_id = str(raw_step_id)
        confidence = step.get("verbalized_confidence")
        values[step_id] = float(confidence) if confidence is not None else None

    return {
        "values": values,
        "scale": "probability_success",
    }


def extract_auq(trace: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize a trace's verbal confidence trajectory as AUQ scalars."""
    confidences = []

    for step in trace.get("steps") or []:
        if not isinstance(step, dict):
            continue
        confidence = step.get("verbalized_confidence")
        if confidence is not None:
            confidences.append(float(confidence))

    if not confidences:
        values = {
            "phi_min": None,
            "phi_avg": None,
            "phi_last": None,
        }
    else:
        values = {
            "phi_min": min(confidences),
            "phi_avg": sum(confidences) / len(confidences),
            "phi_last": confidences[-1],
        }

    return {
        "values": values,
        "scale": "probability_success",
        "metadata": {
            "source_field": "verbalized_confidence",
            "scope": "trajectory",
        },
    }
