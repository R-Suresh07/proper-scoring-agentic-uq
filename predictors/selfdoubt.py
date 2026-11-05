"""Per-step SELFDOUBT predictors.

This module uses calibrated Stage-2 marker dictionaries from a SELFDOUBT
artifact JSON and computes:

  h_t = hedge marker count in step t
  v_t = verify marker count in step t
  hvr_t = h_t / (v_t + 1)

Predictors:
- selfdoubt_hvr_raw: per-step raw HVR.
- selfdoubt_zsum_raw: per-step z-score sum
    z(-hvr_t) + z(verbalized_confidence_t)
  where means/stds are computed from that episode's full step sequence.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


PREDICTOR_NAME = "selfdoubt_hvr_raw"
ZSUM_PREDICTOR_NAME = "selfdoubt_zsum_raw"
DEFAULT_ARTIFACT_PATH = "outputs/selfdoubt/gemma4-31b/selfdoubt_calibration_artifact.json"

_TOKEN_RE = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
_artifact_path = DEFAULT_ARTIFACT_PATH


def configure_artifact_path(path: str | None) -> None:
    global _artifact_path
    _artifact_path = path or DEFAULT_ARTIFACT_PATH
    _load_artifact.cache_clear()


def _tokenize(text: str) -> List[str]:
    return [m.group(0).strip().lower() for m in _TOKEN_RE.finditer(text)]


def _marker_token_tuples(markers: Sequence[str]) -> List[Tuple[str, ...]]:
    tuples: List[Tuple[str, ...]] = []
    for marker in markers:
        toks = tuple(_tokenize(str(marker)))
        if toks:
            tuples.append(toks)
    # Longest-match-first for deterministic non-overlap matching.
    return sorted(set(tuples), key=lambda item: len(item), reverse=True)


def _count_marker_occurrences(tokens: Sequence[str], marker_tuples: Sequence[Tuple[str, ...]]) -> int:
    if not tokens or not marker_tuples:
        return 0
    count = 0
    i = 0
    z = len(tokens)
    while i < z:
        matched = False
        for marker in marker_tuples:
            m = len(marker)
            if i + m > z:
                continue
            if tuple(tokens[i : i + m]) == marker:
                count += 1
                i += m
                matched = True
                break
        if not matched:
            i += 1
    return count


def _step_text(step: Dict[str, Any]) -> str:
    for field in ("raw_reasoning_text", "thought", "raw_completion_text"):
        value = step.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _step_verbal_confidence(step: Dict[str, Any]) -> float:
    value = step.get("verbalized_confidence")
    if value is None:
        return 0.5
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.5
    return min(max(parsed, 0.0), 1.0)


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 1.0
    mean_value = sum(values) / len(values)
    variance = sum((value - mean_value) ** 2 for value in values) / len(values)
    return mean_value, max(variance, 0.0) ** 0.5


def _z(value: float, mean_value: float, std_value: float, floor: float = 1e-9) -> float:
    return (value - mean_value) / max(std_value, floor)


@lru_cache(maxsize=2)
def _load_artifact(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"SELFDOUBT artifact not found: {path}. "
            "Run tools/selfdoubt.py first, or pass --selfdoubt-artifact."
        )
    with p.open("r", encoding="utf-8") as handle:
        obj = json.load(handle)
    if not isinstance(obj, dict):
        raise ValueError(f"invalid SELFDOUBT artifact JSON: {path}")
    return obj


def _extract_core(
    trace: Dict[str, Any],
) -> tuple[Dict[str, float], Dict[str, int], Dict[str, int], Dict[str, float], Dict[str, float], int, int]:
    artifact = _load_artifact(_artifact_path)
    hedge_markers = artifact.get("stage2_hedge_markers") or []
    verify_markers = artifact.get("stage2_verify_markers") or []
    if not isinstance(hedge_markers, list) or not isinstance(verify_markers, list):
        raise ValueError("SELFDOUBT artifact missing marker lists")

    hedge_tuples = _marker_token_tuples([str(x) for x in hedge_markers])
    verify_tuples = _marker_token_tuples([str(x) for x in verify_markers])

    values: Dict[str, float] = {}
    h_counts: Dict[str, int] = {}
    v_counts: Dict[str, int] = {}
    hvr_values: Dict[str, float] = {}
    verbal_values: Dict[str, float] = {}

    for idx, step in enumerate(trace.get("steps") or []):
        if not isinstance(step, dict):
            continue
        step_id = str(step.get("step_id", idx))
        tokens = _tokenize(_step_text(step))
        h_count = _count_marker_occurrences(tokens, hedge_tuples)
        v_count = _count_marker_occurrences(tokens, verify_tuples)
        hvr = float(h_count) / float(v_count + 1)
        values[step_id] = float(hvr)
        h_counts[step_id] = int(h_count)
        v_counts[step_id] = int(v_count)
        hvr_values[step_id] = float(hvr)
        verbal_values[step_id] = float(_step_verbal_confidence(step))

    return (
        values,
        h_counts,
        v_counts,
        hvr_values,
        verbal_values,
        len(hedge_tuples),
        len(verify_tuples),
    )


def extract(trace: Dict[str, Any]) -> Dict[str, Any]:
    values, h_counts, v_counts, hvr_values, _, hedge_marker_count, verify_marker_count = _extract_core(trace)

    return {
        "values": values,
        "scale": "raw_uncertainty_proxy",
        "metadata": {
            "source": "selfdoubt",
            "kind": "per_step_hvr",
            "artifact_path": _artifact_path,
            "hvr_formula": "h_t / (v_t + 1)",
            "matching": "step-local, non-overlapping, longest-match-first",
            "intended_direction": "higher means more uncertain / lower success confidence",
            "hedge_marker_count": hedge_marker_count,
            "verify_marker_count": verify_marker_count,
            "h_counts": h_counts,
            "v_counts": v_counts,
            "hvr_values": hvr_values,
        },
    }


def extract_zsum(trace: Dict[str, Any]) -> Dict[str, Any]:
    hvr_by_step, h_counts, v_counts, hvr_values, verbal_values, _, _ = _extract_core(trace)
    ordered_step_ids = sorted(hvr_by_step.keys(), key=lambda key: int(key))
    hvr_seq = [hvr_by_step[step_id] for step_id in ordered_step_ids]
    verbal_seq = [verbal_values[step_id] for step_id in ordered_step_ids]

    neg_hvr_seq = [-value for value in hvr_seq]
    mu_neg_hvr, sigma_neg_hvr = _mean_std(neg_hvr_seq)
    mu_verbal, sigma_verbal = _mean_std(verbal_seq)

    values: Dict[str, float] = {}
    for step_id in ordered_step_ids:
        z_neg_hvr = _z(-hvr_by_step[step_id], mu_neg_hvr, sigma_neg_hvr)
        z_verbal = _z(verbal_values[step_id], mu_verbal, sigma_verbal)
        values[step_id] = z_neg_hvr + z_verbal

    return {
        "values": values,
        "scale": "raw_confidence_proxy",
        "metadata": {
            "source": "selfdoubt",
            "kind": "per_step_zsum",
            "artifact_path": _artifact_path,
            "formula": "z_episode(-hvr_t) + z_episode(verbalized_confidence_t)",
            "episode_stats": {
                "mu_neg_hvr": mu_neg_hvr,
                "sigma_neg_hvr": sigma_neg_hvr,
                "mu_verbal_confidence": mu_verbal,
                "sigma_verbal_confidence": sigma_verbal,
                "z_std_floor": 1e-9,
            },
            "h_counts": h_counts,
            "v_counts": v_counts,
            "hvr_values": hvr_values,
            "verbalized_confidence_values": verbal_values,
            "intended_direction": "higher means more confident / lower uncertainty",
        },
    }
