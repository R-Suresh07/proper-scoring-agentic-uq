"""Rebuild the uncensored Tau2 calibration input from cached raw forecasts.

Run from the repository root before Experiments 2/2b. No API calls are made.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rebuttal.alternative_calibrator_sensitivity.experiment import (
    cross_fit, make_two_group_folds, read_episodes,
)

DEFAULT_INPUT = Path("outputs/traces/gemma4-31b/auq_uam_tau2_all_gemma_4_31b.predictors.jsonl")
DEFAULT_OUTPUT = Path("outputs/traces/gemma4-31b/tau2_complete.predictors.jsonl")


def prepare(input_path: Path, output_path: Path) -> dict:
    episodes = read_episodes(input_path, predictor_name="verbal_confidences_raw",
                             group_field="task_id", group_map=None)
    folds = make_two_group_folds(episodes)
    predictions, diagnostics = cross_fit(episodes, folds)
    base_rate = sum(ep.y for ep in episodes) / len(episodes)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for ep in episodes:
            source = ep.source_row
            keys = sorted(source["predictors"]["verbal_confidences_raw"]["values"], key=int)
            row = {k: source[k] for k in ("dataset_name", "task_id", "episode_id", "model_name", "mode") if k in source}
            row["outcome"] = {k: v for k, v in source["outcome"].items() if k in {
                "Y", "run_success", "stop_reason", "censor_flag", "termination_step", "total_steps",
            }}
            row["predictors"] = {
                name: {"values": dict(zip(keys, values)), "scale": "probability_success"}
                for name, values in (
                    ("verbal_confidences_raw", ep.raw),
                    ("verbal_confidences_platt_split", predictions["platt"][ep.episode_id]),
                    ("base_rate_constant", (base_rate,) * len(keys)),
                )
            }
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    provenance = {
        "source": input_path.as_posix(), "output": output_path.as_posix(),
        "n_uncensored": len(episodes), "n_distinct_tasks": len({ep.group_id for ep in episodes}),
        "successes": sum(ep.y for ep in episodes), "base_rate": base_rate,
        "calibration": "refit on uncensored cohort only; two-fold held-out Platt; linear-front weights",
        "fold_by_task": folds, "platt_diagnostics": diagnostics["platt"],
    }
    output_path.with_suffix(".provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = prepare(args.input, args.output)
    print(f"uncensored={result['n_uncensored']}, successes={result['successes']}, output={args.output}")


if __name__ == "__main__":
    main()
