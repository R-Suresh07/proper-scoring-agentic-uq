"""Dataset dispatch helpers for runner modes."""

from __future__ import annotations

from typing import Any, Dict, List

from data.hotpotqa import load_hotpotqa
from data.strategyqa import load_strategyqa


Task = Dict[str, Any]


def load_tasks(config: Dict[str, Any]) -> List[Task]:
    dataset_cfg = config.get("dataset") or {}
    dataset_name = str(dataset_cfg.get("name", "")).strip().lower()

    if dataset_name == "strategyqa":
        return load_strategyqa(config)
    if dataset_name == "hotpotqa":
        return load_hotpotqa(config)

    raise ValueError(
        f"Unsupported dataset '{dataset_name}'. Expected one of: strategyqa, hotpotqa."
    )

