"""Create/load a deterministic Monte Carlo sample split for StrategyQA."""

import json
import os
import random
from typing import Any, Dict, List


Task = Dict[str, Any]


def get_or_create_split(tasks: List[Task], config: Dict[str, Any]) -> List[str]:
    """Get split IDs from disk, or create a deterministic random sample and persist it."""
    dataset_cfg = config.get("dataset", {})
    path = dataset_cfg["sampled_ids_path"]
    rng = random.Random(dataset_cfg.get("seed", 42))
    n_tasks = int(dataset_cfg.get("n_tasks", 300))
    id_set = {t["task_id"] for t in tasks}

    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            ids = json.load(f)

        # Reuse only when it matches the requested sample budget and valid IDs.
        if (
            isinstance(ids, list)
            and len(ids) == n_tasks
            and all(isinstance(task_id, str) and task_id in id_set for task_id in ids)
        ):
            return ids

    sample_n = min(n_tasks, len(tasks))
    sampled = rng.sample(tasks, sample_n)

    ids = [t["task_id"] for t in sampled]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ids, f, indent=2)

    return ids
