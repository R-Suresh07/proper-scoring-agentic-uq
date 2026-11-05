"""StrategyQA dataset loader with local-first sampled materialization."""

import json
import os
import random
from typing import Any, Dict, List

from datasets import load_dataset


Task = Dict[str, Any]


def _item_to_task(idx: int, item: Dict[str, Any]) -> Task:
    answer = item.get("answer")
    if isinstance(answer, str):
        gold = answer.lower().strip()
        gold_answer = "yes" if gold == "yes" else "no"
    else:
        gold_answer = "yes" if bool(answer) else "no"

    return {
        "task_id": f"stratqa_{idx:04d}",
        "question": item["question"],
        "gold_answer": gold_answer,
        "decomposition": item.get("decomposition", []),
    }


def _load_tasks_from_local_jsonl(local_path: str) -> List[Task]:
    tasks: List[Task] = []
    with open(local_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, dict) and {"task_id", "question", "gold_answer"} <= set(item):
                tasks.append(
                    {
                        "task_id": str(item["task_id"]),
                        "question": item["question"],
                        "gold_answer": "yes"
                        if str(item["gold_answer"]).lower().strip() == "yes"
                        else "no",
                        "decomposition": item.get("decomposition", []),
                    }
                )
            else:
                tasks.append(_item_to_task(idx, item))
    return tasks


def _write_tasks_to_jsonl(local_path: str, rows: List[Task]) -> None:
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    with open(local_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def materialize_strategyqa_local(config: Dict[str, Any], force: bool = False) -> str:
    """Download StrategyQA once and persist a repo-local sampled JSONL."""
    dataset_cfg = config.get("dataset", {})
    source = dataset_cfg.get("source", "wics/strategy-qa")
    split = dataset_cfg.get("split", "test")
    local_path = dataset_cfg.get(
        "local_path", "datasets/strategyqa/monte_carlo_300_seed42.jsonl"
    )
    n_tasks = int(dataset_cfg.get("n_tasks", 300))
    sampling_method = str(dataset_cfg.get("sampling_method", "monte_carlo")).lower()
    seed = int(dataset_cfg.get("seed", 42))
    sampled_only = bool(dataset_cfg.get("local_store_sampled_only", True))

    if os.path.exists(local_path) and not force:
        existing = _load_tasks_from_local_jsonl(local_path)
        if not sampled_only or len(existing) == n_tasks:
            return local_path

    ds = load_dataset(source, split=split)
    full_tasks = [_item_to_task(idx, dict(item)) for idx, item in enumerate(ds)]

    if sampled_only:
        if sampling_method != "monte_carlo":
            raise ValueError(
                f"Unsupported sampling_method for local materialization: {sampling_method}"
            )
        sample_n = min(n_tasks, len(full_tasks))
        rng = random.Random(seed)
        local_tasks = rng.sample(full_tasks, sample_n)
    else:
        local_tasks = full_tasks

    _write_tasks_to_jsonl(local_path, local_tasks)
    return local_path


def load_strategyqa(config: Dict[str, Any]) -> List[Task]:
    """Load StrategyQA with repo-local cache preferred.

    Returns items with:
      - task_id
      - question
      - gold_answer ("yes" | "no")
      - decomposition
    """
    dataset_cfg = config.get("dataset", {})
    source = dataset_cfg.get("source", "wics/strategy-qa")
    split = dataset_cfg.get("split", "test")
    local_path = dataset_cfg.get(
        "local_path", "datasets/strategyqa/monte_carlo_300_seed42.jsonl"
    )
    prefer_local = bool(dataset_cfg.get("prefer_local", True))
    materialize_local_if_missing = bool(
        dataset_cfg.get("materialize_local_if_missing", True)
    )

    if prefer_local and os.path.exists(local_path):
        return _load_tasks_from_local_jsonl(local_path)

    if prefer_local and materialize_local_if_missing:
        materialize_strategyqa_local(config, force=False)
        return _load_tasks_from_local_jsonl(local_path)

    ds = load_dataset(source, split=split)
    return [_item_to_task(idx, dict(item)) for idx, item in enumerate(ds)]
