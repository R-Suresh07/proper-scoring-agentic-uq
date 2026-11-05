"""HotpotQA dataset loader with optional local materialization."""

from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, List

from datasets import load_dataset


Task = Dict[str, Any]


def _item_to_task(idx: int, item: Dict[str, Any]) -> Task:
    raw_id = item.get("id")
    task_id = str(raw_id).strip() if raw_id is not None else ""
    if not task_id:
        task_id = f"hotpot_{idx:05d}"

    return {
        "task_id": task_id,
        "question": str(item.get("question", "")).strip(),
        "gold_answer": str(item.get("answer", "")).strip(),
        "type": item.get("type"),
        "level": item.get("level"),
        "supporting_facts": item.get("supporting_facts"),
        "context": item.get("context"),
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
                        "task_id": str(item["task_id"]).strip() or f"hotpot_{idx:05d}",
                        "question": str(item["question"]).strip(),
                        "gold_answer": str(item["gold_answer"]).strip(),
                        "type": item.get("type"),
                        "level": item.get("level"),
                        "supporting_facts": item.get("supporting_facts"),
                        "context": item.get("context"),
                    }
                )
            elif isinstance(item, dict):
                tasks.append(_item_to_task(idx, item))
    return tasks


def _load_tasks_from_local_json(local_path: str) -> List[Task]:
    with open(local_path, "r", encoding="utf-8") as f:
        loaded = json.load(f)

    if isinstance(loaded, dict):
        if isinstance(loaded.get("data"), list):
            rows = loaded["data"]
        else:
            raise ValueError(f"{local_path}: expected top-level list or object with `data` list")
    elif isinstance(loaded, list):
        rows = loaded
    else:
        raise ValueError(f"{local_path}: expected JSON array")

    tasks: List[Task] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        if {"task_id", "question", "gold_answer"} <= set(row):
            tasks.append(
                {
                    "task_id": str(row["task_id"]).strip() or f"hotpot_{idx:05d}",
                    "question": str(row["question"]).strip(),
                    "gold_answer": str(row["gold_answer"]).strip(),
                    "type": row.get("type"),
                    "level": row.get("level"),
                    "supporting_facts": row.get("supporting_facts"),
                    "context": row.get("context"),
                }
            )
        else:
            tasks.append(_item_to_task(idx, row))
    return tasks


def _load_tasks_from_local(local_path: str) -> List[Task]:
    ext = os.path.splitext(local_path)[1].lower()
    if ext == ".json":
        return _load_tasks_from_local_json(local_path)
    return _load_tasks_from_local_jsonl(local_path)


def _write_tasks_to_jsonl(local_path: str, rows: List[Task]) -> None:
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    with open(local_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def materialize_hotpotqa_local(config: Dict[str, Any], force: bool = False) -> str:
    """Download HotpotQA and persist a repo-local JSONL cache."""
    dataset_cfg = config.get("dataset", {})
    source = dataset_cfg.get("source", "hotpotqa/hotpot_qa")
    config_name = dataset_cfg.get("config_name", "fullwiki")
    split = dataset_cfg.get("split", "validation")
    local_path = dataset_cfg.get("local_path", "datasets/hotpotqa/dev_fullwiki.jsonl")
    n_tasks = int(dataset_cfg.get("n_tasks", 2000))
    seed = int(dataset_cfg.get("seed", 42))
    sampled_only = bool(dataset_cfg.get("local_store_sampled_only", False))

    if os.path.exists(local_path) and not force:
        existing = _load_tasks_from_local(local_path)
        if not sampled_only or len(existing) == n_tasks:
            return local_path

    if config_name:
        ds = load_dataset(source, config_name, split=split)
    else:
        ds = load_dataset(source, split=split)
    full_tasks = [_item_to_task(idx, dict(item)) for idx, item in enumerate(ds)]

    if sampled_only:
        sample_n = min(n_tasks, len(full_tasks))
        rng = random.Random(seed)
        local_tasks = rng.sample(full_tasks, sample_n)
    else:
        local_tasks = full_tasks

    _write_tasks_to_jsonl(local_path, local_tasks)
    return local_path


def load_hotpotqa(config: Dict[str, Any]) -> List[Task]:
    """Load HotpotQA with local cache preferred."""
    dataset_cfg = config.get("dataset", {})
    source = dataset_cfg.get("source", "hotpotqa/hotpot_qa")
    config_name = dataset_cfg.get("config_name", "fullwiki")
    split = dataset_cfg.get("split", "validation")
    local_path = dataset_cfg.get("local_path", "datasets/hotpotqa/dev_fullwiki.jsonl")
    prefer_local = bool(dataset_cfg.get("prefer_local", True))
    materialize_local_if_missing = bool(dataset_cfg.get("materialize_local_if_missing", True))

    if prefer_local and os.path.exists(local_path):
        return _load_tasks_from_local(local_path)

    if prefer_local and materialize_local_if_missing:
        materialize_hotpotqa_local(config, force=False)
        return _load_tasks_from_local(local_path)

    if config_name:
        ds = load_dataset(source, config_name, split=split)
    else:
        ds = load_dataset(source, split=split)
    return [_item_to_task(idx, dict(item)) for idx, item in enumerate(ds)]

