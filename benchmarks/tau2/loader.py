"""Load tau2 tasks and domain environment handles."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from benchmarks.tau2.setup import Tau2SetupError, load_tau2_runtime, validate_tau2_domain


def load_tau2_tasks(domain: str, task_split_name: str = "base") -> List[Any]:
    """Load tau2 tasks for a domain and split."""
    runtime = load_tau2_runtime()
    domain_name = validate_tau2_domain(domain)
    split_name = str(task_split_name or "base")
    task_loader = runtime.registry.get_tasks_loader(domain_name)
    try:
        return list(task_loader(split_name))
    except FileNotFoundError as exc:
        raise Tau2SetupError(
            "tau2-bench data files are missing. "
            "Set TAU2_DATA_DIR to the tau2-bench data directory "
            "(for example: /path/to/tau2-bench/data)."
        ) from exc


def load_tau2_task_splits(domain: str) -> Optional[Dict[str, List[str]]]:
    """Load tau2 split definitions for a domain (for stratified sampling)."""
    runtime = load_tau2_runtime()
    domain_name = validate_tau2_domain(domain)
    split_loader = runtime.registry.get_task_splits_loader(domain_name)
    if split_loader is None:
        return None
    try:
        splits = split_loader()
    except FileNotFoundError as exc:
        raise Tau2SetupError(
            "tau2-bench split files are missing. "
            "Set TAU2_DATA_DIR to the tau2-bench data directory "
            "(for example: /path/to/tau2-bench/data)."
        ) from exc
    if not isinstance(splits, dict):
        return None
    normalized: Dict[str, List[str]] = {}
    for split_name, split_ids in splits.items():
        if not isinstance(split_name, str):
            continue
        if not isinstance(split_ids, list):
            continue
        normalized[split_name] = [str(task_id) for task_id in split_ids]
    return normalized or None


def build_tau2_domain_environment(domain: str) -> Any:
    """Build a fresh tau2 domain environment for tools/policy introspection."""
    runtime = load_tau2_runtime()
    domain_name = validate_tau2_domain(domain)
    env_constructor = runtime.registry.get_env_constructor(domain_name)
    return env_constructor(solo_mode=False)
