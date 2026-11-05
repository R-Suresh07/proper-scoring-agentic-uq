"""Load ALFWorld valid_unseen tasks."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Set

from benchmarks.alfworld.setup import resolve_alfworld_split_dir


SUPPORTED_ALFWORLD_SPLITS = {"valid_unseen"}
ALFWORLD_TASK_TYPES = {
    1: "pick_and_place_simple",
    2: "look_at_obj_in_light",
    3: "pick_clean_then_place_in_recep",
    4: "pick_heat_then_place_in_recep",
    5: "pick_cool_then_place_in_recep",
    6: "pick_two_obj_and_place",
}


def validate_alfworld_split(split_name: str) -> str:
    split_clean = str(split_name).strip().lower()
    if split_clean not in SUPPORTED_ALFWORLD_SPLITS:
        allowed = ", ".join(sorted(SUPPORTED_ALFWORLD_SPLITS))
        raise ValueError(
            f"Unsupported ALFWorld split '{split_name}'. Allowed (this benchmark mode): {allowed}"
        )
    return split_clean


def _resolve_allowed_task_type_names(raw_task_types: Any) -> Set[str]:
    if raw_task_types is None:
        return set(ALFWORLD_TASK_TYPES.values())
    if not isinstance(raw_task_types, list):
        raise ValueError("dataset.task_types must be a list of ints or task-type names")

    resolved: Set[str] = set()
    for item in raw_task_types:
        if isinstance(item, int):
            if item not in ALFWORLD_TASK_TYPES:
                allowed_ids = ", ".join(str(v) for v in sorted(ALFWORLD_TASK_TYPES))
                raise ValueError(
                    f"Unknown ALFWorld task type id {item}. Allowed ids: {allowed_ids}"
                )
            resolved.add(ALFWORLD_TASK_TYPES[item])
            continue

        item_text = str(item).strip()
        if not item_text:
            continue
        if item_text in ALFWORLD_TASK_TYPES.values():
            resolved.add(item_text)
            continue
        raise ValueError(
            f"Unknown ALFWorld task type '{item_text}'. "
            f"Allowed names: {sorted(ALFWORLD_TASK_TYPES.values())}"
        )

    if not resolved:
        raise ValueError("dataset.task_types resolved to an empty set")
    return resolved


def _extract_task_desc(traj_data: Dict[str, Any]) -> str | None:
    annotations = traj_data.get("turk_annotations")
    if not isinstance(annotations, dict):
        return None
    anns = annotations.get("anns")
    if not isinstance(anns, list) or not anns:
        return None
    first = anns[0]
    if not isinstance(first, dict):
        return None
    raw = first.get("task_desc")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def load_alfworld_tasks(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Load ALFWorld task records from valid_unseen split."""
    dataset_cfg = config.get("dataset", {})
    split_name = validate_alfworld_split(
        str(dataset_cfg.get("split_name", dataset_cfg.get("split", "valid_unseen")))
    )
    split_dir = resolve_alfworld_split_dir(
        split_name=split_name,
        split_path=dataset_cfg.get("split_path"),
        data_dir=dataset_cfg.get("data_dir"),
    )
    allowed_task_types = _resolve_allowed_task_type_names(dataset_cfg.get("task_types"))

    tasks: List[Dict[str, Any]] = []
    for root, _, files in os.walk(split_dir, topdown=False):
        if "traj_data.json" not in files or "game.tw-pddl" not in files:
            continue
        if "movable" in root or "Sliced" in root:
            continue

        traj_path = os.path.join(root, "traj_data.json")
        game_file = os.path.join(root, "game.tw-pddl")

        try:
            with open(traj_path, "r", encoding="utf-8") as f:
                traj_data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        task_type = str(traj_data.get("task_type") or "").strip()
        if task_type not in allowed_task_types:
            continue

        try:
            with open(game_file, "r", encoding="utf-8") as f:
                game_data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        if game_data.get("solvable") is not True:
            continue

        rel_dir = os.path.relpath(root, split_dir)
        task_id = rel_dir.replace(os.sep, "/")
        tasks.append(
            {
                "id": task_id,
                "task_id": task_id,
                "split_name": split_name,
                "split_dir": split_dir,
                "task_dir": root,
                "game_file": game_file,
                "traj_path": traj_path,
                "task_type": task_type,
                "task_desc": _extract_task_desc(traj_data),
            }
        )

    tasks.sort(key=lambda row: str(row["task_id"]))
    return tasks
