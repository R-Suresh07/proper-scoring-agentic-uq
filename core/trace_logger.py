"""JSONL trace logger utilities."""

import json
import os
from typing import Any, Dict


def get_trace_path(config: Dict[str, Any], filename: str = "episodes.jsonl") -> str:
    trace_dir = config["output"]["trace_dir"]
    return os.path.join(trace_dir, filename)


def append_trace(trace: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False) + "\n")


def get_meta_path(trace_path: str) -> str:
    base, _ = os.path.splitext(trace_path)
    return f"{base}.meta.json"


def _read_json_object(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            return loaded
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    return {}


def _deep_merge_dicts(existing: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(existing)
    for key, value in incoming.items():
        existing_value = merged.get(key)
        if isinstance(existing_value, dict) and isinstance(value, dict):
            merged[key] = _deep_merge_dicts(existing_value, value)
        else:
            merged[key] = value
    return merged


def write_run_meta(meta: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    existing_meta = _read_json_object(path) if os.path.exists(path) else {}
    merged_meta = _deep_merge_dicts(existing_meta, meta)

    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(merged_meta, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)
