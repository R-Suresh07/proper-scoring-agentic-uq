"""Runner utilities for ALFWorld episode execution."""

from __future__ import annotations

import json
import os
import random
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from benchmarks.alfworld.auq_episode import run_auq_uam_alfworld_episode
from benchmarks.alfworld.loader import load_alfworld_tasks
from benchmarks.alfworld.react_episode import run_react_alfworld_episode
from core.trace_logger import append_trace, get_meta_path, get_trace_path, write_run_meta
from runners._runner_common import load_config


def _load_existing_task_ids(trace_path: str) -> set:
    task_ids = set()
    if not os.path.exists(trace_path):
        return task_ids

    with open(trace_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            task_id = row.get("task_id")
            if isinstance(task_id, str) and task_id:
                task_ids.add(task_id)
    return task_ids


def _task_key(task: Dict[str, Any]) -> str:
    raw = task.get("task_id", task.get("id"))
    if not raw:
        raise ValueError("ALFWorld task must contain task_id")
    return str(raw)


def _resolve_target_n(config: Dict[str, Any], n_tasks_override: int) -> int:
    if n_tasks_override > 0:
        return int(n_tasks_override)
    return int(config["dataset"].get("n_tasks", 0))


def _sample_tasks_monte_carlo(
    tasks: List[Dict[str, Any]],
    target_n: int,
    seed: int,
) -> List[Dict[str, Any]]:
    if target_n <= 0 or target_n >= len(tasks):
        return list(tasks)

    rng = random.Random(seed)
    sampled = list(tasks)
    rng.shuffle(sampled)
    sampled = sampled[:target_n]
    sampled.sort(key=_task_key)
    return sampled


def _sample_tasks(
    tasks: List[Dict[str, Any]],
    config: Dict[str, Any],
    n_tasks_override: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    dataset_seed = int(config["dataset"].get("seed", 42))
    target_n = _resolve_target_n(config, n_tasks_override)
    selected = _sample_tasks_monte_carlo(tasks, target_n=target_n, seed=dataset_seed)

    return selected, {
        "requested_mode": "monte_carlo",
        "effective_mode": (
            "all"
            if target_n <= 0 or target_n >= len(tasks)
            else "monte_carlo"
        ),
        "seed": dataset_seed,
        "target_n": target_n,
        "available_n": len(tasks),
        "selected_n": len(selected),
    }


def _extract_score(trace: Dict[str, Any]) -> Optional[float]:
    score = trace.get("benchmark_score")
    if isinstance(score, (int, float)):
        return float(score)
    benchmark_result = trace.get("benchmark_result")
    if isinstance(benchmark_result, dict):
        score_val = benchmark_result.get("score")
        if isinstance(score_val, (int, float)):
            return float(score_val)
    return None


def _build_episode_exception_trace(
    *,
    mode_name: str,
    task: Dict[str, Any],
    config: Dict[str, Any],
    error: Exception,
    wallclock_seconds: float,
) -> Dict[str, Any]:
    task_id = _task_key(task)
    error_text = f"{type(error).__name__}: {error}"
    step_error_text = f"error: {error_text}"
    return {
        "dataset_name": config["dataset"].get("name", "alfworld"),
        "benchmark_name": "alfworld",
        "split_name": task.get("split_name", "valid_unseen"),
        "alfworld_task_id": task_id,
        "task_id": task_id,
        "episode_id": f"{mode_name}_{task_id.replace('/', '_')}",
        "model_name": config["model"]["name"],
        "mode": mode_name,
        "prompt_template_version": config["agent"].get("prompt_template_version", "v1"),
        "max_steps": int(config["agent"]["max_steps"]),
        "final_outcome_Y": 0,
        "run_success": False,
        "predicted_answer": None,
        "gold_answer": None,
        "stop_reason": "episode_exception",
        "censor_flag": True,
        "termination_step": 0,
        "total_steps": 1,
        "completion_tokens_total": 0,
        "wallclock_seconds": round(float(wallclock_seconds), 6),
        "task_type": task.get("task_type"),
        "task_desc": task.get("task_desc"),
        "game_file": task.get("game_file"),
        "benchmark_result": {
            "exception_type": type(error).__name__,
            "exception_message": str(error),
        },
        "benchmark_reward": None,
        "benchmark_score": None,
        "error": error_text,
        "steps": [
            {
                "step_id": 0,
                "observation_text": step_error_text,
                "tool_result_raw": step_error_text,
                "tool_error_flag": True,
                "parse_error": False,
                "timestamp": datetime.now(timezone.utc)
                .isoformat()
                .replace("+00:00", "Z"),
            }
        ],
    }


def _run_mode(
    mode_name: str,
    run_episode_fn: Any,
    config_path: str,
    n_tasks_override: int = 0,
    trace_filename: Optional[str] = None,
    concurrency: int = 1,
    resume_existing: bool = False,
    progress_every: int = 5,
) -> None:
    load_dotenv(dotenv_path=".env")
    run_started_utc = datetime.now(timezone.utc)

    config = load_config(config_path)
    dataset_cfg = config.setdefault("dataset", {})
    dataset_cfg["split_name"] = str(
        dataset_cfg.get("split_name", dataset_cfg.get("split", "valid_unseen"))
    )

    all_tasks = load_alfworld_tasks(config)
    selected_tasks, sampling_meta = _sample_tasks(
        tasks=all_tasks,
        config=config,
        n_tasks_override=n_tasks_override,
    )

    task_map = {_task_key(task): task for task in selected_tasks}
    selected_ids = list(task_map.keys())
    print(
        f"[{mode_name}] task sampling: effective={sampling_meta['effective_mode']}, "
        f"selected={sampling_meta['selected_n']}/{sampling_meta['available_n']} "
        f"(target={sampling_meta['target_n']})"
    )

    resolved_trace_filename = trace_filename or config["output"].get("trace_filename", "episodes.jsonl")
    trace_path = get_trace_path(config, filename=resolved_trace_filename)
    meta_path = get_meta_path(trace_path)
    reset_file_on_start = bool(config["output"].get("reset_file_on_start", False))
    skipped_existing_count = 0

    if resume_existing:
        existing_ids = _load_existing_task_ids(trace_path)
        if existing_ids:
            before = len(selected_ids)
            selected_ids = [task_id for task_id in selected_ids if task_id not in existing_ids]
            skipped_existing_count = before - len(selected_ids)
            print(
                f"[{mode_name}] resume mode: "
                f"found {len(existing_ids)} existing rows; skipping {skipped_existing_count} task(s)."
            )
        if reset_file_on_start:
            print(f"[{mode_name}] resume mode: ignoring reset_file_on_start=true to preserve existing trace.")
            reset_file_on_start = False

    if reset_file_on_start and os.path.exists(trace_path):
        os.remove(trace_path)
    if reset_file_on_start and os.path.exists(meta_path):
        os.remove(meta_path)

    os.makedirs(os.path.dirname(trace_path), exist_ok=True)

    total = len(selected_ids)
    traces: List[Dict[str, Any]] = []
    progress_interval = max(1, int(progress_every))
    requested_concurrency = max(1, int(concurrency))
    worker_count = max(1, min(requested_concurrency, max(1, total)))

    if worker_count == 1:
        for idx, task_id in enumerate(selected_ids, start=1):
            task = task_map[task_id]
            started = time.time()
            try:
                trace = run_episode_fn(task, config)
            except Exception as exc:
                print(
                    f"[{mode_name}] episode crashed for task={task_id}: "
                    f"{type(exc).__name__}: {exc}"
                )
                trace = _build_episode_exception_trace(
                    mode_name=mode_name,
                    task=task,
                    config=config,
                    error=exc,
                    wallclock_seconds=time.time() - started,
                )
            append_trace(trace, trace_path)
            traces.append(trace)

            if idx % progress_interval == 0 or idx == total:
                scores = [s for s in (_extract_score(t) for t in traces) if s is not None]
                avg_score = (sum(scores) / len(scores)) if scores else 0.0
                print(f"[{mode_name}] completed {idx}/{total}; running avg_score={avg_score:.3f}")
    else:
        semaphore = threading.BoundedSemaphore(worker_count)

        def _run_one(order_idx: int, task_id: str):
            with semaphore:
                task = task_map[task_id]
                started = time.time()
                try:
                    trace = run_episode_fn(task, config)
                except Exception as exc:
                    print(
                        f"[{mode_name}] episode crashed for task={task_id}: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    trace = _build_episode_exception_trace(
                        mode_name=mode_name,
                        task=task,
                        config=config,
                        error=exc,
                        wallclock_seconds=time.time() - started,
                    )
            return order_idx, task_id, trace

        completed = 0
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(_run_one, idx, task_id)
                for idx, task_id in enumerate(selected_ids, start=1)
            ]
            pending = set(futures)
            last_progress_ts = time.time()
            stall_notice_every_sec = 30.0

            while pending:
                done, pending = wait(
                    pending,
                    timeout=stall_notice_every_sec,
                    return_when=FIRST_COMPLETED,
                )

                if not done:
                    stalled_for = time.time() - last_progress_ts
                    print(
                        f"[{mode_name}] waiting... no completed episode for {stalled_for:.0f}s; "
                        f"in_flight={len(pending)}"
                    )
                    continue

                for future in done:
                    _, _, trace = future.result()
                    append_trace(trace, trace_path)
                    traces.append(trace)
                    completed += 1
                    last_progress_ts = time.time()

                    if completed % progress_interval == 0 or completed == total:
                        scores = [s for s in (_extract_score(t) for t in traces) if s is not None]
                        avg_score = (sum(scores) / len(scores)) if scores else 0.0
                        print(
                            f"[{mode_name}] completed {completed}/{total}; "
                            f"running avg_score={avg_score:.3f}"
                        )

    stop_reason_counts: Dict[str, int] = {}
    for trace in traces:
        stop_reason = str(trace.get("stop_reason") or "unknown")
        stop_reason_counts[stop_reason] = stop_reason_counts.get(stop_reason, 0) + 1

    run_success_count = sum(
        1
        for t in traces
        if bool(t.get("run_success", t.get("stop_reason") == "benchmark_terminated"))
    )
    parse_error_count = sum(1 for t in traces if t.get("stop_reason") == "parse_error")
    action_error_count = sum(1 for t in traces if t.get("stop_reason") == "action_error")
    episode_exception_count = sum(
        1 for t in traces if t.get("stop_reason") == "episode_exception"
    )
    max_steps_count = sum(1 for t in traces if str(t.get("stop_reason")) == "max_steps")
    terminated_count = sum(1 for t in traces if t.get("stop_reason") == "benchmark_terminated")
    env_terminated_count = sum(1 for t in traces if t.get("stop_reason") == "env_terminated")
    outcome_sum = sum(int(t.get("final_outcome_Y", 0)) for t in traces)
    scores = [s for s in (_extract_score(t) for t in traces) if s is not None]
    avg_score = (sum(scores) / len(scores)) if scores else None
    avg_total_steps_all = (
        sum(float(t.get("total_steps", 0)) for t in traces) / len(traces)
        if traces
        else None
    )

    meta = {
        "mode": mode_name,
        "config_path": config_path,
        "trace_path": trace_path,
        "model_name": config["model"]["name"],
        "dataset_name": config["dataset"].get("name", "alfworld"),
        "benchmark_name": "alfworld",
        "split_name": dataset_cfg.get("split_name", "valid_unseen"),
        "task_sampling_requested_mode": sampling_meta["requested_mode"],
        "task_sampling_effective_mode": sampling_meta["effective_mode"],
        "task_sampling_seed": sampling_meta["seed"],
        "task_sampling_target_n": sampling_meta["target_n"],
        "task_sampling_selected_n": sampling_meta["selected_n"],
        "task_sampling_available_n": sampling_meta["available_n"],
        "run_started_utc": run_started_utc.isoformat().replace("+00:00", "Z"),
        "run_completed_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "requested_concurrency": requested_concurrency,
        "effective_concurrency": worker_count,
        "concurrency": worker_count,
        "resume_existing": bool(resume_existing),
        "skipped_existing_count": int(skipped_existing_count),
        "episodes_total": len(traces),
        "run_success_count": run_success_count,
        "run_success_rate": (run_success_count / len(traces)) if traces else None,
        "terminated_count": terminated_count,
        "env_terminated_count": env_terminated_count,
        "parse_error_count": parse_error_count,
        "action_error_count": action_error_count,
        "episode_exception_count": episode_exception_count,
        "max_steps_count": max_steps_count,
        "stop_reason_counts": stop_reason_counts,
        "final_outcome_sum": outcome_sum,
        "final_outcome_rate": (outcome_sum / len(traces)) if traces else None,
        "avg_score": avg_score,
        "avg_total_steps_all": avg_total_steps_all,
    }
    write_run_meta(meta, meta_path)

    print(f"[{mode_name}] done. wrote {total} episodes to {trace_path}")
    print(f"[{mode_name}] summary meta saved to {meta_path}")


def run_react_alfworld_mode(
    config_path: str,
    n_tasks_override: int = 0,
    trace_filename: Optional[str] = None,
    concurrency: int = 1,
    resume_existing: bool = False,
    progress_every: int = 5,
) -> None:
    _run_mode(
        mode_name="react_alfworld",
        run_episode_fn=run_react_alfworld_episode,
        config_path=config_path,
        n_tasks_override=n_tasks_override,
        trace_filename=trace_filename,
        concurrency=concurrency,
        resume_existing=resume_existing,
        progress_every=progress_every,
    )


def run_auq_uam_alfworld_mode(
    config_path: str,
    n_tasks_override: int = 0,
    trace_filename: Optional[str] = None,
    concurrency: int = 1,
    resume_existing: bool = False,
    progress_every: int = 5,
) -> None:
    _run_mode(
        mode_name="auq_uam_alfworld",
        run_episode_fn=run_auq_uam_alfworld_episode,
        config_path=config_path,
        n_tasks_override=n_tasks_override,
        trace_filename=trace_filename,
        concurrency=concurrency,
        resume_existing=resume_existing,
        progress_every=progress_every,
    )
