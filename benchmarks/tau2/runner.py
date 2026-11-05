"""Runner utilities for tau2 episode execution."""

from __future__ import annotations

import json
import os
import random
import shutil
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from benchmarks.tau2.auq_episode import run_auq_uam_tau2_episode
from benchmarks.tau2.loader import load_tau2_tasks
from benchmarks.tau2.react_episode import run_react_tau2_episode
from core.trace_logger import append_trace, get_meta_path, get_trace_path, write_run_meta
from runners._runner_common import load_config

TAU2_ALL_DOMAINS = ("airline", "retail", "telecom")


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


def _load_trace_rows(trace_path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(trace_path):
        return rows

    with open(trace_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _write_trace_rows(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def _collect_parse_error_task_ids(rows: List[Dict[str, Any]]) -> List[str]:
    ids: List[str] = []
    seen = set()
    for row in rows:
        if row.get("stop_reason") != "parse_error":
            continue
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            continue
        if task_id in seen:
            continue
        seen.add(task_id)
        ids.append(task_id)
    return ids


def _task_key(task: Any) -> str:
    if isinstance(task, dict) and "_tau2_run_task_id" in task:
        return str(task["_tau2_run_task_id"])
    if hasattr(task, "id"):
        return str(task.id)
    if isinstance(task, dict) and "id" in task:
        return str(task["id"])
    raise ValueError("tau2 task must contain an id")


def _task_split_id(task: Any) -> str:
    if hasattr(task, "id"):
        return str(task.id)
    if isinstance(task, dict) and "id" in task:
        return str(task["id"])
    raise ValueError("tau2 task must contain an id")


def _task_domain(task: Any) -> str:
    if isinstance(task, dict) and "_tau2_domain" in task:
        return str(task["_tau2_domain"])
    return "unknown"


def _resolve_target_n(config: Dict[str, Any], n_tasks_override: int) -> int:
    if n_tasks_override > 0:
        return int(n_tasks_override)
    return int(config["dataset"].get("n_tasks", 0))


def _resolve_domain_targets_from_config(
    config: Dict[str, Any],
    ordered_domains: List[str],
) -> Optional[Dict[str, int]]:
    dataset_cfg = config.get("dataset", {})
    key_map = {domain: f"n_{domain}" for domain in ordered_domains}
    if not any(key in dataset_cfg for key in key_map.values()):
        return None

    domain_targets: Dict[str, int] = {}
    for domain in ordered_domains:
        key = key_map[domain]
        raw_value = dataset_cfg.get(key, 0)
        try:
            value = int(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"dataset.{key} must be an integer (got {raw_value!r})"
            ) from exc
        if value < 0:
            raise ValueError(f"dataset.{key} must be >= 0 (got {value})")
        domain_targets[domain] = value
    return domain_targets


def _allocate_even_counts(
    stratum_sizes: Dict[str, int],
    target_n: int,
    rng: random.Random,
) -> Dict[str, int]:
    names = list(stratum_sizes.keys())
    tie_break_order = list(names)
    rng.shuffle(tie_break_order)
    tie_break_rank = {name: idx for idx, name in enumerate(tie_break_order)}

    allocation = {name: 0 for name in names}
    for _ in range(target_n):
        eligible = [name for name in names if allocation[name] < stratum_sizes[name]]
        if not eligible:
            break
        min_count = min(allocation[name] for name in eligible)
        candidates = [name for name in eligible if allocation[name] == min_count]
        chosen = min(candidates, key=lambda name: tie_break_rank[name])
        allocation[chosen] += 1
    return allocation


def _sample_domain_tasks_monte_carlo(
    tasks: List[Any],
    target_n: int,
    seed: int,
) -> List[Any]:
    if target_n <= 0 or target_n >= len(tasks):
        return list(tasks)

    rng = random.Random(seed)
    ordered_tasks = list(tasks)
    rng.shuffle(ordered_tasks)
    return ordered_tasks[:target_n]


def _wrap_domain_task(task: Any, domain: str) -> Dict[str, Any]:
    task_id = _task_split_id(task)
    return {
        "id": task_id,
        "_tau2_domain": str(domain),
        "_tau2_run_task_id": f"{domain}::{task_id}",
    }


def _sample_tasks_all_domains(
    domain_to_tasks: Dict[str, List[Any]],
    config: Dict[str, Any],
    n_tasks_override: int,
) -> Tuple[List[Any], Dict[str, Any]]:
    ordered_domains = sorted(domain_to_tasks.keys())
    all_tasks = [task for domain in ordered_domains for task in domain_to_tasks[domain]]
    total_available = len(all_tasks)
    dataset_seed = int(config["dataset"].get("seed", 42))
    domain_available = {domain: len(domain_to_tasks[domain]) for domain in ordered_domains}
    configured_domain_targets = (
        None
        if n_tasks_override > 0
        else _resolve_domain_targets_from_config(config, ordered_domains)
    )

    use_configured_domain_targets = configured_domain_targets is not None
    if use_configured_domain_targets:
        requested_domain_targets = dict(configured_domain_targets)
        requested_total = sum(requested_domain_targets.values())
        if requested_total <= 0:
            raise ValueError(
                "Configured per-domain counts sum to 0. "
                "Set dataset.n_airline/n_retail/n_telecom to positive values."
            )
        domain_targets = {
            domain: min(requested_domain_targets[domain], domain_available[domain])
            for domain in ordered_domains
        }
        target_n = requested_total
    else:
        target_n = _resolve_target_n(config, n_tasks_override)
        requested_domain_targets = None
        if target_n <= 0 or target_n >= total_available:
            selected = [
                _wrap_domain_task(task, domain)
                for domain in ordered_domains
                for task in domain_to_tasks[domain]
            ]
            return selected, {
                "requested_mode": "monte_carlo",
                "effective_mode": "all",
                "seed": dataset_seed,
                "target_n": target_n,
                "available_n": total_available,
                "selected_n": len(selected),
                "domain_available": domain_available,
                "domain_selected": domain_available,
                "domain_target_requested": None,
                "domain_target_effective": dict(domain_available),
                "domain_sampling_strategy": "equal",
            }

        rng = random.Random(dataset_seed)
        domain_targets = _allocate_even_counts(domain_available, target_n, rng)

    selected_wrapped: List[Any] = []
    for domain_idx, domain in enumerate(ordered_domains):
        domain_tasks = domain_to_tasks[domain]
        domain_target = int(domain_targets.get(domain, 0))
        if domain_target <= 0:
            continue

        sampled_domain_tasks = _sample_domain_tasks_monte_carlo(
            tasks=domain_tasks,
            target_n=domain_target,
            seed=dataset_seed + ((domain_idx + 1) * 10007),
        )
        selected_wrapped.extend(_wrap_domain_task(task, domain) for task in sampled_domain_tasks)

    random.Random(dataset_seed).shuffle(selected_wrapped)
    domain_selected = {domain: int(domain_targets.get(domain, 0)) for domain in ordered_domains}
    return selected_wrapped, {
        "requested_mode": "monte_carlo",
        "effective_mode": (
            "configured_domain_monte_carlo"
            if use_configured_domain_targets
            else "equal_domain_monte_carlo"
        ),
        "seed": dataset_seed,
        "target_n": target_n,
        "available_n": total_available,
        "selected_n": len(selected_wrapped),
        "domain_available": domain_available,
        "domain_selected": domain_selected,
        "domain_target_requested": requested_domain_targets,
        "domain_target_effective": dict(domain_targets),
        "domain_sampling_strategy": (
            "configured" if use_configured_domain_targets else "equal"
        ),
    }


def _extract_reward(trace: Dict[str, Any]) -> Optional[float]:
    reward = trace.get("benchmark_reward")
    if isinstance(reward, (int, float)):
        return float(reward)
    benchmark_result = trace.get("benchmark_result")
    if isinstance(benchmark_result, dict):
        reward_val = benchmark_result.get("reward")
        if isinstance(reward_val, (int, float)):
            return float(reward_val)
    return None


def _build_episode_exception_trace(
    *,
    mode_name: str,
    task: Any,
    config: Dict[str, Any],
    task_split_name: str,
    error: Exception,
    wallclock_seconds: float,
) -> Dict[str, Any]:
    tau2_task_id = _task_split_id(task)
    run_task_id = _task_key(task)
    domain = _task_domain(task)
    error_text = f"{type(error).__name__}: {error}"
    step_error_text = f"error: {error_text}"
    return {
        "dataset_name": config["dataset"].get("name", "tau2"),
        "benchmark_name": "tau2",
        "domain": domain,
        "task_split_name": task_split_name,
        "tau2_task_id": tau2_task_id,
        "task_id": run_task_id,
        "episode_id": f"{mode_name}_{domain}_{str(run_task_id).replace(':', '_')}",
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
        "tau2_termination_reason": None,
        "benchmark_result": {
            "exception_type": type(error).__name__,
            "exception_message": str(error),
        },
        "benchmark_reward": None,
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
    retry_parse_errors: bool = False,
    progress_every: int = 5,
) -> None:
    load_dotenv(dotenv_path=".env")
    run_started_utc = datetime.now(timezone.utc)

    config = load_config(config_path)
    dataset_cfg = config.setdefault("dataset", {})
    dataset_cfg["domain"] = "all"
    task_split_name = str(dataset_cfg.get("task_split_name", "base") or "base")
    dataset_cfg["task_split_name"] = task_split_name

    domain_to_tasks = {
        domain_name: load_tau2_tasks(domain=domain_name, task_split_name=task_split_name)
        for domain_name in TAU2_ALL_DOMAINS
    }
    selected_tasks, sampling_meta = _sample_tasks_all_domains(
        domain_to_tasks=domain_to_tasks,
        config=config,
        n_tasks_override=n_tasks_override,
    )
    all_tasks = [
        _wrap_domain_task(task, domain)
        for domain in sorted(domain_to_tasks.keys())
        for task in domain_to_tasks[domain]
    ]
    all_task_map = {_task_key(task): task for task in all_tasks}
    sampled_task_map = {_task_key(task): task for task in selected_tasks}
    task_map = sampled_task_map
    selected_ids = list(sampled_task_map.keys())
    print(
        f"[{mode_name}] task sampling: "
        f"effective={sampling_meta['effective_mode']}, "
        f"selected={sampling_meta['selected_n']}/{sampling_meta['available_n']} "
        f"(target={sampling_meta['target_n']})"
    )
    print(
        f"[{mode_name}] domain counts: "
        f"selected={sampling_meta['domain_selected']} "
        f"available={sampling_meta['domain_available']}"
    )

    resolved_trace_filename = trace_filename or config["output"].get("trace_filename", "episodes.jsonl")
    trace_path = get_trace_path(config, filename=resolved_trace_filename)
    meta_path = get_meta_path(trace_path)
    reset_file_on_start = bool(config["output"].get("reset_file_on_start", False))
    skipped_existing_count = 0
    retry_total_found = 0
    retry_missing_count = 0
    trace_rows_before_retry: List[Dict[str, Any]] = []

    if resume_existing and retry_parse_errors:
        raise ValueError("--resume_existing and --retry_parse_errors cannot be used together.")

    if retry_parse_errors:
        if not os.path.exists(trace_path):
            raise FileNotFoundError(
                f"[{mode_name}] retry mode requires an existing trace file: {trace_path}"
            )
        task_map = all_task_map
        trace_rows_before_retry = _load_trace_rows(trace_path)
        parse_error_ids = _collect_parse_error_task_ids(trace_rows_before_retry)
        retry_total_found = len(parse_error_ids)
        selected_ids = [task_id for task_id in parse_error_ids if task_id in task_map]
        if n_tasks_override > 0:
            selected_ids = selected_ids[:n_tasks_override]
        retry_missing_count = retry_total_found - len(selected_ids)
        print(
            f"[{mode_name}] retry parse errors mode: found {retry_total_found} parse-error task(s); "
            f"scheduled {len(selected_ids)} for retry."
        )
        if retry_missing_count > 0:
            print(
                f"[{mode_name}] retry parse errors mode: "
                f"skipping {retry_missing_count} missing task(s) not in current task split."
            )
        print(
            f"[{mode_name}] retry parse errors mode: using full task map "
            f"({len(all_task_map)} tasks in split={task_split_name})."
        )
        if reset_file_on_start:
            print(
                f"[{mode_name}] retry parse errors mode: ignoring reset_file_on_start=true "
                "to preserve existing trace."
            )
            reset_file_on_start = False
    elif resume_existing:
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
    write_incremental = not retry_parse_errors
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
                    task_split_name=task_split_name,
                    error=exc,
                    wallclock_seconds=time.time() - started,
                )
            if write_incremental:
                append_trace(trace, trace_path)
            traces.append(trace)

            if idx % progress_interval == 0 or idx == total:
                rewards = [r for r in (_extract_reward(t) for t in traces) if r is not None]
                avg_reward = (sum(rewards) / len(rewards)) if rewards else 0.0
                print(f"[{mode_name}] completed {idx}/{total}; running avg_reward={avg_reward:.3f}")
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
                        task_split_name=task_split_name,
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
                    if write_incremental:
                        append_trace(trace, trace_path)
                    traces.append(trace)
                    completed += 1
                    last_progress_ts = time.time()

                    if completed % progress_interval == 0 or completed == total:
                        rewards = [r for r in (_extract_reward(t) for t in traces) if r is not None]
                        avg_reward = (sum(rewards) / len(rewards)) if rewards else 0.0
                        print(
                            f"[{mode_name}] completed {completed}/{total}; "
                            f"running avg_reward={avg_reward:.3f}"
                        )

    retry_replaced_rows = 0
    if retry_parse_errors:
        replacements = {
            trace["task_id"]: trace
            for trace in traces
            if isinstance(trace.get("task_id"), str) and trace.get("task_id")
        }
        if replacements:
            backup_path = f"{trace_path}.bak.{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
            shutil.copy2(trace_path, backup_path)

            updated_rows: List[Dict[str, Any]] = []
            for row in trace_rows_before_retry:
                task_id = row.get("task_id")
                if isinstance(task_id, str) and task_id in replacements:
                    updated_rows.append(replacements[task_id])
                    retry_replaced_rows += 1
                else:
                    updated_rows.append(row)

            _write_trace_rows(trace_path, updated_rows)
            print(
                f"[{mode_name}] retry parse errors mode: replaced {retry_replaced_rows} row(s) "
                f"in place; backup saved to {backup_path}"
            )

    summary_traces = _load_trace_rows(trace_path) if retry_parse_errors else traces

    terminated_count = sum(
        1 for t in summary_traces if t.get("stop_reason") == "benchmark_terminated"
    )
    stop_reason_counts: Dict[str, int] = {}
    for trace in summary_traces:
        stop_reason = str(trace.get("stop_reason") or "unknown")
        stop_reason_counts[stop_reason] = stop_reason_counts.get(stop_reason, 0) + 1
    run_success_count = sum(
        1
        for t in summary_traces
        if bool(t.get("run_success", t.get("stop_reason") == "benchmark_terminated"))
    )
    parse_error_count = sum(1 for t in summary_traces if t.get("stop_reason") == "parse_error")
    tool_error_count = sum(1 for t in summary_traces if t.get("stop_reason") == "tool_error")
    action_error_count = sum(1 for t in summary_traces if t.get("stop_reason") == "action_error")
    episode_exception_count = sum(
        1 for t in summary_traces if t.get("stop_reason") == "episode_exception"
    )
    max_steps_count = sum(
        1
        for t in summary_traces
        if str(t.get("stop_reason")) in {"max_steps", "tau2_max_steps"}
    )
    outcome_sum = sum(int(t.get("final_outcome_Y", 0)) for t in summary_traces)
    rewards = [r for r in (_extract_reward(t) for t in summary_traces) if r is not None]
    avg_reward = (sum(rewards) / len(rewards)) if rewards else None
    avg_total_steps_all = (
        sum(float(t.get("total_steps", 0)) for t in summary_traces) / len(summary_traces)
        if summary_traces
        else None
    )

    meta = {
        "mode": mode_name,
        "config_path": config_path,
        "trace_path": trace_path,
        "model_name": config["model"]["name"],
        "dataset_name": config["dataset"].get("name", "tau2"),
        "benchmark_name": "tau2",
        "domain": "all",
        "domains": list(TAU2_ALL_DOMAINS),
        "task_sampling_requested_mode": sampling_meta["requested_mode"],
        "task_sampling_effective_mode": sampling_meta["effective_mode"],
        "task_sampling_seed": sampling_meta["seed"],
        "task_sampling_target_n": sampling_meta["target_n"],
        "task_sampling_selected_n": sampling_meta["selected_n"],
        "task_sampling_available_n": sampling_meta["available_n"],
        "task_sampling_domain_strategy": sampling_meta.get("domain_sampling_strategy"),
        "task_sampling_domain_available": sampling_meta.get("domain_available", {}),
        "task_sampling_domain_selected": sampling_meta.get("domain_selected", {}),
        "task_sampling_domain_target_requested": sampling_meta.get(
            "domain_target_requested"
        ),
        "task_sampling_domain_target_effective": sampling_meta.get(
            "domain_target_effective"
        ),
        "run_started_utc": run_started_utc.isoformat().replace("+00:00", "Z"),
        "run_completed_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "requested_concurrency": requested_concurrency,
        "effective_concurrency": worker_count,
        "concurrency": worker_count,
        "resume_existing": bool(resume_existing),
        "retry_parse_errors": bool(retry_parse_errors),
        "retry_parse_errors_total_found": int(retry_total_found),
        "retry_parse_errors_missing_count": int(retry_missing_count),
        "retry_parse_errors_replaced_rows": int(retry_replaced_rows),
        "skipped_existing_count": int(skipped_existing_count),
        "episodes_total": len(summary_traces),
        "run_success_count": run_success_count,
        "run_success_rate": (run_success_count / len(summary_traces)) if summary_traces else None,
        "terminated_count": terminated_count,
        "parse_error_count": parse_error_count,
        "tool_error_count": tool_error_count,
        "action_error_count": action_error_count,
        "episode_exception_count": episode_exception_count,
        "max_steps_count": max_steps_count,
        "stop_reason_counts": stop_reason_counts,
        "final_outcome_sum": outcome_sum,
        "final_outcome_rate": (outcome_sum / len(summary_traces)) if summary_traces else None,
        "avg_reward": avg_reward,
        "avg_total_steps_all": avg_total_steps_all,
    }
    write_run_meta(meta, meta_path)

    if retry_parse_errors:
        print(
            f"[{mode_name}] done. retried {total} parse-error episode(s); "
            f"rewrote {retry_replaced_rows} row(s) in {trace_path}"
        )
    else:
        print(f"[{mode_name}] done. wrote {total} episodes to {trace_path}")
    print(f"[{mode_name}] summary meta saved to {meta_path}")


def run_react_tau2_mode(
    config_path: str,
    n_tasks_override: int = 0,
    trace_filename: Optional[str] = None,
    concurrency: int = 1,
    resume_existing: bool = False,
    retry_parse_errors: bool = False,
    progress_every: int = 5,
) -> None:
    _run_mode(
        mode_name="react_tau2",
        run_episode_fn=run_react_tau2_episode,
        config_path=config_path,
        n_tasks_override=n_tasks_override,
        trace_filename=trace_filename,
        concurrency=concurrency,
        resume_existing=resume_existing,
        retry_parse_errors=retry_parse_errors,
        progress_every=progress_every,
    )


def run_auq_uam_tau2_mode(
    config_path: str,
    n_tasks_override: int = 0,
    trace_filename: Optional[str] = None,
    concurrency: int = 1,
    resume_existing: bool = False,
    retry_parse_errors: bool = False,
    progress_every: int = 5,
) -> None:
    _run_mode(
        mode_name="auq_uam_tau2",
        run_episode_fn=run_auq_uam_tau2_episode,
        config_path=config_path,
        n_tasks_override=n_tasks_override,
        trace_filename=trace_filename,
        concurrency=concurrency,
        resume_existing=resume_existing,
        retry_parse_errors=retry_parse_errors,
        progress_every=progress_every,
    )
