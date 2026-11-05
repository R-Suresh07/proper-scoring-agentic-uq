"""Shared runner helpers."""

import argparse
import json
import shutil
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import os
from typing import Any, Dict, List, Optional

import yaml
from dotenv import load_dotenv

from core.episode_loop import run_episode
from core.trace_logger import append_trace, get_meta_path, get_trace_path, write_run_meta
from data.dataset_loader import load_tasks
from data.stratified_split import get_or_create_split


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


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


def run_mode(
    mode: str,
    config_path: str,
    n_tasks_override: int = 0,
    trace_filename: Optional[str] = None,
    concurrency: int = 10,
    resume_existing: bool = False,
    retry_parse_errors: bool = False,
    progress_every: int = 10,
) -> None:
    load_dotenv(dotenv_path=".env")
    run_started_utc = datetime.now(timezone.utc)

    config = load_config(config_path)

    tasks = load_tasks(config)
    task_map = {task["task_id"]: task for task in tasks}

    resolved_trace_filename = trace_filename or config["output"].get("trace_filename", "episodes.jsonl")
    trace_path = get_trace_path(config, filename=resolved_trace_filename)
    meta_path = get_meta_path(trace_path)
    reset_file_on_start = bool(config["output"].get("reset_file_on_start", False))
    skipped_existing_count = 0
    trace_rows_before_retry: List[Dict[str, Any]] = []
    parse_error_total_in_trace = 0

    if resume_existing and retry_parse_errors:
        raise ValueError("--resume_existing and --retry_parse_errors cannot be used together.")

    if retry_parse_errors:
        if not os.path.exists(trace_path):
            raise FileNotFoundError(
                f"[{mode}] retry mode requires an existing trace file: {trace_path}"
            )
        trace_rows_before_retry = _load_trace_rows(trace_path)
        parse_error_ids = _collect_parse_error_task_ids(trace_rows_before_retry)
        parse_error_total_in_trace = len(parse_error_ids)
        selected_ids = [task_id for task_id in parse_error_ids if task_id in task_map]
        if n_tasks_override > 0:
            selected_ids = selected_ids[:n_tasks_override]
        missing = parse_error_total_in_trace - len(selected_ids)
        print(
            f"[{mode}] retry parse errors mode: found {parse_error_total_in_trace} parse-error task(s); "
            f"scheduled {len(selected_ids)} for retry."
        )
        if missing > 0:
            print(f"[{mode}] retry parse errors mode: skipping {missing} missing task(s) not in dataset.")
        if reset_file_on_start:
            print(
                f"[{mode}] retry parse errors mode: ignoring reset_file_on_start=true "
                "to preserve existing trace."
            )
            reset_file_on_start = False
    else:
        sampled_ids = get_or_create_split(tasks, config)
        selected_ids = [task_id for task_id in sampled_ids if task_id in task_map]
        if n_tasks_override > 0:
            selected_ids = selected_ids[:n_tasks_override]

    if resume_existing:
        existing_ids = _load_existing_task_ids(trace_path)
        if existing_ids:
            before = len(selected_ids)
            selected_ids = [task_id for task_id in selected_ids if task_id not in existing_ids]
            skipped_existing_count = before - len(selected_ids)
            print(
                f"[{mode}] resume mode: found {len(existing_ids)} existing rows; "
                f"skipping {skipped_existing_count} task(s)."
            )
        if reset_file_on_start:
            print(f"[{mode}] resume mode: ignoring reset_file_on_start=true to preserve existing trace.")
            reset_file_on_start = False

    if reset_file_on_start and os.path.exists(trace_path):
        os.remove(trace_path)
    if reset_file_on_start and os.path.exists(meta_path):
        os.remove(meta_path)

    os.makedirs(os.path.dirname(trace_path), exist_ok=True)

    total = len(selected_ids)
    correct = 0
    progress_interval = max(1, int(progress_every))
    requested_concurrency = max(1, int(concurrency))
    worker_count = max(1, min(requested_concurrency, max(1, total)))
    traces: List[Dict[str, Any]] = []
    write_incremental = not retry_parse_errors

    if worker_count == 1:
        for idx, task_id in enumerate(selected_ids, start=1):
            trace = run_episode(task_map[task_id], config, mode=mode)
            if write_incremental:
                append_trace(trace, trace_path)
            correct += int(trace.get("final_outcome_Y", 0))
            traces.append(trace)

            if idx % progress_interval == 0 or idx == total:
                print(f"[{mode}] completed {idx}/{total}; running accuracy={correct / idx:.3f}")
    else:
        semaphore = threading.BoundedSemaphore(worker_count)

        def _run_one(order_idx: int, task_id: str):
            with semaphore:
                trace = run_episode(task_map[task_id], config, mode=mode)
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
                        f"[{mode}] waiting... no completed episode for {stalled_for:.0f}s; "
                        f"in_flight={len(pending)}"
                    )
                    continue

                for future in done:
                    _, _, trace = future.result()
                    if write_incremental:
                        append_trace(trace, trace_path)
                    correct += int(trace.get("final_outcome_Y", 0))
                    completed += 1
                    traces.append(trace)
                    last_progress_ts = time.time()

                    if completed % progress_interval == 0 or completed == total:
                        print(
                            f"[{mode}] completed {completed}/{total}; "
                            f"running accuracy={correct / completed:.3f}"
                        )

    replaced_rows_count = 0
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
                    replaced_rows_count += 1
                else:
                    updated_rows.append(row)

            _write_trace_rows(trace_path, updated_rows)
            print(
                f"[{mode}] retry parse errors mode: replaced {replaced_rows_count} row(s) "
                f"in place; backup saved to {backup_path}"
            )

    summary_traces = _load_trace_rows(trace_path) if retry_parse_errors else traces

    finished = [t for t in summary_traces if t.get("stop_reason") == "finish"]
    run_success_count = sum(
        1 for t in summary_traces if bool(t.get("run_success", t.get("stop_reason") == "finish"))
    )
    parse_error_count = sum(1 for t in summary_traces if t.get("stop_reason") == "parse_error")
    max_steps_count = sum(1 for t in summary_traces if t.get("stop_reason") == "max_steps")
    finished_count = len(finished)
    uncensored_correct = sum(int(t.get("final_outcome_Y", 0)) for t in finished)
    uncensored_accuracy = (
        (uncensored_correct / finished_count) if finished_count > 0 else None
    )
    max_steps_rows = [t for t in summary_traces if t.get("stop_reason") == "max_steps"]
    max_steps_avg_total_steps = (
        sum(float(t.get("total_steps", 0)) for t in max_steps_rows) / len(max_steps_rows)
        if max_steps_rows
        else None
    )
    avg_total_steps_all = (
        sum(float(t.get("total_steps", 0)) for t in summary_traces) / len(summary_traces)
        if summary_traces
        else None
    )
    finished_answer_em_values = [
        float(t.get("answer_em"))
        for t in finished
        if isinstance(t, dict) and t.get("answer_em") is not None
    ]
    finished_answer_f1_values = [
        float(t.get("answer_f1"))
        for t in finished
        if isinstance(t, dict) and t.get("answer_f1") is not None
    ]
    finished_answer_em_mean = (
        sum(finished_answer_em_values) / len(finished_answer_em_values)
        if finished_answer_em_values
        else None
    )
    finished_answer_f1_mean = (
        sum(finished_answer_f1_values) / len(finished_answer_f1_values)
        if finished_answer_f1_values
        else None
    )

    meta = {
        "mode": mode,
        "config_path": config_path,
        "trace_path": trace_path,
        "model_name": config["model"]["name"],
        "dataset_name": config["dataset"]["name"],
        "run_started_utc": run_started_utc.isoformat().replace("+00:00", "Z"),
        "run_completed_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "requested_concurrency": requested_concurrency,
        "effective_concurrency": worker_count,
        "concurrency": worker_count,
        "resume_existing": bool(resume_existing),
        "retry_parse_errors": bool(retry_parse_errors),
        "retry_parse_errors_total_found": int(parse_error_total_in_trace),
        "retry_parse_errors_replaced_rows": int(replaced_rows_count),
        "skipped_existing_count": int(skipped_existing_count),
        "episodes_total": len(summary_traces),
        "run_success_count": run_success_count,
        "run_success_rate": (run_success_count / len(summary_traces)) if summary_traces else None,
        "finished_count": finished_count,
        "parse_error_count": parse_error_count,
        "max_steps_count": max_steps_count,
        "uncensored_accuracy": uncensored_accuracy,
        "finished_answer_em_mean": finished_answer_em_mean,
        "finished_answer_f1_mean": finished_answer_f1_mean,
        "uncensored_correct_count": uncensored_correct,
        "uncensored_total_count": finished_count,
        "max_steps_avg_total_steps": max_steps_avg_total_steps,
        "avg_total_steps_all": avg_total_steps_all,
    }
    write_run_meta(meta, meta_path)

    print(f"[{mode}] done. wrote {total} episodes to {trace_path}")
    print(f"[{mode}] summary meta saved to {meta_path}")


def build_cli(
    description: str,
    default_config: str,
    allow_retry_parse_errors: bool = False,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        type=str,
        default=default_config,
        help="Path to YAML config",
    )
    parser.add_argument(
        "--n_tasks",
        type=int,
        default=0,
        help="Override number of tasks to run (0 = use config)",
    )
    parser.add_argument(
        "--trace_filename",
        type=str,
        default=None,
        help=(
            "Optional output JSONL filename inside trace_dir. "
            "If omitted, uses config output.trace_filename."
        ),
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="Number of concurrent episodes to run (default: 10, 1 = serial)",
    )
    parser.add_argument(
        "--resume_existing",
        action="store_true",
        help=(
            "Resume into existing trace file by skipping task_ids already present in that JSONL. "
            "Automatically ignores output.reset_file_on_start."
        ),
    )
    if allow_retry_parse_errors:
        parser.add_argument(
            "--retry_parse_errors",
            action="store_true",
            help=(
                "Rerun only task_ids currently marked with stop_reason=parse_error in the target "
                "trace and update those rows in-place (no append). Cannot be combined with "
                "--resume_existing."
            ),
        )
    parser.add_argument(
        "--progress_every",
        type=int,
        default=10,
        help="Print progress every N completed episodes (default: 10).",
    )
    return parser
