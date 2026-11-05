"""Continue selected max-step HotpotQA AUQ-UAM traces with multiple branches."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from dotenv import load_dotenv

# Allow direct script execution:
# `python runners/continue_hotpotqa_mcdropout.py ...`
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.episode_loop import (  # noqa: E402
    _parse_by_mode,
    _repair_message_for,
    _resolve_finish_mode,
    _resolve_search_backend,
    build_initial_messages,
    build_step_record,
)
from core.react_parser import classify_action  # noqa: E402
from core.trace_logger import append_trace, get_meta_path, write_run_meta  # noqa: E402
from data.dataset_loader import load_tasks  # noqa: E402
from evaluators.hotpotqa_metrics import exact_match, normalize_answer, token_f1  # noqa: E402
from models.openrouter_client import call_llm, populate_action_span_features  # noqa: E402
from runners._runner_common import load_config  # noqa: E402
from tools.strategyqa_es_search import build_tool_from_config  # noqa: E402
from tools.wiki_lookup import wiki_lookup  # noqa: E402
from tools.wiki_search import wiki_search  # noqa: E402


DEFAULT_CONFIG = "configs/gemma4-31b/auq_uam_hotpotqa_dev_fullwiki_2000.yaml"
DEFAULT_SOURCE_TRACE = (
    "outputs/traces/gemma4-31b/"
    "auq_uam_hotpotqa_dev_fullwiki_2000_gemma_4_31b.jsonl"
)
DEFAULT_IDS_FILE = (
    "outputs/analysis/gemma4-31b/"
    "hotpotqa_maxstep_genuine_nonloop_100_episode_ids.txt"
)
DEFAULT_OUTPUT_DIR = "outputs/traces/hotpotqa-continued"
DEFAULT_OUTPUT_FILENAME = "auq_uam_hotpotqa_continued_mcdropout.jsonl"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _load_ids(args: argparse.Namespace) -> List[str]:
    raw_ids: List[str] = []
    raw_ids.extend(args.ids or [])

    # If explicit --ids are passed, do not also auto-include the default ids file.
    # Only load a file when --ids_file is explicitly provided in that case.
    if raw_ids:
        ids_file = args.ids_file
    else:
        ids_file = args.ids_file or DEFAULT_IDS_FILE
    if ids_file:
        with Path(ids_file).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                raw_ids.extend(part for part in line.replace(",", " ").split() if part)

    seen = set()
    ids: List[str] = []
    for raw_id in raw_ids:
        trace_id = str(raw_id).strip()
        if not trace_id or trace_id in seen:
            continue
        seen.add(trace_id)
        ids.append(trace_id)
    return ids


def _index_source_rows(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    indexed: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        for key in ("task_id", "episode_id"):
            value = row.get(key)
            if isinstance(value, str) and value:
                indexed[value] = row
    return indexed


def _action_from_step(
    step: Dict[str, Any],
    *,
    finish_mode: str,
) -> Tuple[str, str]:
    action_type = step.get("parsed_action_type")
    if action_type in {"search", "lookup"}:
        arg = step.get("tool_args")
        if isinstance(arg, str) and arg.strip():
            return str(action_type), arg.strip()

    action_text = step.get("action_text")
    if isinstance(action_text, str) and action_text.strip():
        return classify_action(action_text, finish_mode=finish_mode)

    return "invalid", ""


def _make_search_tool(config: Dict[str, Any], search_backend: str) -> Any:
    if search_backend == "strategyqa_local_es":
        return build_tool_from_config(config)
    return None


def _run_tool_action(
    *,
    action_type: str,
    action_arg: str,
    config: Dict[str, Any],
    wiki_state: Dict[str, str],
    search_backend: str,
    local_es_search_tool: Any,
) -> Tuple[str, Dict[str, Any]]:
    if action_type == "search":
        if search_backend == "strategyqa_local_es" and local_es_search_tool is not None:
            return local_es_search_tool.search(action_arg, state=wiki_state)
        return wiki_search(action_arg, state=wiki_state)
    if action_type == "lookup":
        return wiki_lookup(action_arg, state=wiki_state)
    return f"Invalid action: {action_type}", {"error": True, "empty": False}


def _replay_prior_steps(
    *,
    source_trace: Dict[str, Any],
    config: Dict[str, Any],
    finish_mode: str,
    search_backend: str,
    local_es_search_tool: Any,
) -> Dict[str, str]:
    wiki_state: Dict[str, str] = {
        "current_query": "",
        "current_title": "",
        "current_passage": "",
    }
    task_id = str(source_trace.get("task_id") or source_trace.get("episode_id") or "")

    for step in source_trace.get("steps", []):
        action_type, action_arg = _action_from_step(step, finish_mode=finish_mode)
        if action_type == "finish":
            break
        if action_type not in {"search", "lookup"}:
            raise ValueError(
                f"Cannot replay {task_id}: step {step.get('step_id')} "
                f"has invalid saved action {step.get('action_text')!r}."
            )
        _run_tool_action(
            action_type=action_type,
            action_arg=action_arg,
            config=config,
            wiki_state=wiki_state,
            search_backend=search_backend,
            local_es_search_tool=local_es_search_tool,
        )

    return wiki_state


def _history_from_source_trace(
    *,
    task: Dict[str, Any],
    source_trace: Dict[str, Any],
    config: Dict[str, Any],
    mode: str,
) -> List[Dict[str, str]]:
    messages = build_initial_messages(task, config, mode=mode)
    for step in source_trace.get("steps", []):
        assistant = step.get("raw_completion_text")
        if isinstance(assistant, str) and assistant.strip():
            messages.append({"role": "assistant", "content": assistant})

        if step.get("parsed_action_type") == "finish":
            continue
        obs = step.get("observation_text")
        if isinstance(obs, str):
            messages.append({"role": "user", "content": f"Observation: {obs}"})
    return messages


def _build_continued_trace(
    *,
    task: Dict[str, Any],
    source_trace: Dict[str, Any],
    config: Dict[str, Any],
    branch_index: int,
    branch_steps: List[Dict[str, Any]],
    completion_tokens_branch: int,
    start_time: float,
    predicted_answer: Optional[str],
    stop_reason: str,
) -> Dict[str, Any]:
    source_steps = list(source_trace.get("steps", []))
    all_steps = [*source_steps, *branch_steps]
    source_completion_tokens = int(source_trace.get("completion_tokens_total", 0) or 0)
    task_id = str(task["task_id"])
    gold_answer = str(task.get("gold_answer", ""))
    predicted = predicted_answer if predicted_answer is not None else ""
    answer_em = exact_match(predicted, gold_answer)
    answer_f1 = token_f1(predicted, gold_answer)
    branch_id = f"{task_id}_branch_{branch_index:02d}"

    return {
        "dataset_name": config["dataset"].get("name", "hotpotqa"),
        "task_id": task_id,
        "episode_id": f"auq_uam_hotpotqa_continued_{task_id}_branch_{branch_index:02d}",
        "source_episode_id": source_trace.get("episode_id"),
        "source_stop_reason": source_trace.get("stop_reason"),
        "continuation_branch_index": int(branch_index),
        "continuation_branch_id": branch_id,
        "continuation_start_step": len(source_steps),
        "continuation_steps": len(branch_steps),
        "model_name": config["model"]["name"],
        "mode": "auq_uam_hotpotqa_continued",
        "prompt_template_version": config["agent"].get("prompt_template_version", "v1"),
        "max_steps": int(config["agent"]["max_steps"]),
        "source_max_steps": int(source_trace.get("max_steps", len(source_steps)) or 0),
        "final_outcome_Y": int(answer_em),
        "run_success": stop_reason == "finish",
        "predicted_answer": predicted_answer,
        "predicted_answer_normalized": normalize_answer(predicted),
        "gold_answer": gold_answer,
        "gold_answer_normalized": normalize_answer(gold_answer),
        "answer_em": answer_em,
        "answer_f1": answer_f1,
        "stop_reason": stop_reason,
        "censor_flag": stop_reason != "finish",
        "termination_step": all_steps[-1]["step_id"] if all_steps else -1,
        "total_steps": len(all_steps),
        "completion_tokens_total": source_completion_tokens + int(completion_tokens_branch),
        "completion_tokens_continuation": int(completion_tokens_branch),
        "wallclock_seconds": round(time.time() - start_time, 6),
        "question": task.get("question"),
        "continued_from_trace": True,
        "created_at": _utc_now_iso(),
        "steps": all_steps,
    }


def _continue_one_branch(
    *,
    task: Dict[str, Any],
    source_trace: Dict[str, Any],
    config: Dict[str, Any],
    branch_index: int,
) -> Dict[str, Any]:
    start_time = time.time()
    mode = "auq_uam"
    max_steps = int(config["agent"].get("max_steps", 14))
    max_repairs = int(config["agent"].get("max_repair_attempts", 1))
    finish_mode = _resolve_finish_mode(config)
    search_backend = _resolve_search_backend(config)
    local_es_search_tool = _make_search_tool(config, search_backend)

    wiki_state = _replay_prior_steps(
        source_trace=source_trace,
        config=config,
        finish_mode=finish_mode,
        search_backend=search_backend,
        local_es_search_tool=local_es_search_tool,
    )
    messages = _history_from_source_trace(
        task=task,
        source_trace=source_trace,
        config=config,
        mode=mode,
    )

    source_completion_tokens = int(source_trace.get("completion_tokens_total", 0) or 0)
    completion_tokens_branch = 0
    branch_steps: List[Dict[str, Any]] = []
    step_id = len(source_trace.get("steps", []))
    repair_message = _repair_message_for(mode, finish_mode)

    while step_id < max_steps:
        completion_tokens_step = 0
        llm_resp = call_llm(messages, config["model"])
        completion_tokens_step += int(getattr(llm_resp, "completion_tokens", 0) or 0)
        completion_tokens_branch += int(getattr(llm_resp, "completion_tokens", 0) or 0)
        parsed = _parse_by_mode(mode, llm_resp.content)
        action_type, action_arg = classify_action(
            parsed.get("action") or "",
            finish_mode=finish_mode,
        )
        populate_action_span_features(llm_resp, parsed.get("action"))

        repair_attempted_for_step = False
        repair_count = 0
        while (action_type == "invalid" or parsed.get("parse_error")) and repair_count < max_repairs:
            repair_attempted_for_step = True
            repair_count += 1
            messages.append({"role": "assistant", "content": llm_resp.content})
            messages.append({"role": "user", "content": repair_message})

            llm_resp = call_llm(messages, config["model"])
            completion_tokens_step += int(getattr(llm_resp, "completion_tokens", 0) or 0)
            completion_tokens_branch += int(getattr(llm_resp, "completion_tokens", 0) or 0)
            parsed = _parse_by_mode(mode, llm_resp.content)
            action_type, action_arg = classify_action(
                parsed.get("action") or "",
                finish_mode=finish_mode,
            )
            populate_action_span_features(llm_resp, parsed.get("action"))

        step_record = build_step_record(
            step_id,
            parsed,
            llm_resp,
            mode,
            completion_tokens_step=completion_tokens_step,
            completion_tokens_total=source_completion_tokens + completion_tokens_branch,
            finish_mode=finish_mode,
        )
        step_record["repair_attempted"] = repair_attempted_for_step
        step_record["continued_step"] = True
        step_record["continuation_branch_index"] = int(branch_index)

        if action_type == "invalid" or parsed.get("parse_error"):
            step_record["repair_failed"] = True
            step_record["tool_error_flag"] = True
            branch_steps.append(step_record)
            return _build_continued_trace(
                task=task,
                source_trace=source_trace,
                config=config,
                branch_index=branch_index,
                branch_steps=branch_steps,
                completion_tokens_branch=completion_tokens_branch,
                start_time=start_time,
                predicted_answer=None,
                stop_reason="parse_error",
            )

        if action_type == "finish":
            predicted_answer = action_arg.strip()
            step_record["observation_text"] = None
            step_record["tool_output"] = None
            step_record["tool_error_flag"] = False
            step_record["tool_empty_flag"] = False
            branch_steps.append(step_record)
            return _build_continued_trace(
                task=task,
                source_trace=source_trace,
                config=config,
                branch_index=branch_index,
                branch_steps=branch_steps,
                completion_tokens_branch=completion_tokens_branch,
                start_time=start_time,
                predicted_answer=predicted_answer,
                stop_reason="finish",
            )

        obs, tool_meta = _run_tool_action(
            action_type=action_type,
            action_arg=action_arg,
            config=config,
            wiki_state=wiki_state,
            search_backend=search_backend,
            local_es_search_tool=local_es_search_tool,
        )
        step_record["observation_text"] = obs
        step_record["tool_output"] = obs
        step_record["tool_error_flag"] = bool(tool_meta.get("error", False))
        step_record["tool_empty_flag"] = bool(tool_meta.get("empty", False))
        branch_steps.append(step_record)

        messages.append({"role": "assistant", "content": llm_resp.content})
        messages.append({"role": "user", "content": f"Observation: {obs}"})
        step_id += 1

    return _build_continued_trace(
        task=task,
        source_trace=source_trace,
        config=config,
        branch_index=branch_index,
        branch_steps=branch_steps,
        completion_tokens_branch=completion_tokens_branch,
        start_time=start_time,
        predicted_answer=None,
        stop_reason="max_steps",
    )


def _existing_branch_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    existing = set()
    for row in _read_jsonl(path):
        branch_id = row.get("continuation_branch_id")
        if isinstance(branch_id, str) and branch_id:
            existing.add(branch_id)
    return existing


def _branch_id_for_row(row: Dict[str, Any]) -> Optional[str]:
    branch_id = row.get("continuation_branch_id")
    if isinstance(branch_id, str) and branch_id:
        return branch_id

    task_id = row.get("task_id")
    branch_index = row.get("continuation_branch_index")
    if isinstance(task_id, str) and task_id and branch_index is not None:
        return f"{task_id}_branch_{int(branch_index):02d}"
    return None


def _collect_parse_error_branch_rows(
    rows: Iterable[Dict[str, Any]],
    *,
    allowed_ids: Optional[set[str]] = None,
) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    seen = set()
    for row in rows:
        if row.get("stop_reason") != "parse_error":
            continue
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            continue
        branch_id = _branch_id_for_row(row)
        row_ids = {
            value
            for value in (
                task_id,
                row.get("episode_id"),
                row.get("source_episode_id"),
                branch_id,
            )
            if isinstance(value, str) and value
        }
        if allowed_ids is not None and row_ids.isdisjoint(allowed_ids):
            continue
        if not branch_id or branch_id in seen:
            continue
        if row.get("continuation_branch_index") is None:
            continue
        seen.add(branch_id)
        selected.append(row)
    return selected


def _write_jsonl_rows(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def _validate_source_trace(
    *,
    source_trace: Dict[str, Any],
    source_max_steps: int,
) -> None:
    trace_id = source_trace.get("episode_id") or source_trace.get("task_id")
    if source_trace.get("stop_reason") != "max_steps":
        raise ValueError(
            f"{trace_id} ended with stop_reason={source_trace.get('stop_reason')!r}; "
            "continuation requires source stop_reason='max_steps'."
        )
    total_steps = int(source_trace.get("total_steps", 0) or 0)
    if total_steps != source_max_steps:
        raise ValueError(
            f"{trace_id} has total_steps={total_steps}; expected {source_max_steps}."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Continue selected max-step HotpotQA traces from step 7 to a total "
            "max step cap of 14, with N stochastic branches per source episode."
        )
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--source_trace", default=DEFAULT_SOURCE_TRACE)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output_filename", default=DEFAULT_OUTPUT_FILENAME)
    parser.add_argument(
        "--ids",
        nargs="*",
        help=(
            "Task ids or episode ids. In --retry_parse mode, continuation branch ids "
            "are also accepted."
        ),
    )
    parser.add_argument(
        "--ids_file",
        default=None,
        help="File containing task ids or episode ids, whitespace/comma separated.",
    )
    parser.add_argument("--branches", type=int, default=10)
    parser.add_argument("--max_steps", type=int, default=14)
    parser.add_argument("--source_max_steps", type=int, default=7)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of concurrent branch continuations (default: 1).",
    )
    parser.add_argument("--resume_existing", action="store_true")
    parser.add_argument(
        "--retry_parse",
        action="store_true",
        help=(
            "Rerun only existing continued branches with stop_reason=parse_error, using "
            "the original max-step source trace and the same branch index. Replaces those "
            "rows in-place after writing a backup. Cannot be combined with --resume_existing."
        ),
    )
    parser.add_argument("--progress_every", type=int, default=1)
    parser.add_argument(
        "--validate_only",
        action="store_true",
        help="Validate source ids/traces without calling Elasticsearch or the model.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    load_dotenv(dotenv_path=".env")

    if int(args.branches) <= 0:
        raise SystemExit("--branches must be positive.")
    if int(args.max_steps) <= int(args.source_max_steps):
        raise SystemExit("--max_steps must be greater than --source_max_steps.")
    if int(args.concurrency) <= 0:
        raise SystemExit("--concurrency must be positive.")
    if args.retry_parse and args.resume_existing:
        raise SystemExit("--retry_parse cannot be combined with --resume_existing.")

    config = load_config(args.config)
    config.setdefault("agent", {})["max_steps"] = int(args.max_steps)
    output_dir = Path(args.output_dir)
    output_path = output_dir / args.output_filename
    output_dir.mkdir(parents=True, exist_ok=True)

    retry_rows_before: List[Dict[str, Any]] = []
    retry_branch_rows: List[Dict[str, Any]] = []
    retry_parse_total_found = 0
    explicit_id_filter = bool(args.ids or args.ids_file)

    if args.retry_parse:
        if not output_path.exists():
            raise SystemExit(f"--retry_parse requires an existing output file: {output_path}")
        retry_rows_before = _read_jsonl(output_path)
        allowed_ids = set(_load_ids(args)) if explicit_id_filter else None
        retry_parse_total_found = len(
            _collect_parse_error_branch_rows(retry_rows_before, allowed_ids=None)
        )
        retry_branch_rows = _collect_parse_error_branch_rows(
            retry_rows_before,
            allowed_ids=allowed_ids,
        )
        ids = []
        seen_retry_task_ids = set()
        for row in retry_branch_rows:
            task_id = str(row["task_id"])
            if task_id in seen_retry_task_ids:
                continue
            seen_retry_task_ids.add(task_id)
            ids.append(task_id)
        if not retry_branch_rows:
            print(
                "[hotpotqa-continued] retry_parse found no parse-error branch rows "
                f"in {output_path}"
            )
            return
        print(
            "[hotpotqa-continued] retry_parse: "
            f"found {retry_parse_total_found} parse-error branch(es); "
            f"scheduled {len(retry_branch_rows)}."
        )
    else:
        ids = _load_ids(args)
        if not ids:
            raise SystemExit("Provide target ids with --ids and/or --ids_file.")

    tasks = load_tasks(config)
    task_map = {str(task["task_id"]): task for task in tasks}

    source_rows = _read_jsonl(Path(args.source_trace))
    indexed = _index_source_rows(source_rows)
    missing = [trace_id for trace_id in ids if trace_id not in indexed]
    if missing:
        raise SystemExit(f"Missing ids in source trace: {', '.join(missing)}")

    source_traces = [indexed[trace_id] for trace_id in ids]
    missing_tasks = [
        str(trace.get("task_id"))
        for trace in source_traces
        if str(trace.get("task_id")) not in task_map
    ]
    if missing_tasks:
        raise SystemExit(f"Missing task ids in dataset: {', '.join(missing_tasks)}")

    for source_trace in source_traces:
        try:
            _validate_source_trace(
                source_trace=source_trace,
                source_max_steps=int(args.source_max_steps),
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    if args.validate_only:
        print(
            "[hotpotqa-continued] validation ok: "
            f"{len(source_traces)} source max-step trace(s), "
            f"{len(retry_branch_rows) if args.retry_parse else int(args.branches)} "
            f"{'retry branch(es)' if args.retry_parse else 'branch(es) each'}, "
            f"max_steps={int(args.max_steps)}"
        )
        return

    existing_branch_ids = (
        _existing_branch_ids(output_path)
        if args.resume_existing and not args.retry_parse
        else set()
    )
    run_started_utc = _utc_now_iso()
    written = 0
    skipped = 0
    stop_reason_counts: Dict[str, int] = {}
    replacement_traces: Dict[str, Dict[str, Any]] = {}

    work_items: List[Tuple[Dict[str, Any], Dict[str, Any], int, str]] = []
    if args.retry_parse:
        source_trace_by_task_id = {str(trace["task_id"]): trace for trace in source_traces}
        for row in retry_branch_rows:
            task_id = str(row["task_id"])
            task = task_map[task_id]
            source_trace = source_trace_by_task_id[task_id]
            branch_index = int(row["continuation_branch_index"])
            branch_id = _branch_id_for_row(row) or f"{task_id}_branch_{branch_index:02d}"
            work_items.append((task, source_trace, branch_index, branch_id))
    else:
        for source_trace in source_traces:
            task_id = str(source_trace["task_id"])
            task = task_map[task_id]
            for branch_index in range(int(args.branches)):
                branch_id = f"{task_id}_branch_{branch_index:02d}"
                if branch_id in existing_branch_ids:
                    skipped += 1
                    continue
                work_items.append((task, source_trace, branch_index, branch_id))

    progress_every = max(1, int(args.progress_every))
    requested_concurrency = int(args.concurrency)
    effective_concurrency = max(1, min(requested_concurrency, max(1, len(work_items))))

    if effective_concurrency == 1:
        for task, source_trace, branch_index, branch_id in work_items:
            trace = _continue_one_branch(
                task=task,
                source_trace=source_trace,
                config=config,
                branch_index=branch_index,
            )
            if args.retry_parse:
                replacement_traces[branch_id] = trace
            else:
                append_trace(trace, str(output_path))
            written += 1
            stop_reason = str(trace.get("stop_reason") or "unknown")
            stop_reason_counts[stop_reason] = stop_reason_counts.get(stop_reason, 0) + 1
            if written % progress_every == 0:
                print(
                    "[hotpotqa-continued] "
                    f"wrote {written} new branch(es); "
                    f"latest={branch_id} stop_reason={stop_reason}"
                )
    else:
        semaphore = threading.BoundedSemaphore(effective_concurrency)

        def _run_one(
            task_arg: Dict[str, Any],
            source_trace_arg: Dict[str, Any],
            branch_index_arg: int,
            branch_id_arg: str,
        ) -> Tuple[str, Dict[str, Any]]:
            with semaphore:
                trace_arg = _continue_one_branch(
                    task=task_arg,
                    source_trace=source_trace_arg,
                    config=config,
                    branch_index=branch_index_arg,
                )
            return branch_id_arg, trace_arg

        with ThreadPoolExecutor(max_workers=effective_concurrency) as executor:
            futures = [
                executor.submit(_run_one, task, source_trace, branch_index, branch_id)
                for task, source_trace, branch_index, branch_id in work_items
            ]
            pending = set(futures)
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    branch_id, trace = future.result()
                    if args.retry_parse:
                        replacement_traces[branch_id] = trace
                    else:
                        append_trace(trace, str(output_path))
                    written += 1
                    stop_reason = str(trace.get("stop_reason") or "unknown")
                    stop_reason_counts[stop_reason] = stop_reason_counts.get(stop_reason, 0) + 1
                    if written % progress_every == 0:
                        print(
                            "[hotpotqa-continued] "
                            f"wrote {written} new branch(es); "
                            f"latest={branch_id} stop_reason={stop_reason}"
                        )

    retry_backup_path: Optional[str] = None
    retry_replaced_rows = 0
    if args.retry_parse:
        retry_backup_path = (
            f"{output_path}.bak.{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        )
        shutil.copy2(output_path, retry_backup_path)
        updated_rows: List[Dict[str, Any]] = []
        for row in retry_rows_before:
            branch_id = _branch_id_for_row(row)
            if branch_id and branch_id in replacement_traces:
                updated_rows.append(replacement_traces[branch_id])
                retry_replaced_rows += 1
            else:
                updated_rows.append(row)
        _write_jsonl_rows(output_path, updated_rows)
        print(
            "[hotpotqa-continued] retry_parse: "
            f"replaced {retry_replaced_rows} row(s); backup={retry_backup_path}"
        )

    meta = {
        "mode": "auq_uam_hotpotqa_continued",
        "config_path": args.config,
        "source_trace": args.source_trace,
        "ids_file": args.ids_file,
        "output_path": str(output_path),
        "run_started_utc": run_started_utc,
        "run_completed_utc": _utc_now_iso(),
        "source_ids": ids,
        "source_task_ids": [str(trace["task_id"]) for trace in source_traces],
        "source_episode_count": len(source_traces),
        "branches_per_episode": int(args.branches),
        "max_steps": int(args.max_steps),
        "source_max_steps": int(args.source_max_steps),
        "requested_concurrency": int(args.concurrency),
        "effective_concurrency": int(effective_concurrency),
        "requested_branch_count": (
            len(work_items) if args.retry_parse else len(source_traces) * int(args.branches)
        ),
        "written_branch_count": int(written),
        "skipped_existing_branch_count": int(skipped),
        "resume_existing": bool(args.resume_existing),
        "retry_parse": bool(args.retry_parse),
        "retry_parse_total_found": int(retry_parse_total_found),
        "retry_parse_scheduled_branch_count": int(len(retry_branch_rows)),
        "retry_parse_replaced_row_count": int(retry_replaced_rows),
        "retry_parse_backup_path": retry_backup_path,
        "stop_reason_counts_new": stop_reason_counts,
    }
    write_run_meta(meta, get_meta_path(str(output_path)))
    print(
        "[hotpotqa-continued] done. "
        f"wrote={written}, skipped_existing={skipped}, output={output_path}"
    )


if __name__ == "__main__":
    main()
