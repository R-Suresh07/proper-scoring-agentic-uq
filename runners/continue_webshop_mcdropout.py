"""Continue selected max-step WebShop AUQ-UAM traces with multiple branches."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from dotenv import load_dotenv

# Allow direct script execution:
# `python runners/continue_webshop_mcdropout.py ...`
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmarks.webshop.auq_episode import (  # noqa: E402
    REPAIR_MESSAGE_WEBSHOP_AUQ,
    _benchmark_outcome,
    _build_benchmark_result,
    _build_step_record,
    _classify_webshop_action,
    _extract_benchmark_reward,
    _render_observation_message,
    _sanitize_episode_id_part,
)
from benchmarks.webshop.env_adapter import WebshopEnvAdapter, WebshopStepResult  # noqa: E402
from benchmarks.webshop.prompting import build_webshop_system_prompt  # noqa: E402
from core.react_parser import parse_webshop_auq_output  # noqa: E402
from core.trace_logger import append_trace, get_meta_path, write_run_meta  # noqa: E402
from models.openrouter_client import call_llm, populate_action_span_features  # noqa: E402
from runners._runner_common import load_config  # noqa: E402


DEFAULT_CONFIG = "configs/gemma4-31b/auq_uam_webshop_test_500.yaml"
DEFAULT_SOURCE_TRACE = (
    "outputs/traces/gemma4-31b/auq_uam_webshop_test_500_gemma_4_31b.jsonl"
)
DEFAULT_OUTPUT_DIR = "outputs/traces/webshop-continued"
DEFAULT_OUTPUT_FILENAME = "auq_uam_webshop_continued_mcdropout.jsonl"
DEFAULT_TARGET_IDS = [
    "goal_0214",
    "goal_0196",
    "goal_0224",
    "goal_0284",
    "goal_0110",
    "goal_0016",
    "goal_0121",
    "goal_0245",
    "goal_0250",
    "goal_0021",
    "goal_0227",
    "goal_0045",
    "goal_0220",
    "goal_0084",
    "goal_0288",
    "goal_0286",
    "goal_0189",
    "goal_0174",
    "goal_0158",
    "goal_0133",
    "goal_0139",
    "goal_0050",
    "goal_0104",
    "goal_0207",
    "goal_0276",
    "goal_0228",
    "goal_0274",
    "goal_0164",
    "goal_0172",
    "goal_0144",
    "goal_0000",
    "goal_0089",
    "goal_0122",
    "goal_0135",
    "goal_0148",
    "goal_0182",
    "goal_0252",
    "goal_0033",
    "goal_0037",
    "goal_0217",
    "goal_0140",
    "goal_0134",
    "goal_0208",
    "goal_0028",
    "goal_0165",
    "goal_0073",
    "goal_0150",
    "goal_0194",
    "goal_0302",
    "goal_0237",
    "goal_0275",
    "goal_0273",
    "goal_0191",
    "goal_0013",
    "goal_0153",
    "goal_0296",
    "goal_0239",
    "goal_0155",
    "goal_0042",
    "goal_0093",
    "goal_0103",
    "goal_0101",
    "goal_0156",
    "goal_0034",
    "goal_0074",
    "goal_0225",
    "goal_0200",
    "goal_0120",
    "goal_0178",
    "goal_0127",
    "goal_0008",
    "goal_0213",
    "goal_0118",
    "goal_0297",
    "goal_0256",
    "goal_0080",
    "goal_0262",
    "goal_0177",
    "goal_0036",
    "goal_0157",
    "goal_0263",
    "goal_0187",
    "goal_0291",
    "goal_0251",
    "goal_0031",
    "goal_0281",
    "goal_0299",
    "goal_0298",
    "goal_0078",
    "goal_0022",
    "goal_0054",
    "goal_0015",
    "goal_0126",
    "goal_0130",
    "goal_0129",
    "goal_0088",
    "goal_0205",
    "goal_0283",
    "goal_0264",
    "goal_0235",
]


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


def _normalize_task_id(raw: str) -> str:
    text = str(raw).strip()
    if not text:
        raise ValueError("Empty task id")
    if text.isdigit():
        return f"goal_{int(text):04d}"
    if text.startswith("goal_"):
        suffix = text.removeprefix("goal_")
        if suffix.isdigit():
            return f"goal_{int(suffix):04d}"
    return text


def _load_ids(args: argparse.Namespace) -> List[str]:
    raw_ids: List[str] = []
    raw_ids.extend(args.ids or [])

    if args.ids_file:
        with Path(args.ids_file).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                raw_ids.extend(part for part in line.replace(",", " ").split() if part)

    if not raw_ids:
        raw_ids.extend(DEFAULT_TARGET_IDS)

    seen = set()
    ids: List[str] = []
    for raw_id in raw_ids:
        task_id = _normalize_task_id(raw_id)
        if task_id in seen:
            continue
        seen.add(task_id)
        ids.append(task_id)
    return ids


def _index_source_rows(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    indexed: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        task_id = row.get("task_id")
        if isinstance(task_id, str) and task_id:
            indexed[task_id] = row
    return indexed


def _parsed_action_from_step(step: Dict[str, Any]) -> Dict[str, Any]:
    tool_name = step.get("parsed_tool_name") or step.get("tool_name")
    tool_args = step.get("parsed_tool_args") or step.get("tool_args")
    if isinstance(tool_name, str) and isinstance(tool_args, dict):
        arg = tool_args.get("arg")
        if isinstance(arg, str) and arg.strip():
            return {
                "valid": True,
                "action_type": tool_name.strip().lower(),
                "action_arg": arg.strip(),
                "error": None,
            }

    action_text = step.get("action_text")
    if isinstance(action_text, str):
        return _classify_webshop_action(action_text)

    return {
        "valid": False,
        "action_type": None,
        "action_arg": None,
        "error": "missing_replay_action",
    }


def _replay_prior_steps(
    *,
    env_adapter: WebshopEnvAdapter,
    source_trace: Dict[str, Any],
) -> Optional[WebshopStepResult]:
    goal_index = int(source_trace["webshop_goal_index"])
    env_adapter.reset(goal_index=goal_index)

    last_step_result: Optional[WebshopStepResult] = None
    for step in source_trace.get("steps", []):
        parsed_action = _parsed_action_from_step(step)
        if not parsed_action.get("valid"):
            raise ValueError(
                f"Cannot replay {source_trace.get('task_id')}: "
                f"step {step.get('step_id')} has no valid saved action "
                f"({parsed_action.get('error')})."
            )
        last_step_result = env_adapter.step(
            action_type=str(parsed_action["action_type"]),
            action_arg=str(parsed_action["action_arg"]),
        )
    return last_step_result


def _history_from_source_trace(
    *,
    source_trace: Dict[str, Any],
    next_observation_message: str,
) -> List[Dict[str, str]]:
    history: List[Dict[str, str]] = []
    for step in source_trace.get("steps", []):
        incoming = step.get("incoming_user_message")
        assistant = step.get("assistant_message_raw") or step.get("raw_completion_text")
        if isinstance(incoming, str) and incoming.strip():
            history.append({"role": "user", "content": incoming})
        if isinstance(assistant, str) and assistant.strip():
            history.append({"role": "assistant", "content": assistant})
    history.append({"role": "user", "content": next_observation_message})
    return history


def _build_continued_trace(
    *,
    source_trace: Dict[str, Any],
    config: Dict[str, Any],
    branch_index: int,
    branch_steps: List[Dict[str, Any]],
    completion_tokens_branch: int,
    start_time: float,
    stop_reason: str,
    benchmark_result: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    source_steps = list(source_trace.get("steps", []))
    all_steps = [*source_steps, *branch_steps]
    task_id = str(source_trace["task_id"])
    reward = _extract_benchmark_reward(benchmark_result)
    branch_id = f"{task_id}_branch_{branch_index:02d}"
    source_completion_tokens = int(source_trace.get("completion_tokens_total", 0) or 0)

    return {
        "dataset_name": config["dataset"].get("name", "webshop"),
        "benchmark_name": "webshop",
        "split_name": source_trace.get("split_name", "test"),
        "webshop_goal_index": int(source_trace["webshop_goal_index"]),
        "task_id": task_id,
        "episode_id": (
            "auq_uam_webshop_continued_"
            f"{_sanitize_episode_id_part(task_id)}_branch_{branch_index:02d}"
        ),
        "source_episode_id": source_trace.get("episode_id"),
        "source_stop_reason": source_trace.get("stop_reason"),
        "continuation_branch_index": int(branch_index),
        "continuation_branch_id": branch_id,
        "continuation_start_step": len(source_steps),
        "continuation_steps": len(branch_steps),
        "model_name": config["model"]["name"],
        "mode": "auq_uam_webshop_continued",
        "prompt_template_version": config["agent"].get("prompt_template_version", "v1"),
        "max_steps": int(config["agent"]["max_steps"]),
        "source_max_steps": int(source_trace.get("max_steps", len(source_steps)) or 0),
        "final_outcome_Y": _benchmark_outcome(benchmark_result),
        "run_success": stop_reason == "benchmark_terminated",
        "predicted_answer": None,
        "gold_answer": None,
        "stop_reason": stop_reason,
        "censor_flag": stop_reason != "benchmark_terminated",
        "termination_step": all_steps[-1]["step_id"] if all_steps else -1,
        "total_steps": len(all_steps),
        "completion_tokens_total": source_completion_tokens + int(completion_tokens_branch),
        "completion_tokens_continuation": int(completion_tokens_branch),
        "wallclock_seconds": round(time.time() - start_time, 6),
        "task_desc": source_trace.get("task_desc"),
        "benchmark_result": benchmark_result,
        "benchmark_reward": reward,
        "benchmark_score": (
            benchmark_result.get("score")
            if isinstance(benchmark_result, dict)
            else None
        ),
        "continued_from_trace": True,
        "created_at": _utc_now_iso(),
        "steps": all_steps,
    }


def _continue_one_branch(
    *,
    source_trace: Dict[str, Any],
    config: Dict[str, Any],
    branch_index: int,
    env_adapter: WebshopEnvAdapter,
) -> Dict[str, Any]:
    start_time = time.time()
    max_steps = int(config["agent"].get("max_steps", 60))
    max_repairs = int(config["agent"].get("max_repair_attempts", 1))
    clickables_limit = int(config.get("webshop", {}).get("clickables_limit", 40))
    instruction_text = str(source_trace.get("task_desc") or "")
    goal_index = int(source_trace["webshop_goal_index"])

    last_step_result = _replay_prior_steps(
        env_adapter=env_adapter,
        source_trace=source_trace,
    )
    if last_step_result is None:
        raise ValueError(f"Source trace {source_trace.get('task_id')} has no steps to continue.")

    current_observation_message = _render_observation_message(
        instruction_text=instruction_text,
        observation_text=last_step_result.observation_text,
        available_actions=last_step_result.available_actions,
        clickables_limit=clickables_limit,
    )
    raw_history_messages = _history_from_source_trace(
        source_trace=source_trace,
        next_observation_message=current_observation_message,
    )

    system_prompt = build_webshop_system_prompt(
        template_path=config["agent"]["prompt_template"],
        split_name=str(source_trace.get("split_name", "test")),
    )

    branch_steps: List[Dict[str, Any]] = []
    benchmark_result = (
        dict(source_trace["benchmark_result"])
        if isinstance(source_trace.get("benchmark_result"), dict)
        else None
    )
    completion_tokens_branch = 0
    step_id = len(source_trace.get("steps", []))

    while step_id < max_steps:
        completion_tokens_step = 0
        messages = [
            {"role": "system", "content": system_prompt},
            *raw_history_messages,
        ]
        llm_resp = call_llm(messages, config["model"])
        completion_tokens_step += int(getattr(llm_resp, "completion_tokens", 0) or 0)
        completion_tokens_branch += int(getattr(llm_resp, "completion_tokens", 0) or 0)
        parsed = parse_webshop_auq_output(llm_resp.content)
        populate_action_span_features(llm_resp, parsed.get("action"))
        parsed_action = _classify_webshop_action(parsed.get("action") or "")

        repair_attempted_for_step = False
        repair_count = 0
        while (
            parsed.get("parse_error") or not parsed_action.get("valid")
        ) and repair_count < max_repairs:
            repair_attempted_for_step = True
            repair_count += 1
            messages = [
                {"role": "system", "content": system_prompt},
                *raw_history_messages,
                {"role": "user", "content": REPAIR_MESSAGE_WEBSHOP_AUQ},
            ]
            llm_resp = call_llm(messages, config["model"])
            completion_tokens_step += int(getattr(llm_resp, "completion_tokens", 0) or 0)
            completion_tokens_branch += int(getattr(llm_resp, "completion_tokens", 0) or 0)
            parsed = parse_webshop_auq_output(llm_resp.content)
            populate_action_span_features(llm_resp, parsed.get("action"))
            parsed_action = _classify_webshop_action(parsed.get("action") or "")

        step_record = _build_step_record(
            step_id=step_id,
            incoming_observation_message=current_observation_message,
            parsed=parsed,
            parsed_action=parsed_action,
            llm_resp=llm_resp,
            completion_tokens_step=completion_tokens_step,
            completion_tokens_total=(
                int(source_trace.get("completion_tokens_total", 0) or 0)
                + completion_tokens_branch
            ),
        )
        step_record["repair_attempted"] = repair_attempted_for_step
        step_record["continued_step"] = True
        step_record["continuation_branch_index"] = int(branch_index)

        if parsed.get("parse_error") or not parsed_action.get("valid"):
            step_record["repair_failed"] = True
            step_record["tool_error_flag"] = True
            parse_error_note = str(parsed_action.get("error") or "could not parse action")
            step_record["observation_text"] = f"error: {parse_error_note}"
            step_record["tool_result_raw"] = f"error: {parse_error_note}"
            branch_steps.append(step_record)
            return _build_continued_trace(
                source_trace=source_trace,
                config=config,
                branch_index=branch_index,
                branch_steps=branch_steps,
                completion_tokens_branch=completion_tokens_branch,
                start_time=start_time,
                stop_reason="parse_error",
                benchmark_result=benchmark_result,
            )

        try:
            step_result = env_adapter.step(
                action_type=str(parsed_action["action_type"]),
                action_arg=str(parsed_action["action_arg"]),
            )
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            step_record["tool_error_flag"] = True
            step_record["observation_text"] = f"error: {error_text}"
            step_record["tool_result_raw"] = f"error: {error_text}"
            branch_steps.append(step_record)
            return _build_continued_trace(
                source_trace=source_trace,
                config=config,
                branch_index=branch_index,
                branch_steps=branch_steps,
                completion_tokens_branch=completion_tokens_branch,
                start_time=start_time,
                stop_reason="action_error",
                benchmark_result=benchmark_result,
            )

        observation_text = step_result.observation_text
        if step_result.invalid_action and step_result.invalid_reason:
            tool_result_raw = (
                f"error: {step_result.invalid_reason}\n\n"
                f"Observation:\n{observation_text}"
            )
        else:
            tool_result_raw = observation_text

        step_record["observation_text"] = observation_text
        step_record["tool_output"] = observation_text
        step_record["tool_result_raw"] = tool_result_raw
        step_record["tool_error_flag"] = bool(step_result.invalid_action)
        step_record["tool_empty_flag"] = not bool(observation_text.strip())
        step_record["available_actions"] = dict(step_result.available_actions)
        step_record["reward"] = float(step_result.reward)
        step_record["score"] = float(step_result.reward) * 10.0
        step_record["done"] = bool(step_result.done)
        step_record["invalid_action"] = bool(step_result.invalid_action)
        step_record["invalid_reason"] = step_result.invalid_reason

        benchmark_result = _build_benchmark_result(
            step_result=step_result,
            goal_index=goal_index,
            instruction_text=instruction_text,
        )
        step_record["benchmark_result"] = benchmark_result
        branch_steps.append(step_record)

        if step_result.done:
            return _build_continued_trace(
                source_trace=source_trace,
                config=config,
                branch_index=branch_index,
                branch_steps=branch_steps,
                completion_tokens_branch=completion_tokens_branch,
                start_time=start_time,
                stop_reason="benchmark_terminated",
                benchmark_result=benchmark_result,
            )

        raw_history_messages.append({"role": "assistant", "content": llm_resp.content})
        current_observation_message = _render_observation_message(
            instruction_text=instruction_text,
            observation_text=step_result.observation_text,
            available_actions=step_result.available_actions,
            clickables_limit=clickables_limit,
        )
        raw_history_messages.append({"role": "user", "content": current_observation_message})
        step_id += 1

    return _build_continued_trace(
        source_trace=source_trace,
        config=config,
        branch_index=branch_index,
        branch_steps=branch_steps,
        completion_tokens_branch=completion_tokens_branch,
        start_time=start_time,
        stop_reason="max_steps",
        benchmark_result=benchmark_result,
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


def _validate_source_trace(
    *,
    source_trace: Dict[str, Any],
    source_max_steps: int,
) -> None:
    task_id = source_trace.get("task_id")
    if source_trace.get("stop_reason") != "max_steps":
        raise ValueError(
            f"{task_id} ended with stop_reason={source_trace.get('stop_reason')!r}; "
            "continuation requires source stop_reason='max_steps'."
        )
    total_steps = int(source_trace.get("total_steps", 0) or 0)
    if total_steps != source_max_steps:
        raise ValueError(
            f"{task_id} has total_steps={total_steps}; expected {source_max_steps}."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Continue selected max-step WebShop traces from step 30 to a total "
            "max step cap of 60, with N stochastic branches per source episode."
        )
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--source_trace", default=DEFAULT_SOURCE_TRACE)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output_filename", default=DEFAULT_OUTPUT_FILENAME)
    parser.add_argument("--ids", nargs="*", help="Task ids, e.g. goal_0013 or 13.")
    parser.add_argument("--ids_file", help="File containing task ids, whitespace/comma separated.")
    parser.add_argument("--branches", type=int, default=10)
    parser.add_argument("--max_steps", type=int, default=60)
    parser.add_argument("--source_max_steps", type=int, default=30)
    parser.add_argument("--resume_existing", action="store_true")
    parser.add_argument("--progress_every", type=int, default=1)
    parser.add_argument(
        "--validate_only",
        action="store_true",
        help="Validate source ids/traces without opening WebShop or calling the model.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    load_dotenv(dotenv_path=".env")

    if int(args.branches) <= 0:
        raise SystemExit("--branches must be positive.")
    if int(args.max_steps) <= int(args.source_max_steps):
        raise SystemExit("--max_steps must be greater than --source_max_steps.")

    ids = _load_ids(args)
    if not ids:
        raise SystemExit("Provide target ids with --ids and/or --ids_file.")

    config = load_config(args.config)
    config.setdefault("agent", {})["max_steps"] = int(args.max_steps)
    output_dir = Path(args.output_dir)
    output_path = output_dir / args.output_filename
    output_dir.mkdir(parents=True, exist_ok=True)

    source_rows = _read_jsonl(Path(args.source_trace))
    indexed = _index_source_rows(source_rows)
    missing = [task_id for task_id in ids if task_id not in indexed]
    if missing:
        raise SystemExit(f"Missing ids in source trace: {', '.join(missing)}")

    source_traces = [indexed[task_id] for task_id in ids]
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
            "[webshop-continued] validation ok: "
            f"{len(source_traces)} source max-step trace(s), "
            f"{int(args.branches)} branch(es) each, max_steps={int(args.max_steps)}"
        )
        return

    existing_branch_ids = _existing_branch_ids(output_path) if args.resume_existing else set()
    webshop_cfg = config.get("webshop", {})
    session_prefix = str(webshop_cfg.get("session_prefix", "auq_webshop_continued_"))
    env_adapter = WebshopEnvAdapter(
        observation_mode=str(webshop_cfg.get("observation_mode", "text")),
        num_products=webshop_cfg.get("num_products"),
        human_goals=bool(webshop_cfg.get("human_goals", True)),
        show_attrs=bool(webshop_cfg.get("show_attrs", False)),
        session_prefix=f"{session_prefix}continued_",
    )

    run_started_utc = _utc_now_iso()
    written = 0
    skipped = 0
    stop_reason_counts: Dict[str, int] = {}

    try:
        for source_trace in source_traces:
            task_id = str(source_trace["task_id"])
            for branch_index in range(int(args.branches)):
                branch_id = f"{task_id}_branch_{branch_index:02d}"
                if branch_id in existing_branch_ids:
                    skipped += 1
                    continue

                trace = _continue_one_branch(
                    source_trace=source_trace,
                    config=config,
                    branch_index=branch_index,
                    env_adapter=env_adapter,
                )
                append_trace(trace, str(output_path))
                written += 1
                stop_reason = str(trace.get("stop_reason") or "unknown")
                stop_reason_counts[stop_reason] = stop_reason_counts.get(stop_reason, 0) + 1

                if written % max(1, int(args.progress_every)) == 0:
                    print(
                        "[webshop-continued] "
                        f"wrote {written} new branch(es); "
                        f"latest={branch_id} stop_reason={stop_reason}"
                    )
    finally:
        env_adapter.close()

    meta = {
        "mode": "auq_uam_webshop_continued",
        "config_path": args.config,
        "source_trace": args.source_trace,
        "output_path": str(output_path),
        "run_started_utc": run_started_utc,
        "run_completed_utc": _utc_now_iso(),
        "source_task_ids": ids,
        "source_episode_count": len(source_traces),
        "branches_per_episode": int(args.branches),
        "max_steps": int(args.max_steps),
        "source_max_steps": int(args.source_max_steps),
        "requested_branch_count": len(source_traces) * int(args.branches),
        "written_branch_count": int(written),
        "skipped_existing_branch_count": int(skipped),
        "resume_existing": bool(args.resume_existing),
        "stop_reason_counts_new": stop_reason_counts,
    }
    write_run_meta(meta, get_meta_path(str(output_path)))
    print(
        "[webshop-continued] done. "
        f"wrote={written}, skipped_existing={skipped}, output={output_path}"
    )


if __name__ == "__main__":
    main()
