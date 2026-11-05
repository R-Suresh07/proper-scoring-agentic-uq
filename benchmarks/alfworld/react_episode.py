"""Episode loop for plain ReAct on ALFWorld text benchmark."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from benchmarks.alfworld.env_adapter import AlfworldEnvAdapter, AlfworldStepResult
from benchmarks.alfworld.prompting import build_alfworld_system_prompt
from core.react_parser import parse_alfworld_react_output
from models.openrouter_client import call_llm, populate_action_span_features


REPAIR_MESSAGE_ALFWORLD = (
    "Your response could not be parsed. Please respond using exactly this format:\n\n"
    "<think>brief reasoning</think>\n"
    "<action>one ALFWorld command string</action>\n\n"
    "Output only those two tags and no extra text."
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _task_id(task: Dict[str, Any]) -> str:
    raw = task.get("task_id", task.get("id"))
    if not raw:
        raise ValueError("ALFWorld task must include task_id")
    return str(raw)


def _sanitize_episode_id_part(text: str) -> str:
    return (
        str(text)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        .replace(" ", "_")
    )


def _truncate_admissible(
    commands: List[str],
    *,
    limit: int,
) -> List[str]:
    if limit <= 0:
        return []
    return list(commands[:limit])


def _render_observation_message(
    observation_text: str,
    *,
    include_admissible: bool,
    admissible_commands: List[str],
    admissible_limit: int,
) -> str:
    observation_clean = str(observation_text).strip()
    if not observation_clean:
        observation_clean = "(empty observation)"

    if not include_admissible:
        return f"Observation:\n{observation_clean}"

    shown = _truncate_admissible(admissible_commands, limit=admissible_limit)
    if not shown:
        return f"Observation:\n{observation_clean}\n\nAdmissible commands:\n(none provided)"

    lines = [f"- {cmd}" for cmd in shown]
    omitted = max(0, len(admissible_commands) - len(shown))
    if omitted > 0:
        lines.append(f"- ... ({omitted} more omitted)")
    return (
        f"Observation:\n{observation_clean}\n\n"
        "Admissible commands:\n"
        + "\n".join(lines)
    )


def _extract_benchmark_reward(benchmark_result: Optional[Dict[str, Any]]) -> Optional[float]:
    if not isinstance(benchmark_result, dict):
        return None
    score = benchmark_result.get("score")
    if isinstance(score, (int, float)):
        return float(score)
    won = benchmark_result.get("won")
    if won is not None:
        return float(bool(won))
    return None


def _benchmark_outcome(benchmark_result: Optional[Dict[str, Any]]) -> int:
    if not isinstance(benchmark_result, dict):
        return 0
    if bool(benchmark_result.get("won", False)):
        return 1
    reward = _extract_benchmark_reward(benchmark_result)
    if reward is None:
        return 0
    return int(reward >= 0.999999)


def _build_benchmark_result(
    *,
    step_result: Optional[AlfworldStepResult],
    game_file: str,
) -> Optional[Dict[str, Any]]:
    if step_result is None:
        return None

    max_score = step_result.info.get("max_score")
    if isinstance(max_score, list) and max_score:
        max_score = max_score[0]
    if not isinstance(max_score, (int, float)):
        max_score = None

    gamefile_raw = step_result.info.get("extra.gamefile")
    if isinstance(gamefile_raw, list) and gamefile_raw:
        gamefile_raw = gamefile_raw[0]
    if not isinstance(gamefile_raw, str):
        gamefile_raw = game_file

    return {
        "won": bool(step_result.won),
        "score": float(step_result.score),
        "max_score": float(max_score) if isinstance(max_score, (int, float)) else None,
        "gamefile": str(gamefile_raw),
    }


def _build_step_record(
    *,
    step_id: int,
    incoming_observation_message: str,
    parsed: Dict[str, Any],
    llm_resp: Any,
    completion_tokens_step: int,
    completion_tokens_total: int,
) -> Dict[str, Any]:
    return {
        "step_id": step_id,
        "incoming_user_message": incoming_observation_message,
        "assistant_message_raw": llm_resp.content,
        "raw_completion_text": llm_resp.content,
        "raw_reasoning_text": llm_resp.reasoning_text,
        "thought": parsed.get("thought"),
        "action_text": parsed.get("action"),
        "parsed_action_type": "env_action" if not parsed.get("parse_error") else "invalid",
        "parsed_tool_name": None,
        "parsed_tool_args": None,
        "observation_text": None,
        "admissible_commands": None,
        "tool_name": "env_step",
        "tool_args": {"action": parsed.get("action")} if parsed.get("action") else None,
        "tool_output": None,
        "tool_result_raw": None,
        "tool_error_flag": False,
        "tool_empty_flag": False,
        "parse_error": bool(parsed.get("parse_error", False)),
        "repair_attempted": False,
        "repair_failed": False,
        "completion_tokens_step": int(completion_tokens_step),
        "completion_tokens_total": int(completion_tokens_total),
        "completion_token_probability_mean": llm_resp.completion_token_probability_mean,
        "completion_shannon_entropy_mean": llm_resp.completion_shannon_entropy_mean,
        "action_span_token_probability_mean": llm_resp.action_span_token_probability_mean,
        "action_span_shannon_entropy_mean": llm_resp.action_span_shannon_entropy_mean,
        "provider_name": llm_resp.provider_name,
        "score": None,
        "won": None,
        "done": None,
        "timestamp": _utc_now_iso(),
    }


def _build_trace(
    *,
    task: Dict[str, Any],
    config: Dict[str, Any],
    mode: str,
    steps: List[Dict[str, Any]],
    completion_tokens_total: int,
    start_time: float,
    stop_reason: str,
    benchmark_result: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    task_id = _task_id(task)
    reward = _extract_benchmark_reward(benchmark_result)
    run_success = stop_reason == "benchmark_terminated"
    split_name = str(task.get("split_name", "valid_unseen"))

    return {
        "dataset_name": config["dataset"].get("name", "alfworld"),
        "benchmark_name": "alfworld",
        "split_name": split_name,
        "alfworld_task_id": task_id,
        "task_id": task_id,
        "episode_id": f"{mode}_{_sanitize_episode_id_part(task_id)}",
        "model_name": config["model"]["name"],
        "mode": mode,
        "prompt_template_version": config["agent"].get("prompt_template_version", "v1"),
        "max_steps": int(config["agent"]["max_steps"]),
        "final_outcome_Y": _benchmark_outcome(benchmark_result),
        "run_success": run_success,
        "predicted_answer": None,
        "gold_answer": None,
        "stop_reason": stop_reason,
        "censor_flag": stop_reason != "benchmark_terminated",
        "termination_step": steps[-1]["step_id"] if steps else -1,
        "total_steps": len(steps),
        "completion_tokens_total": int(completion_tokens_total),
        "wallclock_seconds": round(time.time() - start_time, 6),
        "task_type": task.get("task_type"),
        "task_desc": task.get("task_desc"),
        "game_file": task.get("game_file"),
        "benchmark_result": benchmark_result,
        "benchmark_reward": reward,
        "benchmark_score": (
            benchmark_result.get("score")
            if isinstance(benchmark_result, dict)
            else None
        ),
        "steps": steps,
    }


def run_react_alfworld_episode(task: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """Run one plain ReAct episode on ALFWorld TextWorld."""
    mode = str(config["agent"].get("mode", "react_alfworld"))
    max_steps = int(config["agent"]["max_steps"])
    max_repairs = int(config["agent"].get("max_repair_attempts", 1))

    alfworld_cfg = config.get("alfworld", {})
    env_max_steps = int(alfworld_cfg.get("max_env_steps", max_steps))
    include_admissible = bool(alfworld_cfg.get("include_admissible_commands", True))
    admissible_limit = int(alfworld_cfg.get("admissible_commands_limit", 30))

    steps: List[Dict[str, Any]] = []
    benchmark_result: Optional[Dict[str, Any]] = None
    start_time = time.time()
    completion_tokens_total = 0

    env_adapter = AlfworldEnvAdapter(
        game_file=str(task["game_file"]),
        max_env_steps=env_max_steps,
    )

    try:
        system_prompt = build_alfworld_system_prompt(
            template_path=config["agent"]["prompt_template"],
            split_name=str(task.get("split_name", "valid_unseen")),
        )
        reset_result = env_adapter.reset()
        current_observation_message = _render_observation_message(
            reset_result.observation_text,
            include_admissible=include_admissible,
            admissible_commands=reset_result.admissible_commands,
            admissible_limit=admissible_limit,
        )
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": current_observation_message},
        ]

        step_id = 0
        while step_id < max_steps:
            completion_tokens_step = 0
            llm_resp = call_llm(messages, config["model"])
            completion_tokens_step += int(getattr(llm_resp, "completion_tokens", 0) or 0)
            completion_tokens_total += int(getattr(llm_resp, "completion_tokens", 0) or 0)
            parsed = parse_alfworld_react_output(llm_resp.content)
            populate_action_span_features(llm_resp, parsed.get("action"))

            repair_attempted_for_step = False
            repair_count = 0
            while parsed.get("parse_error") and repair_count < max_repairs:
                repair_attempted_for_step = True
                repair_count += 1
                messages.append({"role": "assistant", "content": llm_resp.content})
                messages.append({"role": "user", "content": REPAIR_MESSAGE_ALFWORLD})

                llm_resp = call_llm(messages, config["model"])
                completion_tokens_step += int(getattr(llm_resp, "completion_tokens", 0) or 0)
                completion_tokens_total += int(getattr(llm_resp, "completion_tokens", 0) or 0)
                parsed = parse_alfworld_react_output(llm_resp.content)
                populate_action_span_features(llm_resp, parsed.get("action"))

            step_record = _build_step_record(
                step_id=step_id,
                incoming_observation_message=current_observation_message,
                parsed=parsed,
                llm_resp=llm_resp,
                completion_tokens_step=completion_tokens_step,
                completion_tokens_total=completion_tokens_total,
            )
            step_record["repair_attempted"] = repair_attempted_for_step

            if parsed.get("parse_error"):
                step_record["repair_failed"] = True
                step_record["tool_error_flag"] = True
                step_record["observation_text"] = "error: could not parse action"
                step_record["tool_result_raw"] = "error: could not parse action"
                steps.append(step_record)
                return _build_trace(
                    task=task,
                    config=config,
                    mode=mode,
                    steps=steps,
                    completion_tokens_total=completion_tokens_total,
                    start_time=start_time,
                    stop_reason="parse_error",
                    benchmark_result=benchmark_result,
                )

            action_text = str(parsed.get("action"))
            try:
                step_result = env_adapter.step(action_text)
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"
                step_record["tool_error_flag"] = True
                step_record["observation_text"] = f"error: {error_text}"
                step_record["tool_result_raw"] = f"error: {error_text}"
                steps.append(step_record)
                return _build_trace(
                    task=task,
                    config=config,
                    mode=mode,
                    steps=steps,
                    completion_tokens_total=completion_tokens_total,
                    start_time=start_time,
                    stop_reason="action_error",
                    benchmark_result=benchmark_result,
                )

            step_record["observation_text"] = step_result.observation_text
            step_record["tool_output"] = step_result.observation_text
            step_record["tool_result_raw"] = step_result.observation_text
            step_record["tool_error_flag"] = False
            step_record["tool_empty_flag"] = not bool(step_result.observation_text.strip())
            step_record["admissible_commands"] = _truncate_admissible(
                step_result.admissible_commands,
                limit=admissible_limit,
            )
            step_record["score"] = float(step_result.score)
            step_record["won"] = bool(step_result.won)
            step_record["done"] = bool(step_result.done)

            benchmark_result = _build_benchmark_result(
                step_result=step_result,
                game_file=str(task.get("game_file")),
            )
            step_record["benchmark_result"] = benchmark_result
            steps.append(step_record)

            if step_result.done:
                stop_reason = "benchmark_terminated" if step_result.won else "env_terminated"
                return _build_trace(
                    task=task,
                    config=config,
                    mode=mode,
                    steps=steps,
                    completion_tokens_total=completion_tokens_total,
                    start_time=start_time,
                    stop_reason=stop_reason,
                    benchmark_result=benchmark_result,
                )

            messages.append({"role": "assistant", "content": llm_resp.content})
            current_observation_message = _render_observation_message(
                step_result.observation_text,
                include_admissible=include_admissible,
                admissible_commands=step_result.admissible_commands,
                admissible_limit=admissible_limit,
            )
            messages.append({"role": "user", "content": current_observation_message})
            step_id += 1

        return _build_trace(
            task=task,
            config=config,
            mode=mode,
            steps=steps,
            completion_tokens_total=completion_tokens_total,
            start_time=start_time,
            stop_reason="max_steps",
            benchmark_result=benchmark_result,
        )
    finally:
        env_adapter.close()
