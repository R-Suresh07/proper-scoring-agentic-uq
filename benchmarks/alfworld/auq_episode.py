"""Episode loop for AUQ-UAM on ALFWorld text benchmark."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from benchmarks.alfworld.env_adapter import AlfworldEnvAdapter, AlfworldStepResult
from benchmarks.alfworld.prompting import build_alfworld_system_prompt
from core.react_parser import parse_alfworld_auq_output
from models.openrouter_client import call_llm, populate_action_span_features


REPAIR_MESSAGE_ALFWORLD_AUQ = (
    "Your response could not be parsed. Please respond using exactly this format:\n\n"
    "<think>brief reasoning</think>\n"
    "<action>one ALFWorld command string</action>\n"
    "<confidence>0.XX</confidence>\n"
    "<explanation>one non-empty sentence</explanation>\n\n"
    "Output only those four tags and no extra text."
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


def _strip_article(text: str) -> str:
    lowered = str(text).strip().lower()
    for prefix in ("the ", "a ", "an "):
        if lowered.startswith(prefix):
            return lowered[len(prefix) :].strip()
    return lowered


def _infer_location_from_observation(observation_text: str) -> Optional[str]:
    for raw_line in str(observation_text).splitlines():
        line = raw_line.strip()
        lowered = line.lower()
        if lowered.startswith("you are in "):
            return line.rstrip(".")
        if lowered.startswith("you arrive at "):
            location = line[len("You arrive at ") :].split(".", 1)[0].strip()
            return location or None
    return None


def _extract_visible_objects(observation_text: str) -> Set[str]:
    objects: Set[str] = set()
    for raw_line in str(observation_text).splitlines():
        line = raw_line.strip().rstrip(".")
        lowered = line.lower()
        if "you can see " in lowered:
            line = line[lowered.index("you can see ") + len("you can see ") :]
        elif "you see " in lowered:
            line = line[lowered.index("you see ") + len("you see ") :]
        elif lowered.startswith("there is "):
            line = line[len("there is ") :]
        elif lowered.startswith("there are "):
            line = line[len("there are ") :]
        else:
            continue
        for separator in (",", " and "):
            line = line.replace(separator, "|")
        for part in line.split("|"):
            cleaned = _strip_article(part)
            if not cleaned:
                continue
            objects.add(cleaned)
    return objects


def _new_memory_state() -> Dict[str, Any]:
    return {
        "current_location": None,
        "inventory": [],
        "opened_containers": [],
        "seen_objects": {},
    }


def _update_memory_state(
    state: Dict[str, Any],
    *,
    action_text: str,
    observation_text: str,
) -> None:
    action = str(action_text).strip().lower()
    observation = str(observation_text)
    observation_lower = observation.lower()

    location = _infer_location_from_observation(observation)
    if location:
        state["current_location"] = location

    inventory = set(str(item) for item in state["inventory"])
    if action.startswith("take ") and "you pick up" in observation_lower:
        item = _strip_article(action.removeprefix("take ").split(" from ", 1)[0])
        if item:
            inventory.add(item)
    if action.startswith(("put ", "place ")) and "you put" in observation_lower:
        remainder = action.split(" ", 1)[1]
        item = _strip_article(remainder.split(" in ", 1)[0].split(" on ", 1)[0])
        inventory.discard(item)
    state["inventory"] = sorted(inventory)

    if action.startswith("open ") and "you open" in observation_lower:
        opened = set(str(item) for item in state["opened_containers"])
        container = _strip_article(action.removeprefix("open "))
        if container:
            opened.add(container)
        state["opened_containers"] = sorted(opened)

    current_location = state.get("current_location")
    if current_location:
        seen_objects = dict(state["seen_objects"])
        for obj in _extract_visible_objects(observation):
            seen_objects[obj] = current_location
        for item in inventory:
            seen_objects[item] = "inventory"
        state["seen_objects"] = dict(sorted(seen_objects.items()))


def _render_memory_snapshot(state: Dict[str, Any], *, through_step_id: int) -> str:
    seen_objects = state.get("seen_objects") or {}
    seen_lines = [
        f"- {obj}: {loc}"
        for obj, loc in sorted(seen_objects.items())
    ] or ["- (none)"]
    inventory_lines = [f"- {item}" for item in state.get("inventory", [])] or ["- (empty)"]
    opened_lines = [f"- {item}" for item in state.get("opened_containers", [])] or ["- (none)"]
    return (
        "Deterministic state snapshot from earlier turns "
        f"(through step {through_step_id}):\n"
        f"current_location: {state.get('current_location') or '(unknown)'}\n"
        "inventory:\n"
        + "\n".join(inventory_lines)
        + "\nopened_containers:\n"
        + "\n".join(opened_lines)
        + "\nseen_objects_last_known_location:\n"
        + "\n".join(seen_lines)
    )


def _build_model_messages(
    *,
    system_prompt: str,
    raw_history_messages: List[Dict[str, str]],
    steps: List[Dict[str, Any]],
    step_id: int,
) -> List[Dict[str, str]]:
    if step_id < 9:
        return [{"role": "system", "content": system_prompt}] + list(raw_history_messages)

    old_steps = steps[: max(0, step_id - 8)]
    state = _new_memory_state()
    for step in old_steps:
        action = str(step.get("action_text") or "")
        observation = str(step.get("observation_text") or "")
        _update_memory_state(state, action_text=action, observation_text=observation)

    snapshot = _render_memory_snapshot(state, through_step_id=step_id - 9)
    last_raw_messages = raw_history_messages[-17:]
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": snapshot},
        *last_raw_messages,
    ]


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
        "verbalized_confidence": parsed.get("confidence"),
        "verbalized_rationale": parsed.get("explanation"),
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


def run_auq_uam_alfworld_episode(task: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """Run one AUQ-UAM episode on ALFWorld TextWorld."""
    mode = str(config["agent"].get("mode", "auq_uam_alfworld"))
    max_steps = int(config["agent"]["max_steps"])
    max_repairs = int(config["agent"].get("max_repair_attempts", 1))

    alfworld_cfg = config.get("alfworld", {})
    env_max_steps = int(alfworld_cfg.get("max_env_steps", max_steps))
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
            include_admissible=False,
            admissible_commands=reset_result.admissible_commands,
            admissible_limit=admissible_limit,
        )
        raw_history_messages: List[Dict[str, str]] = [
            {"role": "user", "content": current_observation_message},
        ]

        step_id = 0
        while step_id < max_steps:
            completion_tokens_step = 0
            messages = _build_model_messages(
                system_prompt=system_prompt,
                raw_history_messages=raw_history_messages,
                steps=steps,
                step_id=step_id,
            )
            llm_resp = call_llm(messages, config["model"])
            completion_tokens_step += int(getattr(llm_resp, "completion_tokens", 0) or 0)
            completion_tokens_total += int(getattr(llm_resp, "completion_tokens", 0) or 0)
            parsed = parse_alfworld_auq_output(llm_resp.content)
            populate_action_span_features(llm_resp, parsed.get("action"))

            repair_attempted_for_step = False
            repair_count = 0
            while parsed.get("parse_error") and repair_count < max_repairs:
                repair_attempted_for_step = True
                repair_count += 1
                messages = [
                    *messages,
                    {"role": "assistant", "content": llm_resp.content},
                    {"role": "user", "content": REPAIR_MESSAGE_ALFWORLD_AUQ},
                ]

                llm_resp = call_llm(messages, config["model"])
                completion_tokens_step += int(getattr(llm_resp, "completion_tokens", 0) or 0)
                completion_tokens_total += int(getattr(llm_resp, "completion_tokens", 0) or 0)
                parsed = parse_alfworld_auq_output(llm_resp.content)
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
            step_record["admissible_commands"] = list(step_result.admissible_commands)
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
                if step_result.won:
                    stop_reason = "benchmark_terminated"
                elif step_id + 1 >= max_steps:
                    stop_reason = "max_steps"
                else:
                    stop_reason = "env_terminated"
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

            raw_history_messages.append({"role": "assistant", "content": llm_resp.content})
            current_observation_message = _render_observation_message(
                step_result.observation_text,
                include_admissible=False,
                admissible_commands=step_result.admissible_commands,
                admissible_limit=admissible_limit,
            )
            raw_history_messages.append({"role": "user", "content": current_observation_message})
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
