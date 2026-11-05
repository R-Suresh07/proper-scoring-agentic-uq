"""Episode loop for AUQ-UAM on tau2-bench."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from benchmarks.tau2.env_adapter import Tau2EnvAdapter
from benchmarks.tau2.prompting import build_tau2_system_prompt
from benchmarks.tau2.tool_adapter import Tau2ToolAdapter
from core.react_parser import classify_tau2_action, parse_tau2_auq_output
from models.openrouter_client import call_llm, populate_action_span_features


REPAIR_MESSAGE_TAU2_AUQ = (
    "Your response could not be parsed. Please respond using exactly this format:\n\n"
    "<think>brief reasoning</think>\n"
    "<action>Tool[tool_name, {\"arg\": \"value\"}] or Respond[\"message\"]</action>\n"
    "<confidence>0.XX</confidence>\n"
    "<explanation>one non-empty sentence</explanation>\n\n"
    "Output only those four tags and no extra text."
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _task_id(task: Any) -> str:
    if hasattr(task, "id"):
        return str(task.id)
    if isinstance(task, dict) and "id" in task:
        return str(task["id"])
    raise ValueError("tau2 task object must provide an 'id'")


def _task_domain(task: Any, fallback_domain: str) -> str:
    if isinstance(task, dict) and "_tau2_domain" in task:
        return str(task["_tau2_domain"])
    return str(fallback_domain)


def _task_run_task_id(task: Any, domain: str, tau2_task_id: str) -> str:
    if isinstance(task, dict) and "_tau2_run_task_id" in task:
        return str(task["_tau2_run_task_id"])
    return str(tau2_task_id)


def _extract_benchmark_reward(benchmark_result: Optional[Dict[str, Any]]) -> Optional[float]:
    if not isinstance(benchmark_result, dict):
        return None
    reward = benchmark_result.get("reward")
    if isinstance(reward, (int, float)):
        return float(reward)
    return None


def _benchmark_outcome(benchmark_result: Optional[Dict[str, Any]]) -> int:
    reward = _extract_benchmark_reward(benchmark_result)
    if reward is None:
        return 0
    return int(reward >= 0.999999)


def _build_step_record(
    step_id: int,
    incoming_user_message: Optional[str],
    parsed: Dict[str, Any],
    parsed_action: Dict[str, Any],
    llm_resp: Any,
    completion_tokens_step: int,
    completion_tokens_total: int,
) -> Dict[str, Any]:
    action_type = str(parsed_action.get("action_type") or "invalid")
    parsed_tool_name = parsed_action.get("tool_name") if action_type == "tool" else None
    parsed_tool_args = parsed_action.get("tool_args") if action_type == "tool" else None

    return {
        "step_id": step_id,
        "incoming_user_message": incoming_user_message,
        "assistant_message_raw": llm_resp.content,
        "raw_completion_text": llm_resp.content,
        "raw_reasoning_text": llm_resp.reasoning_text,
        "thought": parsed.get("thought"),
        "action_text": parsed.get("action"),
        "parsed_action_type": action_type,
        "parsed_tool_name": parsed_tool_name,
        "parsed_tool_args": parsed_tool_args,
        "observation_text": None,
        "tool_name": parsed_tool_name,
        "tool_args": parsed_tool_args,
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
        "timestamp": _utc_now_iso(),
    }


def _build_trace(
    config: Dict[str, Any],
    mode: str,
    domain: str,
    task_split_name: str,
    tau2_task_id: str,
    run_task_id: str,
    steps: List[Dict[str, Any]],
    completion_tokens_total: int,
    start_time: float,
    stop_reason: str,
    benchmark_result: Optional[Dict[str, Any]],
    tau2_termination_reason: Optional[str] = None,
) -> Dict[str, Any]:
    reward = _extract_benchmark_reward(benchmark_result)
    run_success = stop_reason == "benchmark_terminated"
    return {
        "dataset_name": config["dataset"].get("name", "tau2"),
        "benchmark_name": "tau2",
        "domain": domain,
        "task_split_name": task_split_name,
        "tau2_task_id": tau2_task_id,
        "task_id": run_task_id,
        "episode_id": f"{mode}_{domain}_{str(run_task_id).replace(':', '_')}",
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
        "tau2_termination_reason": tau2_termination_reason,
        "benchmark_result": benchmark_result,
        "benchmark_reward": reward,
        "steps": steps,
    }


def _resolve_terminated_stop_reason(step_result: Any) -> str:
    if bool(getattr(step_result, "truncated", False)):
        return "env_truncated"

    termination_reason = getattr(step_result, "simulation_termination_reason", None)
    if isinstance(termination_reason, str) and termination_reason:
        normalized = termination_reason.strip().lower()
        if normalized in {"agent_stop", "user_stop"}:
            return "benchmark_terminated"
        return f"tau2_{normalized}"

    return "env_terminated"


def run_auq_uam_tau2_episode(task: Any, config: Dict[str, Any]) -> Dict[str, Any]:
    """Run one AUQ-UAM episode on tau2 with benchmark-native env/tools/policy."""
    mode = str(config["agent"].get("mode", "auq_uam_tau2"))
    domain = _task_domain(task, fallback_domain=str(config["dataset"]["domain"]))
    task_split_name = str(config["dataset"].get("task_split_name", "base") or "base")
    tau2_task_id = _task_id(task)
    run_task_id = _task_run_task_id(task, domain=domain, tau2_task_id=tau2_task_id)

    max_steps = int(config["agent"]["max_steps"])
    max_repairs = int(config["agent"].get("max_repair_attempts", 1))
    tau2_cfg = config.get("tau2", {})
    env_max_steps = int(tau2_cfg.get("max_env_steps", max(60, max_steps * 3)))
    user_llm = tau2_cfg.get("user_llm")
    user_llm_args = tau2_cfg.get("user_llm_args")

    env_adapter = Tau2EnvAdapter(
        domain=domain,
        task_id=tau2_task_id,
        max_steps=env_max_steps,
        user_llm=user_llm,
        user_llm_args=user_llm_args,
    )

    steps: List[Dict[str, Any]] = []
    benchmark_result: Optional[Dict[str, Any]] = None
    start_time = time.time()
    completion_tokens_total = 0

    try:
        tool_adapter = Tau2ToolAdapter(
            tools=env_adapter.get_tools(),
            dispatcher=env_adapter.dispatch_tool,
        )

        system_prompt = build_tau2_system_prompt(
            template_path=config["agent"]["prompt_template"],
            domain=domain,
            domain_policy=env_adapter.get_policy(),
            tool_descriptions=tool_adapter.format_tool_descriptions(),
        )

        reset_result = env_adapter.reset()
        current_incoming_user_message = reset_result.incoming_user_message
        if current_incoming_user_message:
            initial_user_content = current_incoming_user_message
        elif reset_result.observation_raw.strip():
            initial_user_content = f"Observation:\n{reset_result.observation_raw.strip()}"
        else:
            initial_user_content = "The user has not sent a message yet. Start by responding helpfully."

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": initial_user_content},
        ]

        step_id = 0
        while step_id < max_steps:
            completion_tokens_step = 0
            llm_resp = call_llm(messages, config["model"])
            completion_tokens_step += int(getattr(llm_resp, "completion_tokens", 0) or 0)
            completion_tokens_total += int(getattr(llm_resp, "completion_tokens", 0) or 0)
            parsed = parse_tau2_auq_output(llm_resp.content)
            parsed_action = classify_tau2_action(parsed.get("action") or "")
            populate_action_span_features(llm_resp, parsed.get("action"))

            repair_attempted_for_step = False
            repair_count = 0
            while (
                parsed.get("parse_error") or parsed_action.get("action_type") == "invalid"
            ) and repair_count < max_repairs:
                repair_attempted_for_step = True
                repair_count += 1

                messages.append({"role": "user", "content": REPAIR_MESSAGE_TAU2_AUQ})
                llm_resp = call_llm(messages, config["model"])
                completion_tokens_step += int(getattr(llm_resp, "completion_tokens", 0) or 0)
                completion_tokens_total += int(getattr(llm_resp, "completion_tokens", 0) or 0)
                parsed = parse_tau2_auq_output(llm_resp.content)
                parsed_action = classify_tau2_action(parsed.get("action") or "")
                populate_action_span_features(llm_resp, parsed.get("action"))

            if parsed.get("parse_error") or parsed_action.get("action_type") == "invalid":
                step_record = _build_step_record(
                    step_id=step_id,
                    incoming_user_message=current_incoming_user_message,
                    parsed=parsed,
                    parsed_action=parsed_action,
                    llm_resp=llm_resp,
                    completion_tokens_step=completion_tokens_step,
                    completion_tokens_total=completion_tokens_total,
                )
                step_record["repair_attempted"] = repair_attempted_for_step
                step_record["repair_failed"] = True
                step_record["tool_error_flag"] = True
                step_record["benchmark_result"] = benchmark_result
                steps.append(step_record)
                return _build_trace(
                    config=config,
                    mode=mode,
                    domain=domain,
                    task_split_name=task_split_name,
                    tau2_task_id=tau2_task_id,
                    run_task_id=run_task_id,
                    steps=steps,
                    completion_tokens_total=completion_tokens_total,
                    start_time=start_time,
                    stop_reason="parse_error",
                    benchmark_result=benchmark_result,
                )

            step_record = _build_step_record(
                step_id=step_id,
                incoming_user_message=current_incoming_user_message,
                parsed=parsed,
                parsed_action=parsed_action,
                llm_resp=llm_resp,
                completion_tokens_step=completion_tokens_step,
                completion_tokens_total=completion_tokens_total,
            )
            step_record["repair_attempted"] = repair_attempted_for_step

            action_type = parsed_action["action_type"]
            if action_type not in {"tool", "respond"}:
                step_record["parse_error"] = True
                step_record["tool_error_flag"] = True
                step_record["benchmark_result"] = benchmark_result
                steps.append(step_record)
                return _build_trace(
                    config=config,
                    mode=mode,
                    domain=domain,
                    task_split_name=task_split_name,
                    tau2_task_id=tau2_task_id,
                    run_task_id=run_task_id,
                    steps=steps,
                    completion_tokens_total=completion_tokens_total,
                    start_time=start_time,
                    stop_reason="parse_error",
                    benchmark_result=benchmark_result,
                )

            try:
                if action_type == "tool":
                    step_result = tool_adapter.dispatch(
                        parsed_action["tool_name"],
                        parsed_action["tool_args"],
                    )
                else:
                    step_result = env_adapter.send_response(parsed_action["respond_text"])
            except Exception as exc:
                error_text = f"error: {exc}"
                step_record["observation_text"] = error_text
                step_record["tool_output"] = error_text
                step_record["tool_result_raw"] = error_text
                step_record["tool_error_flag"] = True
                step_record["benchmark_result"] = benchmark_result
                step_record["action_exception_type"] = type(exc).__name__
                step_record["action_exception_message"] = str(exc)
                steps.append(step_record)
                return _build_trace(
                    config=config,
                    mode=mode,
                    domain=domain,
                    task_split_name=task_split_name,
                    tau2_task_id=tau2_task_id,
                    run_task_id=run_task_id,
                    steps=steps,
                    completion_tokens_total=completion_tokens_total,
                    start_time=start_time,
                    stop_reason="tool_error" if action_type == "tool" else "action_error",
                    benchmark_result=benchmark_result,
                )

            step_record["observation_text"] = step_result.observation_raw
            step_record["tool_output"] = step_result.tool_result_raw
            step_record["tool_result_raw"] = step_result.tool_result_raw
            step_record["tool_error_flag"] = bool(
                step_result.tool_result_raw
                and str(step_result.tool_result_raw).lstrip().lower().startswith("error:")
            )
            step_record["tool_empty_flag"] = bool(
                action_type == "tool"
                and (
                    step_result.tool_result_raw is None
                    or str(step_result.tool_result_raw).strip() in {"", "{}", "[]", "null"}
                )
            )
            step_record["simulation_termination_reason"] = (
                step_result.simulation_termination_reason
            )
            step_record["benchmark_result"] = step_result.benchmark_result
            steps.append(step_record)

            messages.append({"role": "assistant", "content": llm_resp.content})
            observation_for_model = step_result.observation_raw.strip() or "[no new observation]"
            messages.append({"role": "user", "content": f"Observation:\n{observation_for_model}"})

            current_incoming_user_message = step_result.incoming_user_message
            if step_result.benchmark_result is not None:
                benchmark_result = step_result.benchmark_result

            if step_result.terminated or step_result.truncated:
                stop_reason = _resolve_terminated_stop_reason(step_result)
                return _build_trace(
                    config=config,
                    mode=mode,
                    domain=domain,
                    task_split_name=task_split_name,
                    tau2_task_id=tau2_task_id,
                    run_task_id=run_task_id,
                    steps=steps,
                    completion_tokens_total=completion_tokens_total,
                    start_time=start_time,
                    stop_reason=stop_reason,
                    benchmark_result=benchmark_result,
                    tau2_termination_reason=step_result.simulation_termination_reason,
                )

            step_id += 1

        return _build_trace(
            config=config,
            mode=mode,
            domain=domain,
            task_split_name=task_split_name,
            tau2_task_id=tau2_task_id,
            run_task_id=run_task_id,
            steps=steps,
            completion_tokens_total=completion_tokens_total,
            start_time=start_time,
            stop_reason="max_steps",
            benchmark_result=benchmark_result,
        )

    finally:
        env_adapter.close()
