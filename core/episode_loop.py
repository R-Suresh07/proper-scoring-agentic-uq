"""Core episode execution loop for ReAct and AUQ-UAM modes."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from core.react_parser import classify_action, parse_auq_output, parse_react_output
from evaluators.hotpotqa_metrics import exact_match, normalize_answer, token_f1
from models.openrouter_client import call_llm, populate_action_span_features
from prompts.few_shots import get_few_shots
from tools.strategyqa_es_search import build_tool_from_config
from tools.wiki_lookup import wiki_lookup
from tools.wiki_search import wiki_search


REPAIR_MESSAGE_TEMPLATE = (
    "Your response could not be parsed. Please respond using exactly this format:\n\n"
    "<think>brief reasoning</think>\n"
    "<action>{action_format}</action>\n\n"
    "Output only these two tags and no extra text."
)

REPAIR_MESSAGE_AUQ_TEMPLATE = (
    "Your response could not be parsed. Please respond using exactly this format:\n\n"
    "<think>brief reasoning</think>\n"
    "<action>{action_format}</action>\n"
    "<confidence>0.XX</confidence>\n"
    "<explanation>one non-empty sentence</explanation>\n\n"
    "Output only these four tags and no extra text."
)

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_by_mode(mode: str, text: str) -> Dict[str, Any]:
    if mode == "react_logits":
        return parse_react_output(text)
    return parse_auq_output(text)


def _resolve_finish_mode(config: Dict[str, Any]) -> str:
    agent_cfg = config.get("agent") or {}
    dataset_name = str((config.get("dataset") or {}).get("name", "")).strip().lower()
    finish_mode = str(agent_cfg.get("finish_mode", "")).strip().lower()
    if finish_mode in {"binary", "freeform"}:
        return finish_mode
    if dataset_name == "hotpotqa":
        return "freeform"
    return "binary"


def _action_format_for_finish_mode(finish_mode: str) -> str:
    if finish_mode == "freeform":
        return "Search[query] or Lookup[keyword] or Finish[answer]"
    return "Search[query] or Lookup[keyword] or Finish[yes/no]"


def _repair_message_for(mode: str, finish_mode: str) -> str:
    action_format = _action_format_for_finish_mode(finish_mode)
    if mode == "react_logits":
        return REPAIR_MESSAGE_TEMPLATE.format(action_format=action_format)
    return REPAIR_MESSAGE_AUQ_TEMPLATE.format(action_format=action_format)


def _resolve_search_backend(config: Dict[str, Any]) -> str:
    search_cfg = config.get("search") or {}
    backend = str(search_cfg.get("backend", "wikipedia_api")).strip().lower()
    aliases = {
        "wiki": "wikipedia_api",
        "wikipedia": "wikipedia_api",
        "wikipedia_api": "wikipedia_api",
        "strategyqa_es": "strategyqa_local_es",
        "local_es": "strategyqa_local_es",
        "strategyqa_local_es": "strategyqa_local_es",
    }
    if backend not in aliases:
        raise ValueError(
            "Unsupported search backend "
            f"'{backend}'. Expected one of: wikipedia_api, strategyqa_local_es."
        )
    return aliases[backend]


def build_initial_messages(task: Dict[str, Any], config: Dict[str, Any], mode: str) -> List[Dict[str, str]]:
    prompt_path = config["agent"]["prompt_template"]
    if not os.path.exists(prompt_path):
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    with open(prompt_path, "r", encoding="utf-8") as f:
        system_prompt = f.read().strip()

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if bool(config.get("agent", {}).get("include_few_shots", True)):
        messages.extend(get_few_shots(mode))
    messages.append({"role": "user", "content": f"Question: {task['question']}"})
    return messages


def build_step_record(
    step_id: int,
    parsed: Dict[str, Any],
    llm_resp: Any,
    mode: str,
    completion_tokens_step: int,
    completion_tokens_total: int,
    finish_mode: str,
    obs: Optional[str] = None,
    tool_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    action_type, action_arg = classify_action(parsed.get("action") or "", finish_mode=finish_mode)
    tool_meta = tool_meta or {}

    record: Dict[str, Any] = {
        "step_id": step_id,
        "raw_completion_text": llm_resp.content,
        "raw_reasoning_text": llm_resp.reasoning_text,
        "thought": parsed.get("thought"),
        "action_text": parsed.get("action"),
        "parsed_action_type": action_type,
        "observation_text": obs,
        "tool_name": action_type if action_type in ("search", "lookup") else None,
        "tool_args": action_arg if action_type in ("search", "lookup") else None,
        "tool_output": obs,
        "tool_error_flag": bool(tool_meta.get("error", False)),
        "tool_empty_flag": bool(tool_meta.get("empty", False)),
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
        "timestamp": _utc_now_iso(),
    }

    if mode == "auq_uam":
        record["verbalized_confidence"] = parsed.get("confidence")
        record["verbalized_rationale"] = parsed.get("explanation")

    return record


def build_trace(
    task: Dict[str, Any],
    config: Dict[str, Any],
    mode: str,
    steps: List[Dict[str, Any]],
    start_time: float,
    predicted_answer: Optional[str],
    stop_reason: str,
    completion_tokens_total: int,
) -> Dict[str, Any]:
    dataset_name = str(config.get("dataset", {}).get("name", "")).strip().lower()
    gold_answer = str(task.get("gold_answer", ""))
    predicted = predicted_answer if predicted_answer is not None else ""
    predicted_answer_normalized = None
    gold_answer_normalized = None
    answer_em = None
    answer_f1 = None

    if dataset_name == "hotpotqa":
        predicted_answer_normalized = normalize_answer(predicted)
        gold_answer_normalized = normalize_answer(gold_answer)
        answer_em = exact_match(predicted, gold_answer)
        answer_f1 = token_f1(predicted, gold_answer)
        final_outcome = int(answer_em)
    else:
        predicted_answer_normalized = predicted.lower().strip() if predicted else ""
        gold_answer_normalized = gold_answer.lower().strip()
        answer_em = int(
            bool(predicted_answer) and predicted_answer_normalized == gold_answer_normalized
        )
        answer_f1 = float(answer_em)
        final_outcome = int(answer_em)

    run_success = stop_reason == "finish"

    return {
        "dataset_name": config["dataset"]["name"],
        "task_id": task["task_id"],
        "episode_id": f"{mode}_{task['task_id']}",
        "model_name": config["model"]["name"],
        "mode": mode,
        "prompt_template_version": config["agent"].get("prompt_template_version", "v1"),
        "max_steps": int(config["agent"]["max_steps"]),
        "final_outcome_Y": final_outcome,
        "run_success": run_success,
        "predicted_answer": predicted_answer,
        "predicted_answer_normalized": predicted_answer_normalized,
        "gold_answer": gold_answer,
        "gold_answer_normalized": gold_answer_normalized,
        "answer_em": answer_em,
        "answer_f1": answer_f1,
        "stop_reason": stop_reason,
        "censor_flag": stop_reason != "finish",
        "termination_step": steps[-1]["step_id"] if steps else -1,
        "total_steps": len(steps),
        "completion_tokens_total": int(completion_tokens_total),
        "wallclock_seconds": round(time.time() - start_time, 6),
        "steps": steps,
    }


def run_episode(task: Dict[str, Any], config: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Run one full agent episode for a configured QA task."""
    messages = build_initial_messages(task, config, mode)
    steps: List[Dict[str, Any]] = []
    start_time = time.time()
    wiki_state: Dict[str, str] = {"current_query": "", "current_title": "", "current_passage": ""}
    search_backend = _resolve_search_backend(config)
    local_es_search_tool = (
        build_tool_from_config(config) if search_backend == "strategyqa_local_es" else None
    )

    max_steps = int(config["agent"]["max_steps"])
    max_repairs = int(config["agent"].get("max_repair_attempts", 1))
    finish_mode = _resolve_finish_mode(config)
    completion_tokens_total = 0

    step_id = 0
    while step_id < max_steps:
        completion_tokens_step = 0
        llm_resp = call_llm(messages, config["model"])
        completion_tokens_step += int(getattr(llm_resp, "completion_tokens", 0) or 0)
        completion_tokens_total += int(getattr(llm_resp, "completion_tokens", 0) or 0)
        parsed = _parse_by_mode(mode, llm_resp.content)
        action_type, action_arg = classify_action(
            parsed.get("action") or "", finish_mode=finish_mode
        )
        populate_action_span_features(llm_resp, parsed.get("action"))

        repair_attempted_for_step = False
        repair_message = _repair_message_for(mode, finish_mode)

        repair_count = 0
        while (action_type == "invalid" or parsed.get("parse_error")) and repair_count < max_repairs:
            repair_attempted_for_step = True
            repair_count += 1

            # For react_logits, avoid feeding malformed assistant output back into context.
            # This prevents the model from continuing the same malformed response.
            if mode != "react_logits":
                messages.append({"role": "assistant", "content": llm_resp.content})
            messages.append({"role": "user", "content": repair_message})

            llm_resp = call_llm(messages, config["model"])
            completion_tokens_step += int(getattr(llm_resp, "completion_tokens", 0) or 0)
            completion_tokens_total += int(getattr(llm_resp, "completion_tokens", 0) or 0)
            parsed = _parse_by_mode(mode, llm_resp.content)
            action_type, action_arg = classify_action(
                parsed.get("action") or "", finish_mode=finish_mode
            )
            populate_action_span_features(llm_resp, parsed.get("action"))

        if action_type == "invalid" or parsed.get("parse_error"):
            step_record = build_step_record(
                step_id,
                parsed,
                llm_resp,
                mode,
                completion_tokens_step=completion_tokens_step,
                completion_tokens_total=completion_tokens_total,
                finish_mode=finish_mode,
                obs=None,
                tool_meta={"error": True, "empty": False},
            )
            step_record["repair_attempted"] = repair_attempted_for_step
            step_record["repair_failed"] = True
            steps.append(step_record)
            return build_trace(
                task,
                config,
                mode,
                steps,
                start_time,
                predicted_answer=None,
                stop_reason="parse_error",
                completion_tokens_total=completion_tokens_total,
            )

        step_record = build_step_record(
            step_id,
            parsed,
            llm_resp,
            mode,
            completion_tokens_step=completion_tokens_step,
            completion_tokens_total=completion_tokens_total,
            finish_mode=finish_mode,
        )
        step_record["repair_attempted"] = repair_attempted_for_step

        if action_type == "finish":
            predicted_answer = action_arg.strip()
            step_record["observation_text"] = None
            step_record["tool_output"] = None
            step_record["tool_error_flag"] = False
            step_record["tool_empty_flag"] = False
            steps.append(step_record)
            return build_trace(
                task,
                config,
                mode,
                steps,
                start_time,
                predicted_answer=predicted_answer,
                stop_reason="finish",
                completion_tokens_total=completion_tokens_total,
            )

        if action_type == "search":
            if search_backend == "strategyqa_local_es" and local_es_search_tool is not None:
                obs, tool_meta = local_es_search_tool.search(action_arg, state=wiki_state)
            else:
                obs, tool_meta = wiki_search(action_arg, state=wiki_state)
        elif action_type == "lookup":
            obs, tool_meta = wiki_lookup(action_arg, state=wiki_state)
        else:
            obs = f"Invalid action: {action_type}"
            tool_meta = {"error": True, "empty": False}

        step_record["observation_text"] = obs
        step_record["tool_output"] = obs
        step_record["tool_error_flag"] = bool(tool_meta.get("error", False))
        step_record["tool_empty_flag"] = bool(tool_meta.get("empty", False))

        steps.append(step_record)

        messages.append({"role": "assistant", "content": llm_resp.content})
        messages.append({"role": "user", "content": f"Observation: {obs}"})

        step_id += 1

    return build_trace(
        task,
        config,
        mode,
        steps,
        start_time,
        predicted_answer=None,
        stop_reason="max_steps",
        completion_tokens_total=completion_tokens_total,
    )
