"""OpenRouter client for chat completions + logprob feature extraction."""

from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests


OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


@dataclass
class LLMResponse:
    content: str
    reasoning_text: Optional[str]
    finish_reason: str
    provider_name: str
    completion_tokens: int

    # Completion-level uncertainty features (full generation, including reasoning)
    completion_token_probability_mean: float
    completion_shannon_entropy_mean: float

    # Action-span uncertainty features (answer-only span)
    action_span_token_probability_mean: Optional[float]
    action_span_shannon_entropy_mean: Optional[float]

    raw_logprobs: List[Dict[str, Any]]
    raw_response: Dict[str, Any]


def _safe_float(value: Any, default: float = -100.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _extract_top_logprob_values(token_obj: Dict[str, Any], fallback_lp: float) -> List[float]:
    top = token_obj.get("top_logprobs")
    if isinstance(top, list) and top:
        values: List[float] = []
        for entry in top:
            if isinstance(entry, dict):
                values.append(_safe_float(entry.get("logprob"), default=-100.0))
            elif isinstance(entry, (int, float)):
                values.append(float(entry))
        if values:
            return values
    return [fallback_lp]


def _entropy_from_logprobs(logprobs: Sequence[float]) -> Optional[float]:
    if not logprobs:
        return None  # parity with repo: invalid/missing -> skip

    log_probs = np.asarray(logprobs, dtype=np.float64)
    probs = np.exp(log_probs)  # no max-shift, matching current repo behavior

    prob_sum = float(np.sum(probs))
    if not np.isfinite(prob_sum) or prob_sum <= 0.0:
        return None

    probs = probs / prob_sum

    # nats (ln), no epsilon
    entropy = -float(np.sum(probs * np.log(probs)))
    return entropy if np.isfinite(entropy) else None


def _completion_features(logprob_tokens: List[Dict[str, Any]]) -> Dict[str, float]:
    if not logprob_tokens:
        return {
            "token_probability_mean": 0.0,
            "entropy_mean": 0.0,
        }

    prob_sum = 0.0
    entropy_sum = 0.0
    entropy_count = 0

    valid_tokens = [tok for tok in logprob_tokens if isinstance(tok, dict)]
    if not valid_tokens:
        return {
            "token_probability_mean": 0.0,
            "entropy_mean": 0.0,
        }

    for token_obj in valid_tokens:
        lp = _safe_float(token_obj.get("logprob"), default=-100.0)
        prob_sum += math.exp(lp)

        top_vals = _extract_top_logprob_values(token_obj, fallback_lp=lp)
        entropy = _entropy_from_logprobs(top_vals)
        if entropy is not None:
            entropy_sum += entropy
            entropy_count += 1

    token_count = len(valid_tokens)
    entropy_mean = float(entropy_sum / entropy_count) if entropy_count > 0 else 0.0
    return {
        "token_probability_mean": float(prob_sum / token_count),
        "entropy_mean": entropy_mean,
    }


def _extract_content(choice: Dict[str, Any]) -> str:
    message = choice.get("message", {}) if isinstance(choice, dict) else {}
    content = message.get("content", "")

    if content is None:
        reasoning = message.get("reasoning")
        if isinstance(reasoning, str) and reasoning.strip():
            return reasoning
        reasoning_details = message.get("reasoning_details")
        if isinstance(reasoning_details, list):
            parts: List[str] = []
            for item in reasoning_details:
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str) and text.strip():
                        parts.append(text)
            if parts:
                return "\n".join(parts)
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)

    return str(content)


def _extract_reasoning_text(choice: Dict[str, Any]) -> Optional[str]:
    message = choice.get("message", {}) if isinstance(choice, dict) else {}

    reasoning = message.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning

    reasoning_details = message.get("reasoning_details")
    if isinstance(reasoning_details, list):
        parts: List[str] = []
        for item in reasoning_details:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text)
        if parts:
            return "\n".join(parts)

    return None


def _extract_provider_name(headers: Dict[str, str], payload: Dict[str, Any]) -> str:
    header_keys = [
        "x-openrouter-provider",
        "x-provider",
        "openrouter-provider",
    ]
    for key in header_keys:
        if key in headers and headers[key]:
            return str(headers[key])

    provider = payload.get("provider")
    if isinstance(provider, str) and provider:
        return provider
    if isinstance(provider, dict):
        for key in ("name", "provider", "id"):
            value = provider.get(key)
            if isinstance(value, str) and value:
                return value

    model_used = payload.get("model")
    if isinstance(model_used, str) and model_used:
        return model_used

    return "unknown"


def _empty_error_response(reason: str, detail: Optional[Dict[str, Any]] = None) -> LLMResponse:
    return LLMResponse(
        content="[LLM_ERROR]",
        reasoning_text=None,
        finish_reason=reason,
        provider_name="unknown",
        completion_tokens=0,
        completion_token_probability_mean=0.0,
        completion_shannon_entropy_mean=0.0,
        action_span_token_probability_mean=None,
        action_span_shannon_entropy_mean=None,
        raw_logprobs=[],
        raw_response=detail or {},
    )


def call_llm(messages: List[Dict[str, str]], model_config: Dict[str, Any]) -> LLMResponse:
    """Call OpenRouter Chat Completions and extract completion-level features."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return _empty_error_response("missing_api_key", detail={"error": "OPENROUTER_API_KEY not set"})

    provider_order_raw = model_config.get("provider_order", ["nextbit"])
    if isinstance(provider_order_raw, str):
        provider_order = [provider_order_raw]
    elif isinstance(provider_order_raw, list):
        provider_order = [str(p) for p in provider_order_raw if str(p).strip()]
    else:
        provider_order = ["nextbit"]

    provider_allow_fallbacks = bool(model_config.get("provider_allow_fallbacks", True))
    provider_only_raw = model_config.get("provider_only")
    if isinstance(provider_only_raw, str):
        provider_only = [provider_only_raw]
    elif isinstance(provider_only_raw, list):
        provider_only = [str(p) for p in provider_only_raw if str(p).strip()]
    else:
        provider_only = []

    provider_payload: Dict[str, Any] = {
        "order": provider_order,
        "allow_fallbacks": provider_allow_fallbacks,
    }
    if provider_only:
        provider_payload["only"] = provider_only

    payload: Dict[str, Any] = {
        "model": model_config["name"],
        "messages": messages,
        "temperature": model_config.get("temperature", 0.2),
        "max_completion_tokens": model_config.get("max_completion_tokens", 64000),
        "top_p": model_config.get("top_p", 1.0),
        "logprobs": bool(model_config.get("logprobs", True)),
        "top_logprobs": int(model_config.get("top_logprobs", 5)),
        "provider": provider_payload,
    }

    reasoning_cfg = model_config.get("reasoning")
    if isinstance(reasoning_cfg, dict):
        payload["reasoning"] = reasoning_cfg

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_error: Optional[Dict[str, Any]] = None
    retry_429 = 0
    retry_5xx = 0
    retry_timeout = 0

    while True:
        try:
            resp = requests.post(
                OPENROUTER_CHAT_URL,
                headers=headers,
                json=payload,
                timeout=30,
            )

            status = resp.status_code
            if status == 429:
                retry_429 += 1
                if retry_429 > 5:
                    return _empty_error_response(
                        "rate_limit_exhausted",
                        detail={"status_code": status, "body": _safe_json(resp)},
                    )
                wait_s = 2 ** retry_429
                time.sleep(wait_s)
                continue

            if status in {500, 502, 503}:
                retry_5xx += 1
                if retry_5xx > 3:
                    return _empty_error_response(
                        "server_error_exhausted",
                        detail={"status_code": status, "body": _safe_json(resp)},
                    )
                time.sleep(3)
                continue

            if status >= 400:
                return _empty_error_response(
                    "http_error",
                    detail={"status_code": status, "body": _safe_json(resp)},
                )

            raw_payload = resp.json()
            headers_lower = {k.lower(): v for k, v in resp.headers.items()}
            choices = raw_payload.get("choices", [])
            choice0 = choices[0] if choices else {}
            if not isinstance(choice0, dict):
                return _empty_error_response(
                    "invalid_response_shape",
                    detail={"error": "choice0_not_dict", "body": raw_payload},
                )

            content = _extract_content(choice0)
            reasoning_text = _extract_reasoning_text(choice0)
            finish_reason = str(choice0.get("finish_reason", "unknown"))
            provider_name = _extract_provider_name(headers_lower, raw_payload)

            choice_logprobs = choice0.get("logprobs")
            if isinstance(choice_logprobs, dict):
                logprob_tokens = choice_logprobs.get("content", [])
            else:
                logprob_tokens = []
            if not isinstance(logprob_tokens, list):
                logprob_tokens = []
            comp = _completion_features(logprob_tokens)
            usage = raw_payload.get("usage", {})
            completion_tokens = _extract_completion_tokens(usage)

            return LLMResponse(
                content=content,
                reasoning_text=reasoning_text,
                finish_reason=finish_reason,
                provider_name=provider_name,
                completion_tokens=completion_tokens,
                completion_token_probability_mean=comp["token_probability_mean"],
                completion_shannon_entropy_mean=comp["entropy_mean"],
                action_span_token_probability_mean=None,
                action_span_shannon_entropy_mean=None,
                raw_logprobs=logprob_tokens,
                raw_response=raw_payload,
            )

        except requests.exceptions.Timeout:
            retry_timeout += 1
            last_error = {"error": "timeout", "retry": retry_timeout}
            if retry_timeout > 3:
                return _empty_error_response("timeout_exhausted", detail=last_error)
            time.sleep(3)

        except Exception as exc:
            last_error = {"error": str(exc)}
            break

    return _empty_error_response("request_exception", detail=last_error)


def _safe_json(resp: requests.Response) -> Dict[str, Any]:
    try:
        payload = resp.json()
        if isinstance(payload, dict):
            return payload
        return {"payload": payload}
    except Exception:
        text = resp.text
        return {"text": text[:1000]}


def _extract_completion_tokens(usage: Any) -> int:
    if not isinstance(usage, dict):
        return 0
    # OpenRouter usually returns completion_tokens. Some providers use output_tokens.
    value = usage.get("completion_tokens", usage.get("output_tokens", 0))
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _token_text(token_obj: Dict[str, Any]) -> str:
    if not isinstance(token_obj, dict):
        return ""
    token = token_obj.get("token")
    if isinstance(token, str):
        return token
    text = token_obj.get("text")
    if isinstance(text, str):
        return text
    return ""


def _find_action_char_span(full_text: str, action_text: str) -> Optional[Tuple[int, int]]:
    action_text = action_text.strip()
    if not action_text:
        return None

    for match in re.finditer(r"(?is)<action>\s*(.*?)\s*</action>", full_text):
        raw_group = match.group(1)
        stripped = raw_group.strip()
        if stripped.lower() == action_text.lower():
            lead = len(raw_group) - len(raw_group.lstrip())
            trail = len(raw_group) - len(raw_group.rstrip())
            start = match.start(1) + lead
            end = match.end(1) - trail
            if end > start:
                return (start, end)

    for match in re.finditer(r"(?is)action\s*:\s*([^\n\r]+)", full_text):
        raw_group = match.group(1)
        stripped = raw_group.strip()
        if stripped.lower() == action_text.lower():
            lead = len(raw_group) - len(raw_group.lstrip())
            trail = len(raw_group) - len(raw_group.rstrip())
            start = match.start(1) + lead
            end = match.end(1) - trail
            if end > start:
                return (start, end)

    idx = full_text.find(action_text)
    if idx >= 0:
        return (idx, idx + len(action_text))

    lower_full = full_text.lower()
    lower_action = action_text.lower()
    idx = lower_full.find(lower_action)
    if idx >= 0:
        return (idx, idx + len(action_text))

    return None


def _slice_tokens_by_char_span(
    token_objs: List[Dict[str, Any]],
    token_texts: List[str],
    char_start: int,
    char_end: int,
) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    cursor = 0

    for token_obj, token_text in zip(token_objs, token_texts):
        start = cursor
        end = cursor + len(token_text)
        cursor = end

        if end <= char_start:
            continue
        if start >= char_end:
            break
        selected.append(token_obj)

    return selected


def populate_action_span_features(llm_response: LLMResponse, action_text: Optional[str]) -> None:
    """Best-effort extraction of Action-only token features from raw token logprobs."""
    llm_response.action_span_token_probability_mean = None
    llm_response.action_span_shannon_entropy_mean = None

    if not action_text:
        return

    logprob_tokens = llm_response.raw_logprobs
    if not logprob_tokens:
        return

    token_texts = [_token_text(tok) for tok in logprob_tokens]
    if not any(token_texts):
        return

    full_text = "".join(token_texts)
    span = _find_action_char_span(full_text, action_text)
    if span is None:
        return

    char_start, char_end = span
    if char_end <= char_start:
        return

    action_tokens = _slice_tokens_by_char_span(logprob_tokens, token_texts, char_start, char_end)
    if not action_tokens:
        return

    features = _completion_features(action_tokens)
    llm_response.action_span_token_probability_mean = features["token_probability_mean"]
    llm_response.action_span_shannon_entropy_mean = features["entropy_mean"]


if __name__ == "__main__":
    # Local smoke test:
    # OPENROUTER_API_KEY=... python -m models.openrouter_client
    test_messages = [{"role": "user", "content": "Say hello."}]
    test_cfg = {
        "name": "google/gemma-4-26b-a4b-it",
        "provider_order": ["nextbit"],
        "temperature": 0.2,
        "max_completion_tokens": 64000,
        "top_p": 1.0,
        "logprobs": True,
        "top_logprobs": 5,
    }
    response = call_llm(test_messages, test_cfg)
    print("content:", response.content)
    print("provider_name:", response.provider_name)
    print("completion_token_probability_mean:", response.completion_token_probability_mean)
    print("completion_shannon_entropy_mean:", response.completion_shannon_entropy_mean)
