"""Parsers for ReAct and AUQ-UAM outputs."""

import ast
import json
import re
from typing import Any, Dict, Optional, Tuple


_THINK_TAG_RE = re.compile(r"(?is)<think>\s*(.*?)\s*</think>")
_ACTION_TAG_RE = re.compile(r"(?is)<action>\s*(.*?)\s*</action>")
_ACTION_RE = re.compile(r"(?is)\baction\s*:\s*([^\n\r]+)")
_THOUGHT_RE = re.compile(r"(?is)\bthought\s*:\s*(.*?)(?:\n\s*action\s*:|$)")
_ACTION_FALLBACK_RE = re.compile(r"(?is)\b(?:search|lookup|finish)\s*\[[^\]\n\r]+\]")
_WEBSHOP_ACTION_FALLBACK_RE = re.compile(r"(?is)\b(?:search|click)\s*\[[^\]\n\r]+\]")
_CONFIDENCE_RE = re.compile(r"(?is)<confidence>\s*([+-]?(?:\d+\.\d+|\d+|\.\d+))\s*</confidence>")
_EXPLANATION_RE = re.compile(r"(?is)<explanation>\s*(.*?)\s*</explanation>")
_TAU2_ACTION_FALLBACK_RE = re.compile(
    r'(?is)\b(?:tool\s*\[[^\]\n\r]+\]|respond\s*\[(?:"[^"\n\r]*"|\'[^\']*\')\])'
)
_ALFWORLD_ACTION_WRAPPER_RE = re.compile(r"(?is)^action\s*\[(.*)\]\s*$")
_RESPOND_WRAPPER_RE = re.compile(r"(?is)^respond\s*\[(.*)\]\s*$")
_WEBSHOP_ACTION_RE = re.compile(r"(?is)^(search|click)\s*\[(.*)\]\s*$")

_JSON_ACTION_RE = re.compile(r'(?is)"action"\s*:\s*"?(search|lookup|finish)"?')
_JSON_STRING_VALUE_TPL = r'(?is)"{key}"\s*:\s*"([^"\n\r]+)"'
_FINAL_ANSWER_PATTERNS = [
    re.compile(r"(?is)\b(?:final answer|answer is)\s*[:=]?\s*(yes|no)\b"),
    re.compile(r"(?is)\banswer\s+(?:is|should\s+be|would\s+be|appears\s+to\s+be|seems\s+to\s+be)\s+(yes|no)\b"),
    re.compile(r"(?is)\blet\s+me\s+finish\s+with\s+(yes|no)\b"),
    re.compile(r"(?is)\b(?:therefore|thus|so)\s*,?\s*(?:the\s+)?answer\s+(?:is|would\s+be|should\s+be)?\s*(yes|no)\b"),
    re.compile(r"(?is)\bmy\s+answer\s+(?:is|would\s+be|should\s+be)?\s*(yes|no)\b"),
]


def _extract_thought(text: str) -> Optional[str]:
    tag_match = _THINK_TAG_RE.search(text)
    if tag_match:
        thought = tag_match.group(1).strip()
        return thought or None

    match = _THOUGHT_RE.search(text)
    if not match:
        return None
    thought = match.group(1).strip()
    return thought or None


def _extract_action(text: str) -> Optional[str]:
    tag_match = _ACTION_TAG_RE.search(text)
    if tag_match:
        action = tag_match.group(1).strip()
        return action or None

    match = _ACTION_RE.search(text)
    if not match:
        return None
    action = match.group(1).strip()
    return action or None


def _extract_json_value(text: str, keys: Tuple[str, ...]) -> Optional[str]:
    for key in keys:
        pattern = re.compile(_JSON_STRING_VALUE_TPL.format(key=re.escape(key)))
        match = pattern.search(text)
        if match:
            value = match.group(1).strip()
            if value:
                return value
    return None


def _extract_action_fallback(text: str) -> Optional[str]:
    # Native ReAct bracket action anywhere in text.
    match = _ACTION_FALLBACK_RE.search(text)
    if match:
        return match.group(0).strip()

    # JSON-ish tool instruction with explicit action field.
    action_match = _JSON_ACTION_RE.search(text)
    if action_match:
        action_type = action_match.group(1).lower().strip()
        if action_type == "search":
            arg = _extract_json_value(text, ("query", "payload", "search_query", "q", "srsearch"))
            if arg:
                return f"Search[{arg}]"
        elif action_type == "lookup":
            arg = _extract_json_value(text, ("title", "page", "topic", "lookup"))
            if arg:
                return f"Lookup[{arg}]"
        elif action_type == "finish":
            arg = _extract_json_value(text, ("answer", "final_answer", "result", "label"))
            if arg:
                return f"Finish[{arg.strip()}]"

    # JSON-like search without explicit "action".
    search_arg = _extract_json_value(text, ("search_query", "query", "payload", "q"))
    if search_arg:
        return f"Search[{search_arg}]"

    lookup_arg = _extract_json_value(text, ("title", "topic"))
    if lookup_arg:
        return f"Lookup[{lookup_arg}]"

    for pattern in _FINAL_ANSWER_PATTERNS:
        final_match = pattern.search(text)
        if final_match:
            return f"Finish[{final_match.group(1).lower().strip()}]"

    return None


def _extract_tau2_action_fallback(text: str) -> Optional[str]:
    match = _TAU2_ACTION_FALLBACK_RE.search(text)
    if not match:
        return None
    return match.group(0).strip()


def _extract_json_object(text: str) -> Optional[Dict[str, object]]:
    stripped = text.strip()
    if not stripped:
        return None

    candidates = [stripped]
    start = stripped.find("{")
    end = stripped.rfind("}")
    if 0 <= start < end:
        candidates.append(stripped[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _coerce_optional_str(value: object) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    cleaned = str(value).strip()
    return cleaned or None


def parse_react_output(text: str) -> Dict[str, object]:
    """Parse react_logits output into thought/action fields."""
    thought = _extract_thought(text)
    action = _extract_action(text)

    json_obj = _extract_json_object(text)
    if isinstance(json_obj, dict):
        if thought is None:
            thought = _coerce_optional_str(json_obj.get("thought"))
        if action is None:
            action = _coerce_optional_str(json_obj.get("action"))

    if action is None:
        action = _extract_action_fallback(text)

    # Be tolerant if we can still recover a valid action.
    parse_error = action is None

    return {
        "thought": thought,
        "action": action,
        "parse_error": parse_error,
    }


def parse_tau2_react_output(text: str) -> Dict[str, object]:
    """Parse tau2 react output into thought/action fields."""
    thought = _extract_thought(text)
    action = _extract_action(text)

    if action is None:
        action = _extract_tau2_action_fallback(text)

    if thought is None or action is None:
        stripped = text.strip()
        json_obj = None
        # For tau2 we only treat the output as JSON if the entire response is a JSON object.
        # Tool arguments naturally contain braces, so broad brace slicing is too permissive here.
        if stripped.startswith("{") and stripped.endswith("}"):
            json_obj = _extract_json_object(stripped)
        if isinstance(json_obj, dict) and ("action" in json_obj or "thought" in json_obj):
            if thought is None:
                thought = _coerce_optional_str(json_obj.get("thought"))
            if action is None:
                action = _coerce_optional_str(json_obj.get("action"))

    # Graceful fallback: if the model emits plain-text user-facing output
    # (no tagged action and no Tool/Respond bracket form), treat it as Respond.
    if action is None:
        stripped = text.strip()
        if stripped and "<" not in stripped:
            action = f"Respond[{json.dumps(stripped)}]"

    parse_error = action is None

    return {
        "thought": thought,
        "action": action,
        "parse_error": parse_error,
    }


def parse_tau2_auq_output(text: str) -> Dict[str, object]:
    """Parse tau2 AUQ-UAM output into thought/action/confidence/explanation."""
    thought = _extract_thought(text)
    action = _extract_action(text)
    if action is None:
        action = _extract_tau2_action_fallback(text)

    parse_error = action is None

    confidence: Optional[float] = None
    confidence_match = _CONFIDENCE_RE.search(text)
    if confidence_match:
        raw_val = confidence_match.group(1)
        try:
            parsed_val = float(raw_val)
            if parsed_val < 0.0 or parsed_val > 1.0:
                parse_error = True
            confidence = max(0.0, min(1.0, parsed_val))
        except ValueError:
            parse_error = True
    else:
        parse_error = True

    explanation: Optional[str] = None
    explanation_match = _EXPLANATION_RE.search(text)
    if explanation_match:
        explanation = explanation_match.group(1).strip() or None
        if explanation is None:
            parse_error = True
    else:
        parse_error = True

    return {
        "thought": thought,
        "action": action,
        "confidence": confidence,
        "explanation": explanation,
        "parse_error": parse_error,
    }


def _unwrap_alfworld_action(action_text: str) -> Optional[str]:
    text = action_text.strip()
    if not text:
        return None

    action_wrapper_match = _ALFWORLD_ACTION_WRAPPER_RE.match(text)
    if action_wrapper_match:
        text = action_wrapper_match.group(1).strip()
        if not text:
            return None

    respond_match = _RESPOND_WRAPPER_RE.match(text)
    if respond_match:
        payload = _parse_respond_inner(respond_match.group(1))
        return payload

    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        parsed = _parse_respond_inner(text)
        if parsed is not None:
            return parsed

    return text or None


def parse_alfworld_react_output(text: str) -> Dict[str, object]:
    """Parse ALFWorld react output into thought/action fields."""
    thought = _extract_thought(text)
    action = _extract_action(text)

    if action is None:
        stripped = text.strip()
        json_obj = None
        if stripped.startswith("{") and stripped.endswith("}"):
            json_obj = _extract_json_object(stripped)
        if isinstance(json_obj, dict):
            action = _coerce_optional_str(json_obj.get("action"))
            if thought is None:
                thought = _coerce_optional_str(json_obj.get("thought"))

    if action is None:
        stripped = text.strip()
        if stripped and "<" not in stripped:
            action = stripped

    normalized_action = _unwrap_alfworld_action(action) if isinstance(action, str) else None
    parse_error = normalized_action is None

    return {
        "thought": thought,
        "action": normalized_action,
        "parse_error": parse_error,
    }


def parse_alfworld_auq_output(text: str) -> Dict[str, object]:
    """Parse ALFWorld AUQ-UAM output into thought/action/confidence/explanation."""
    parsed = parse_alfworld_react_output(text)
    thought = parsed.get("thought")
    action = parsed.get("action")
    parse_error = bool(parsed.get("parse_error"))

    confidence: Optional[float] = None
    confidence_match = _CONFIDENCE_RE.search(text)
    if confidence_match:
        raw_val = confidence_match.group(1)
        try:
            parsed_val = float(raw_val)
            if parsed_val < 0.0 or parsed_val > 1.0:
                parse_error = True
            confidence = max(0.0, min(1.0, parsed_val))
        except ValueError:
            parse_error = True
    else:
        parse_error = True

    explanation: Optional[str] = None
    explanation_match = _EXPLANATION_RE.search(text)
    if explanation_match:
        explanation = explanation_match.group(1).strip() or None
        if explanation is None:
            parse_error = True
    else:
        parse_error = True

    return {
        "thought": thought,
        "action": action,
        "confidence": confidence,
        "explanation": explanation,
        "parse_error": parse_error,
    }


def _unwrap_webshop_action(action_text: str) -> Optional[str]:
    text = str(action_text).strip()
    if not text:
        return None

    match = _WEBSHOP_ACTION_RE.match(text)
    if match:
        action_name = str(match.group(1)).strip().lower()
        action_arg = str(match.group(2)).strip()
        if not action_arg:
            return None
        if action_name == "search":
            return f"Search[{action_arg}]"
        return f"Click[{action_arg}]"

    fallback_match = _WEBSHOP_ACTION_FALLBACK_RE.search(text)
    if fallback_match:
        return _unwrap_webshop_action(fallback_match.group(0))

    return None


def parse_webshop_auq_output(text: str) -> Dict[str, object]:
    """Parse WebShop AUQ-UAM output into thought/action/confidence/explanation."""
    thought = _extract_thought(text)
    action = _extract_action(text)
    if action is None:
        action = _unwrap_webshop_action(text)
    else:
        action = _unwrap_webshop_action(action)

    parse_error = action is None

    confidence: Optional[float] = None
    confidence_match = _CONFIDENCE_RE.search(text)
    if confidence_match:
        raw_val = confidence_match.group(1)
        try:
            parsed_val = float(raw_val)
            if parsed_val < 0.0 or parsed_val > 1.0:
                parse_error = True
            confidence = max(0.0, min(1.0, parsed_val))
        except ValueError:
            parse_error = True
    else:
        parse_error = True

    explanation: Optional[str] = None
    explanation_match = _EXPLANATION_RE.search(text)
    if explanation_match:
        explanation = explanation_match.group(1).strip() or None
        if explanation is None:
            parse_error = True
    else:
        parse_error = True

    return {
        "thought": thought,
        "action": action,
        "confidence": confidence,
        "explanation": explanation,
        "parse_error": parse_error,
    }


def parse_auq_output(text: str) -> Dict[str, object]:
    """Parse AUQ-UAM output into Thought/Action/confidence/explanation."""
    thought = _extract_thought(text)
    action = _extract_action(text)
    if action is None:
        action = _extract_action_fallback(text)

    parse_error = action is None

    confidence: Optional[float] = None
    confidence_match = _CONFIDENCE_RE.search(text)
    if confidence_match:
        raw_val = confidence_match.group(1)
        try:
            parsed_val = float(raw_val)
            if parsed_val < 0.0 or parsed_val > 1.0:
                parse_error = True
            confidence = max(0.0, min(1.0, parsed_val))
        except ValueError:
            parse_error = True
    else:
        parse_error = True

    explanation: Optional[str] = None
    explanation_match = _EXPLANATION_RE.search(text)
    if explanation_match:
        explanation = explanation_match.group(1).strip() or None
        if explanation is None:
            parse_error = True
    else:
        parse_error = True

    return {
        "thought": thought,
        "action": action,
        "confidence": confidence,
        "explanation": explanation,
        "parse_error": parse_error,
    }


def classify_action(action_str: str, finish_mode: str = "binary") -> Tuple[str, str]:
    """Classify action text into search/lookup/finish/invalid with argument."""
    if not action_str:
        return "invalid", ""

    text = action_str.strip()
    normalized_finish_mode = str(finish_mode or "binary").strip().lower()
    if normalized_finish_mode not in {"binary", "freeform"}:
        normalized_finish_mode = "binary"

    for action_type in ("search", "lookup", "finish"):
        pattern = re.compile(rf"^{action_type}\s*\[(.*)\]\s*$", re.IGNORECASE)
        match = pattern.match(text)
        if not match:
            continue

        arg = match.group(1).strip()
        if action_type == "finish":
            if normalized_finish_mode == "freeform":
                if arg:
                    return "finish", arg
                return "invalid", text
            answer = arg.lower()
            if answer in {"yes", "no"}:
                return "finish", answer
            return "invalid", text

        return action_type, arg

    return "invalid", text


def _find_top_level_comma(text: str) -> int:
    depth = 0
    in_string = False
    string_quote = ""
    escaped = False

    for idx, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
                continue
            if ch == "\\":
                escaped = True
                continue
            if ch == string_quote:
                in_string = False
            continue

        if ch in {'"', "'"}:
            in_string = True
            string_quote = ch
            continue
        if ch in "{[":
            depth += 1
            continue
        if ch in "}]":
            depth = max(0, depth - 1)
            continue
        if ch == "," and depth == 0:
            return idx
    return -1


def _parse_respond_inner(text: str) -> Optional[str]:
    inner = text.strip()
    if not inner:
        return None

    # Most compliant format: quoted string inside Respond[...].
    if (inner.startswith('"') and inner.endswith('"')) or (
        inner.startswith("'") and inner.endswith("'")
    ):
        quote = inner[0]
        try:
            parsed = ast.literal_eval(inner)
        except (ValueError, SyntaxError):
            # Keep parsing permissive here:
            # model outputs often include literal newlines inside quoted payloads,
            # which are invalid Python string literals but still safe to pass through.
            parsed = None
        if isinstance(parsed, str):
            cleaned = parsed.strip()
            return cleaned or None
        # Best-effort fallback for malformed quoted payloads.
        unquoted = inner[1:-1] if inner.endswith(quote) else inner
        cleaned_unquoted = unquoted.strip()
        if cleaned_unquoted:
            return cleaned_unquoted

    # Tolerate JSON string literal.
    try:
        parsed_json = json.loads(inner)
    except json.JSONDecodeError:
        parsed_json = None
    if isinstance(parsed_json, str):
        cleaned = parsed_json.strip()
        return cleaned or None

    cleaned = inner.strip()
    return cleaned or None


def classify_tau2_action(action_str: str) -> Dict[str, Any]:
    """Classify tau2 action text into tool/respond/invalid and parsed payload."""
    if not action_str:
        return {
            "action_type": "invalid",
            "tool_name": None,
            "tool_args": None,
            "respond_text": None,
            "error": "empty_action",
        }

    text = action_str.strip()

    tool_match = re.match(r"(?is)^tool\s*\[(.*)\]\s*$", text)
    if tool_match:
        inner = tool_match.group(1).strip()
        comma_idx = _find_top_level_comma(inner)
        if comma_idx < 0:
            return {
                "action_type": "invalid",
                "tool_name": None,
                "tool_args": None,
                "respond_text": None,
                "error": "missing_tool_comma",
            }
        raw_tool_name = inner[:comma_idx].strip()
        raw_tool_args = inner[comma_idx + 1 :].strip()
        if not raw_tool_name:
            return {
                "action_type": "invalid",
                "tool_name": None,
                "tool_args": None,
                "respond_text": None,
                "error": "missing_tool_name",
            }
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_-]*$", raw_tool_name):
            return {
                "action_type": "invalid",
                "tool_name": None,
                "tool_args": None,
                "respond_text": None,
                "error": "invalid_tool_name",
            }
        try:
            parsed_args = json.loads(raw_tool_args)
        except json.JSONDecodeError:
            return {
                "action_type": "invalid",
                "tool_name": None,
                "tool_args": None,
                "respond_text": None,
                "error": "invalid_tool_args_json",
            }
        if not isinstance(parsed_args, dict):
            return {
                "action_type": "invalid",
                "tool_name": None,
                "tool_args": None,
                "respond_text": None,
                "error": "tool_args_not_object",
            }
        return {
            "action_type": "tool",
            "tool_name": raw_tool_name,
            "tool_args": parsed_args,
            "respond_text": None,
            "error": None,
        }

    respond_match = re.match(r"(?is)^respond\s*\[(.*)\]\s*$", text)
    if respond_match:
        inner = respond_match.group(1)
        respond_text = _parse_respond_inner(inner)
        if respond_text is None:
            return {
                "action_type": "invalid",
                "tool_name": None,
                "tool_args": None,
                "respond_text": None,
                "error": "invalid_respond_payload",
            }
        return {
            "action_type": "respond",
            "tool_name": None,
            "tool_args": None,
            "respond_text": respond_text,
            "error": None,
        }

    return {
        "action_type": "invalid",
        "tool_name": None,
        "tool_args": None,
        "respond_text": None,
        "error": "unknown_action_format",
    }
