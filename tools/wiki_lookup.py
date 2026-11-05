"""Wikipedia local lookup tool: Lookup[keyword]."""

import re
from typing import Any, Dict, Optional, Tuple

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _normalize_ws(text: str) -> str:
    return " ".join((text or "").split()).strip()


def _find_local_match(passage: str, keyword: str) -> Optional[str]:
    passage = _normalize_ws(passage)
    keyword = _normalize_ws(keyword)
    if not passage or not keyword:
        return None

    lower_passage = passage.lower()
    lower_keyword = keyword.lower()

    # Pass 1: sentence containing the full keyword phrase.
    sentences = _SENTENCE_SPLIT_RE.split(passage)
    for sentence in sentences:
        clean = _normalize_ws(sentence)
        if clean and lower_keyword in clean.lower():
            return clean

    # Pass 2: sentence containing any meaningful keyword term.
    terms = [t for t in re.findall(r"\w+", lower_keyword) if len(t) >= 3]
    if terms:
        for sentence in sentences:
            clean = _normalize_ws(sentence)
            sent_lower = clean.lower()
            if clean and any(term in sent_lower for term in terms):
                return clean

    # Pass 3: local span window around first match in full passage.
    idx = lower_passage.find(lower_keyword)
    if idx >= 0:
        start = max(0, idx - 100)
        end = min(len(passage), idx + len(keyword) + 100)
        return _normalize_ws(passage[start:end])

    for term in terms:
        idx = lower_passage.find(term)
        if idx >= 0:
            start = max(0, idx - 100)
            end = min(len(passage), idx + len(term) + 100)
            return _normalize_ws(passage[start:end])

    return None


def wiki_lookup(keyword: str, state: Optional[Dict[str, str]] = None) -> Tuple[str, Dict[str, Any]]:
    """Local-only lookup over current passage context (no network call)."""
    keyword = (keyword or "").strip()
    if not keyword:
        return 'Lookup error for "": empty keyword', {"error": True, "empty": False}

    state = state or {}
    current_title = (state.get("current_title") or "").strip()
    current_passage = (state.get("current_passage") or "").strip()

    if not current_passage:
        obs = (
            "Local lookup requires a loaded passage context, but none is available. "
            "Use Search[query] first."
        )
        return obs, {"error": False, "empty": True}

    match = _find_local_match(current_passage, keyword)
    if not match:
        obs = (
            f'Local lookup for "{keyword}" in current page '
            f'"{current_title or "(unknown)"}": no matching span found in current passage.'
        )
        return obs, {"error": False, "empty": True}

    obs = (
        f'Local lookup for "{keyword}" in current page '
        f'"{current_title or "(unknown)"}": {match}'
    )
    return obs, {"error": False, "empty": False}
