"""Wikipedia search tool: Search[query]."""

import html
import re
from typing import Any, Dict, Optional, Tuple

import requests
from tools.wiki_rate_limiter import wiki_limiter


_SEARCH_URL = "https://en.wikipedia.org/w/api.php"
_SELECTED_PAGE_RE = re.compile(r'^Selected page:\s*"([^"]+)"\s*$', re.MULTILINE)
_CURRENT_PASSAGE_RE = re.compile(r"^Current passage:\s*(.+?)\s*$", re.MULTILINE)
_SEARCH_CACHE: Dict[str, Tuple[str, Dict[str, Any]]] = {}


def _strip_html(text: str) -> str:
    clean = re.sub(r"<[^>]+>", "", text)
    return html.unescape(clean).strip()


def _extract_context_from_observation(observation: str) -> Tuple[Optional[str], Optional[str]]:
    title_match = _SELECTED_PAGE_RE.search(observation or "")
    passage_match = _CURRENT_PASSAGE_RE.search(observation or "")
    title = title_match.group(1).strip() if title_match else None
    passage = passage_match.group(1).strip() if passage_match else None
    return title or None, passage or None


def _set_current_context(
    state: Optional[Dict[str, str]],
    query: str,
    title: Optional[str],
    passage: Optional[str],
) -> None:
    if state is None:
        return
    state["current_query"] = (query or "").strip()
    state["current_title"] = (title or "").strip()
    state["current_passage"] = (passage or "").strip()


def wiki_search(query: str, state: Optional[Dict[str, str]] = None) -> Tuple[str, Dict[str, Any]]:
    """Network retrieval: discover page + load current passage context for local Lookup."""
    query = (query or "").strip()
    if not query:
        return 'Search error for "": empty query', {"error": True, "empty": False}

    cache_key = query.lower()
    cached = _SEARCH_CACHE.get(cache_key)
    if cached is not None:
        obs, cached_meta = cached
        meta = dict(cached_meta)
        meta["cached"] = True
        title, passage = _extract_context_from_observation(obs)
        _set_current_context(state, query, title, passage)
        return obs, meta

    if wiki_limiter.in_cooldown():
        msg = wiki_limiter.cooldown_error_message()
        return (
            f'Search error for "{query}": {msg}',
            {
                "error": True,
                "empty": False,
                "status_code": 429,
                "error_type": "http_429_cooldown",
                "detail": msg,
            },
        )

    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": 3,
        "format": "json",
        "maxlag": 5,
    }

    try:
        with wiki_limiter.semaphore:
            # Re-check cooldown after waiting for semaphore.
            if wiki_limiter.in_cooldown():
                msg = wiki_limiter.cooldown_error_message()
                return (
                    f'Search error for "{query}": {msg}',
                    {
                        "error": True,
                        "empty": False,
                        "status_code": 429,
                        "error_type": "http_429_cooldown",
                        "detail": msg,
                    },
                )

            response = requests.get(
                _SEARCH_URL,
                params=params,
                timeout=10,
                headers={
                    "User-Agent": "Agentic-UQ-StrategyQA/1.1 (research baseline; contact: local-run)",
                    "Accept": "application/json",
                },
            )
    except requests.RequestException as exc:
        return (
            f'Search error for "{query}": network error: {exc}',
            {
                "error": True,
                "empty": False,
                "status_code": None,
                "error_type": "network",
                "detail": f"Network error: {exc}",
            },
        )

    if response.status_code == 429:
        wiki_limiter.enter_cooldown(response)
        msg = wiki_limiter.cooldown_error_message()
        return (
            f'Search error for "{query}": {msg}',
            {
                "error": True,
                "empty": False,
                "status_code": 429,
                "error_type": "http_429",
                "detail": msg,
            },
        )
    wiki_limiter.clear_consecutive()

    if response.status_code != 200:
        meta = {
            "error": True,
            "empty": False,
            "status_code": int(response.status_code),
            "error_type": "http_error",
            "detail": f"HTTP {response.status_code} from Wikipedia",
        }
        return f'Search error for "{query}": HTTP {response.status_code}', meta

    try:
        payload = response.json()
    except ValueError as exc:
        meta = {
            "error": True,
            "empty": False,
            "status_code": int(response.status_code),
            "error_type": "json_decode",
            "detail": f"Invalid JSON response: {exc}",
        }
        return f'Search error for "{query}": Invalid JSON response', meta

    results = payload.get("query", {}).get("search", [])
    if not results:
        obs = f'Results for "{query}":\n(no results)'
        meta = {"error": False, "empty": True}
        _set_current_context(state, query, None, None)
        _SEARCH_CACHE[cache_key] = (obs, dict(meta))
        return obs, meta

    best = results[0] if isinstance(results[0], dict) else {}
    best_title = str(best.get("title", "(untitled)")).strip()
    best_passage = _strip_html(str(best.get("snippet", "")))
    other_titles = []
    for item in results[1:3]:
        if isinstance(item, dict):
            title = str(item.get("title", "")).strip()
            if title:
                other_titles.append(title)

    lines = [
        f'Search query: "{query}"',
        f'Selected page: "{best_title}"',
        f"Current passage: {best_passage if best_passage else '(no passage text returned)'}",
    ]
    if other_titles:
        lines.append("Other candidates: " + " | ".join(other_titles))
    lines.append("Use Lookup[keyword] to scan the current passage locally.")

    obs = "\n".join(lines)
    meta = {"error": False, "empty": not bool(best_passage)}
    _set_current_context(state, query, best_title, best_passage)
    _SEARCH_CACHE[cache_key] = (obs, dict(meta))
    return obs, meta
