"""Local Elasticsearch search tool for StrategyQA ReAct Search[...] calls."""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Tuple

import requests


class StrategyQALocalESSearchTool:
    """Thin wrapper for querying a local StrategyQA Elasticsearch index."""

    def __init__(
        self,
        *,
        es_url: str,
        index_name: str,
        top_k: int = 3,
        timeout_seconds: int = 10,
        verify_tls: bool = True,
        observation_max_chars: int = 420,
        lookup_context_max_chars: int = 5000,
    ) -> None:
        self.es_url = es_url.rstrip("/")
        self.index_name = index_name
        self.top_k = max(1, int(top_k))
        self.timeout_seconds = max(1, int(timeout_seconds))
        self.verify_tls = bool(verify_tls)
        self.observation_max_chars = max(80, int(observation_max_chars))
        self.lookup_context_max_chars = max(500, int(lookup_context_max_chars))
        self._cache: Dict[Tuple[str, int], Tuple[str, Dict[str, Any]]] = {}

    @staticmethod
    def _normalize_for_state(value: Optional[str]) -> str:
        return (value or "").strip()

    def _set_state(
        self,
        state: Optional[Dict[str, str]],
        *,
        query: str,
        top_title: Optional[str],
        top_paragraph: Optional[str],
    ) -> None:
        if state is None:
            return
        state["current_query"] = self._normalize_for_state(query)
        state["current_title"] = self._normalize_for_state(top_title)
        state["current_passage"] = self._normalize_for_state(top_paragraph)

    def _request_body(self, query: str, top_k: int) -> Dict[str, Any]:
        return {
            "size": top_k,
            "_source": [
                "title",
                "paragraph",
                "section",
                "headers",
                "docid",
                "para_id",
            ],
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": ["title^2.0", "section^1.25", "headers^1.1", "paragraph"],
                }
            },
            "highlight": {
                "pre_tags": [""],
                "post_tags": [""],
                "fields": {
                    "paragraph": {
                        "fragment_size": 280,
                        "number_of_fragments": 1,
                    }
                },
            },
        }

    def _request_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        url = f"{self.es_url}/{self.index_name}/_search"
        body = self._request_body(query, top_k)

        response = requests.post(
            url,
            json=body,
            timeout=self.timeout_seconds,
            verify=self.verify_tls,
        )
        if response.status_code != 200:
            detail = response.text[:600]
            raise RuntimeError(f"HTTP {response.status_code} from Elasticsearch: {detail}")

        payload = response.json()
        return payload.get("hits", {}).get("hits", []) or []

    def _truncate(self, text: str) -> str:
        clean = " ".join((text or "").split())
        if len(clean) <= self.observation_max_chars:
            return clean
        return clean[: self.observation_max_chars - 3].rstrip() + "..."

    def _build_lookup_context(self, hits: List[Dict[str, Any]]) -> str:
        if not hits:
            return ""

        chunks: List[str] = []
        for hit in hits:
            source = hit.get("_source") or {}
            title = str(source.get("title") or "").strip()
            paragraph = " ".join(str(source.get("paragraph") or "").split()).strip()
            if not paragraph:
                continue
            if title:
                chunks.append(f"{title}. {paragraph}")
            else:
                chunks.append(paragraph)

        merged = " ".join(chunks).strip()
        if len(merged) <= self.lookup_context_max_chars:
            return merged
        return merged[: self.lookup_context_max_chars].rstrip()

    def _format_observation(self, query: str, hits: List[Dict[str, Any]], top_k: int) -> str:
        if not hits:
            return (
                f'Search query: "{query}"\n'
                f"Local index: {self.index_name}\n"
                "(no results)"
            )

        lines = [
            f'Search query: "{query}"',
            f"Local index: {self.index_name}",
            f"Retrieved paragraphs (top {top_k}):",
        ]

        for rank, hit in enumerate(hits, start=1):
            source = hit.get("_source") or {}
            title = str(source.get("title") or "(untitled)").strip()
            paragraph = str(source.get("paragraph") or "").strip()
            snippet = self._truncate(paragraph)
            lines.append(f"[{rank}] Title: {title}")
            lines.append(f"Paragraph: {snippet if snippet else '(empty paragraph)'}")

        lines.append("Use Lookup[keyword] to scan the retrieved context locally.")
        return "\n".join(lines)

    def search(
        self,
        query: str,
        *,
        state: Optional[Dict[str, str]] = None,
        top_k: Optional[int] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        query = (query or "").strip()
        if not query:
            return (
                'Search error for "": empty query',
                {
                    "error": True,
                    "empty": False,
                    "tool_name": "strategyqa_local_es_search",
                    "backend": "strategyqa_local_es",
                },
            )

        resolved_top_k = max(1, int(top_k if top_k is not None else self.top_k))
        cache_key = (query.lower(), resolved_top_k)
        cached = self._cache.get(cache_key)
        if cached is not None:
            obs, meta = cached
            out_meta = dict(meta)
            out_meta["cached"] = True
            return obs, out_meta

        try:
            hits = self._request_search(query, resolved_top_k)
        except requests.RequestException as exc:
            return (
                f'Search error for "{query}": Elasticsearch network error: {exc}',
                {
                    "error": True,
                    "empty": False,
                    "tool_name": "strategyqa_local_es_search",
                    "backend": "strategyqa_local_es",
                    "error_type": "network",
                    "detail": str(exc),
                },
            )
        except Exception as exc:
            return (
                f'Search error for "{query}": {exc}',
                {
                    "error": True,
                    "empty": False,
                    "tool_name": "strategyqa_local_es_search",
                    "backend": "strategyqa_local_es",
                    "error_type": "search_failed",
                    "detail": str(exc),
                },
            )

        obs = self._format_observation(query, hits, resolved_top_k)

        top_title: Optional[str] = None
        top_paragraph: Optional[str] = None
        if hits:
            source = hits[0].get("_source") or {}
            top_title = str(source.get("title") or "").strip() or None
            top_paragraph = self._build_lookup_context(hits) or None
        self._set_state(
            state,
            query=query,
            top_title=top_title,
            top_paragraph=top_paragraph,
        )

        meta = {
            "error": False,
            "empty": len(hits) == 0,
            "tool_name": "strategyqa_local_es_search",
            "backend": "strategyqa_local_es",
            "tool_args": {
                "query": query,
                "top_k": resolved_top_k,
                "index": self.index_name,
            },
        }

        self._cache[cache_key] = (obs, dict(meta))
        return obs, meta


def _coerce_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return default


def build_tool_from_config(config: Dict[str, Any]) -> StrategyQALocalESSearchTool:
    es_cfg = config.get("strategyqa_es") or {}
    search_cfg = config.get("search") or {}

    return StrategyQALocalESSearchTool(
        es_url=str(es_cfg.get("url", "http://localhost:9200")),
        index_name=str(es_cfg.get("index", "strategyqa-wiki")),
        top_k=int(search_cfg.get("top_k", 3)),
        timeout_seconds=int(es_cfg.get("timeout_seconds", 10)),
        verify_tls=_coerce_bool(es_cfg.get("verify_tls"), default=True),
        observation_max_chars=int(search_cfg.get("observation_max_chars", 420)),
        lookup_context_max_chars=int(search_cfg.get("lookup_context_max_chars", 5000)),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query StrategyQA local Elasticsearch index")
    parser.add_argument("query", type=str, help="Search query text")
    parser.add_argument("--es-url", type=str, default="http://localhost:9200")
    parser.add_argument("--index", type=str, default="strategyqa-wiki")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=int, default=10)
    parser.add_argument("--verify-tls", type=str, default="true")
    parser.add_argument("--observation-max-chars", type=int, default=420)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    tool = StrategyQALocalESSearchTool(
        es_url=args.es_url,
        index_name=args.index,
        top_k=args.top_k,
        timeout_seconds=args.timeout_seconds,
        verify_tls=_coerce_bool(args.verify_tls, default=True),
        observation_max_chars=args.observation_max_chars,
    )
    obs, meta = tool.search(args.query)
    print(obs)
    print("\nMETA:", meta)


if __name__ == "__main__":
    main()
