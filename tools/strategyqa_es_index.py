"""Index StrategyQA Wikipedia paragraph corpus into Elasticsearch."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import requests


DEFAULT_ES_URL = "http://localhost:9200"
DEFAULT_INDEX = "strategyqa-wiki"
DEFAULT_BATCH_SIZE = 2000
DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_PROGRESS_EVERY = 50_000


def _open_jsonl(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _coerce_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_headers(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value).strip()
    return [text] if text else []


def _paragraph_from_row(row: Dict[str, Any]) -> str:
    for key in ("para", "paragraph", "text", "contents"):
        value = row.get(key)
        if value is not None:
            text = str(value).strip()
            if text:
                return text
    return ""


def _make_es_id(row: Dict[str, Any], line_no: int) -> str:
    docid = row.get("docid")
    para_id = row.get("para_id") or row.get("paragraph_id")
    if docid is not None and para_id is not None:
        return f"{docid}:{para_id}"
    if docid is not None:
        return f"{docid}:{line_no}"
    return str(line_no)


def iter_documents(input_path: Path) -> Iterator[Tuple[str, Dict[str, Any], int]]:
    with _open_jsonl(input_path) as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            paragraph = _paragraph_from_row(row)
            if not paragraph:
                continue

            title = str(row.get("title") or "").strip()
            section = str(row.get("section") or "").strip()
            headers = _normalize_headers(row.get("headers"))
            docid = row.get("docid")
            secid = _coerce_int(row.get("secid"))
            headerid = row.get("headerid")
            para_id = _coerce_int(row.get("para_id") or row.get("paragraph_id"))

            doc = {
                "docid": str(docid) if docid is not None else "",
                "secid": secid,
                "headerid": str(headerid) if headerid is not None else "",
                "para_id": para_id,
                "title": title,
                "section": section,
                "headers": headers,
                "paragraph": paragraph,
            }
            es_id = _make_es_id(row, line_no)
            yield es_id, doc, line_no


def _request(
    method: str,
    url: str,
    *,
    timeout_seconds: int,
    expected_statuses: Tuple[int, ...],
    **kwargs: Any,
) -> requests.Response:
    resp = requests.request(method=method, url=url, timeout=timeout_seconds, **kwargs)
    if resp.status_code not in expected_statuses:
        detail = resp.text[:1000]
        raise RuntimeError(f"{method} {url} failed with HTTP {resp.status_code}: {detail}")
    return resp


def ensure_index(
    es_url: str,
    index_name: str,
    *,
    timeout_seconds: int,
    recreate: bool,
) -> None:
    base = es_url.rstrip("/")
    index_url = f"{base}/{index_name}"

    exists_resp = requests.head(index_url, timeout=timeout_seconds)
    index_exists = exists_resp.status_code == 200

    if exists_resp.status_code not in (200, 404):
        detail = exists_resp.text[:500]
        raise RuntimeError(f"Failed to check index '{index_name}' (HTTP {exists_resp.status_code}): {detail}")

    if index_exists and recreate:
        _request(
            "DELETE",
            index_url,
            timeout_seconds=timeout_seconds,
            expected_statuses=(200,),
        )
        index_exists = False

    if index_exists:
        print(f"Index '{index_name}' already exists; documents will be upserted.")
        return

    mapping = {
        "settings": {
            "index": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "refresh_interval": "-1",
            }
        },
        "mappings": {
            "dynamic": False,
            "properties": {
                "docid": {"type": "keyword"},
                "secid": {"type": "integer"},
                "headerid": {"type": "keyword"},
                "para_id": {"type": "integer"},
                "title": {
                    "type": "text",
                    "fields": {
                        "keyword": {"type": "keyword", "ignore_above": 512}
                    },
                },
                "section": {"type": "text"},
                "headers": {"type": "text"},
                "paragraph": {"type": "text"},
            },
        },
    }

    _request(
        "PUT",
        index_url,
        timeout_seconds=timeout_seconds,
        expected_statuses=(200,),
        json=mapping,
    )
    print(f"Created index '{index_name}'.")


def _send_bulk(
    es_url: str,
    payload_lines: List[str],
    *,
    timeout_seconds: int,
) -> int:
    if not payload_lines:
        return 0

    payload = "\n".join(payload_lines) + "\n"
    resp = _request(
        "POST",
        f"{es_url.rstrip('/')}/_bulk",
        timeout_seconds=timeout_seconds,
        expected_statuses=(200,),
        data=payload.encode("utf-8"),
        headers={"Content-Type": "application/x-ndjson"},
    )

    body = resp.json()
    if body.get("errors"):
        items = body.get("items") or []
        sample_error = None
        for item in items:
            action = item.get("index") if isinstance(item, dict) else None
            if isinstance(action, dict) and action.get("error"):
                sample_error = action.get("error")
                break
        raise RuntimeError(f"Bulk indexing reported errors. Sample: {sample_error}")

    return len(body.get("items") or [])


def index_corpus(
    input_path: Path,
    *,
    es_url: str,
    index_name: str,
    batch_size: int,
    timeout_seconds: int,
    recreate: bool,
    progress_every: int,
) -> int:
    ensure_index(es_url, index_name, timeout_seconds=timeout_seconds, recreate=recreate)

    started = time.time()
    total_indexed = 0
    batch: List[str] = []

    for es_id, document, line_no in iter_documents(input_path):
        batch.append(json.dumps({"index": {"_index": index_name, "_id": es_id}}))
        batch.append(json.dumps(document, ensure_ascii=False))

        if len(batch) >= batch_size * 2:
            total_indexed += _send_bulk(es_url, batch, timeout_seconds=timeout_seconds)
            batch.clear()

        if progress_every > 0 and line_no % progress_every == 0:
            elapsed = max(1e-6, time.time() - started)
            rate = total_indexed / elapsed
            print(f"Processed line {line_no:,}; indexed {total_indexed:,} docs ({rate:.1f} docs/s)")

    if batch:
        total_indexed += _send_bulk(es_url, batch, timeout_seconds=timeout_seconds)

    _request(
        "POST",
        f"{es_url.rstrip('/')}/{index_name}/_refresh",
        timeout_seconds=timeout_seconds,
        expected_statuses=(200,),
    )

    elapsed = max(1e-6, time.time() - started)
    rate = total_indexed / elapsed
    print(f"Index ready: '{index_name}' with {total_indexed:,} docs indexed in {elapsed:.1f}s ({rate:.1f} docs/s).")
    return total_indexed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Index StrategyQA Wikipedia paragraphs into Elasticsearch")
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to corpus JSONL/JSONL.GZ (e.g. enwiki-20200511-cirrussearch-parasv2.jsonl.gz)",
    )
    parser.add_argument(
        "index_name",
        nargs="?",
        default=DEFAULT_INDEX,
        help=f"Destination index name (default: {DEFAULT_INDEX})",
    )
    parser.add_argument(
        "--es-url",
        type=str,
        default=DEFAULT_ES_URL,
        help=f"Elasticsearch URL (default: {DEFAULT_ES_URL})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Bulk batch size in documents (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"HTTP timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS})",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=DEFAULT_PROGRESS_EVERY,
        help=f"Print progress every N input lines (default: {DEFAULT_PROGRESS_EVERY})",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the index before indexing.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    input_path: Path = args.input_path
    if not input_path.exists():
        raise FileNotFoundError(f"Input corpus not found: {input_path}")

    index_corpus(
        input_path=input_path,
        es_url=str(args.es_url),
        index_name=str(args.index_name),
        batch_size=max(1, int(args.batch_size)),
        timeout_seconds=max(1, int(args.timeout_seconds)),
        recreate=bool(args.recreate),
        progress_every=max(0, int(args.progress_every)),
    )


if __name__ == "__main__":
    main()
