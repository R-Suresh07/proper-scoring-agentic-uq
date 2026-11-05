"""SELFDOUBT implementation with fixed Stage-1 seeds from paper appendix.

This script implements:
1) Stage-2 model-specific marker expansion from unlabeled traces.
2) HVR computation (hedge_count / (verify_count + 1)).
3) SELFDOUBT score s = z(-HVR) + z(V), where V is verbalized confidence.

Stage-1 seeds are taken directly from the SELFDOUBT appendix (Table 21).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import requests


OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
TOKEN_RE = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")

# Fixed Stage-1 seeds
STAGE1_HEDGE_SEEDS = [
    "possibly",
    "seemingly",
    "maybe",
    "apparently",
    "probably",
    "presumably",
    "perhaps",
    "likely",
    "reportedly",
    "seems",
]
STAGE1_VERIFY_SEEDS = [
    "check",
    "reassess",
    "reevaluate",
    "re-evaluate",
    "reinspect",
    "rechecking",
    "verifying",
    "reconfirming",
    "recheck",
    "prove",
]


@dataclass
class ScoreRow:
    dataset_name: str
    task_id: str
    episode_id: str
    h_count: int
    v_count: int
    hvr: float
    verbal_confidence: float
    selfdoubt_z: float
    hvr_zero_gate_accept: bool


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(obj)
    return rows


def write_jsonl(rows: Iterable[Dict[str, Any]], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def normalize_text_token(token: str) -> str:
    return token.strip().lower()


def tokenize(text: str) -> List[str]:
    return [normalize_text_token(match.group(0)) for match in TOKEN_RE.finditer(text)]


def trace_text(trace: Dict[str, Any]) -> str:
    parts: List[str] = []
    for step in trace.get("steps") or []:
        if not isinstance(step, dict):
            continue
        for field in ("raw_reasoning_text", "thought", "raw_completion_text"):
            value = step.get(field)
            if isinstance(value, str) and value.strip():
                parts.append(value)
                break
    return "\n".join(parts)


def extract_verbal_confidence(trace: Dict[str, Any]) -> float:
    last_value: float | None = None
    for step in trace.get("steps") or []:
        if not isinstance(step, dict):
            continue
        value = step.get("verbalized_confidence")
        if value is None:
            continue
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        last_value = min(max(parsed, 0.0), 1.0)
    return 0.5 if last_value is None else last_value


def post_with_retries(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout_seconds: int = 60,
) -> Dict[str, Any]:
    retries_429 = 0
    retries_5xx = 0
    while True:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout_seconds)
        if response.status_code == 429:
            retries_429 += 1
            if retries_429 > 6:
                raise RuntimeError(f"rate-limited too many times: {response.text[:500]}")
            time.sleep(2**retries_429)
            continue
        if response.status_code in {500, 502, 503}:
            retries_5xx += 1
            if retries_5xx > 4:
                raise RuntimeError(f"server error too many times: {response.text[:500]}")
            time.sleep(2)
            continue
        if response.status_code >= 400:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
        return response.json()


def embed_texts(texts: Sequence[str], model: str, batch_size: int = 64) -> Dict[str, List[float]]:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    vectors: Dict[str, List[float]] = {}
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        payload = {
            "model": model,
            "input": batch,
            "encoding_format": "float",
        }
        body = post_with_retries(OPENROUTER_EMBEDDINGS_URL, headers, payload)
        data = body.get("data")
        if not isinstance(data, list):
            raise RuntimeError(f"unexpected embeddings response: {body}")
        if len(data) != len(batch):
            raise RuntimeError("embedding batch size mismatch")
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                raise RuntimeError(f"unexpected embedding item: {item!r}")
            embedding = item.get("embedding")
            if not isinstance(embedding, list):
                raise RuntimeError(f"missing embedding vector for {batch[idx]!r}")
            vectors[batch[idx]] = [float(x) for x in embedding]
    return vectors


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vector dimension mismatch")
    dot = 0.0
    aa = 0.0
    bb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        aa += x * x
        bb += y * y
    denom = math.sqrt(aa) * math.sqrt(bb)
    if denom <= 1e-12:
        return 0.0
    return dot / denom


def centroid(vectors: Sequence[Sequence[float]]) -> List[float]:
    if not vectors:
        raise ValueError("cannot compute centroid of empty list")
    dims = len(vectors[0])
    out = [0.0] * dims
    for vec in vectors:
        if len(vec) != dims:
            raise ValueError("inconsistent embedding dimensions")
        for i, value in enumerate(vec):
            out[i] += value
    n = float(len(vectors))
    return [value / n for value in out]


def extract_candidate_ngrams(text: str, max_n: int = 3) -> set[str]:
    toks = tokenize(text)
    grams: set[str] = set()
    z = len(toks)
    for n in range(1, max_n + 1):
        if z < n:
            break
        for i in range(0, z - n + 1):
            grams.add(" ".join(toks[i : i + n]))
    return grams


def document_frequency_candidates(
    traces: Sequence[Dict[str, Any]],
    min_trace_count: int,
    max_n: int = 3,
) -> List[str]:
    counts: Dict[str, int] = {}
    for trace in traces:
        grams = extract_candidate_ngrams(trace_text(trace), max_n=max_n)
        for gram in grams:
            counts[gram] = counts.get(gram, 0) + 1
    return sorted([gram for gram, c in counts.items() if c >= min_trace_count])


def classify_stage2_markers(
    candidates: Sequence[str],
    seed_hedge: Sequence[str],
    seed_verify: Sequence[str],
    embedding_model: str,
    tau_verify: float,
    tau_hedge: float,
) -> Tuple[List[str], List[str], Dict[str, float]]:
    all_terms = sorted(set(candidates) | set(seed_hedge) | set(seed_verify))
    embeddings = embed_texts(all_terms, model=embedding_model)

    c_hedge = centroid([embeddings[word] for word in seed_hedge if word in embeddings])
    c_verify = centroid([embeddings[word] for word in seed_verify if word in embeddings])

    hedge_markers: List[str] = []
    verify_markers: List[str] = []
    margins: Dict[str, float] = {}
    for gram in candidates:
        vec = embeddings.get(gram)
        if vec is None:
            continue
        margin = cosine_similarity(vec, c_verify) - cosine_similarity(vec, c_hedge)
        margins[gram] = margin
        if margin > tau_verify:
            verify_markers.append(gram)
        elif margin < -tau_hedge:
            hedge_markers.append(gram)

    return sorted(set(hedge_markers)), sorted(set(verify_markers)), margins


def marker_token_tuples(markers: Sequence[str]) -> List[Tuple[str, ...]]:
    tuples = []
    for marker in markers:
        toks = tuple(tokenize(marker))
        if toks:
            tuples.append(toks)
    tuples = sorted(set(tuples), key=lambda item: len(item), reverse=True)
    return tuples


def count_marker_occurrences(tokens: Sequence[str], marker_tuples: Sequence[Tuple[str, ...]]) -> int:
    if not tokens or not marker_tuples:
        return 0
    count = 0
    i = 0
    z = len(tokens)
    while i < z:
        matched = False
        for marker in marker_tuples:
            m = len(marker)
            if i + m > z:
                continue
            if tuple(tokens[i : i + m]) == marker:
                count += 1
                i += m
                matched = True
                break
        if not matched:
            i += 1
    return count


def hvr_from_counts(h_count: int, v_count: int) -> float:
    return float(h_count) / float(v_count + 1)


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 1.0
    mean_value = sum(values) / len(values)
    variance = sum((x - mean_value) ** 2 for x in values) / len(values)
    std_value = math.sqrt(max(variance, 1e-12))
    return mean_value, std_value


def zscore(value: float, mean_value: float, std_value: float) -> float:
    return (value - mean_value) / max(std_value, 1e-9)


def score_trace(
    trace: Dict[str, Any],
    hedge_tuples: Sequence[Tuple[str, ...]],
    verify_tuples: Sequence[Tuple[str, ...]],
    mu_hvr: float,
    sigma_hvr: float,
    mu_v: float,
    sigma_v: float,
) -> ScoreRow:
    text = trace_text(trace)
    tokens = tokenize(text)
    h_count = count_marker_occurrences(tokens, hedge_tuples)
    v_count = count_marker_occurrences(tokens, verify_tuples)
    hvr = hvr_from_counts(h_count, v_count)
    verbal = extract_verbal_confidence(trace)
    score = zscore(-hvr, -mu_hvr, sigma_hvr) + zscore(verbal, mu_v, sigma_v)
    return ScoreRow(
        dataset_name=str(trace.get("dataset_name") or ""),
        task_id=str(trace.get("task_id") or ""),
        episode_id=str(trace.get("episode_id") or ""),
        h_count=h_count,
        v_count=v_count,
        hvr=hvr,
        verbal_confidence=verbal,
        selfdoubt_z=score,
        hvr_zero_gate_accept=(h_count == 0),
    )


def sample_calibration_traces(
    traces: Sequence[Dict[str, Any]],
    sample_size: int,
    seed: int,
) -> List[Dict[str, Any]]:
    usable = [trace for trace in traces if trace_text(trace).strip()]
    if len(usable) < sample_size:
        raise ValueError(
            f"not enough usable traces for calibration: need {sample_size}, found {len(usable)}"
        )
    rng = random.Random(seed)
    indices = list(range(len(usable)))
    rng.shuffle(indices)
    return [usable[i] for i in indices[:sample_size]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Gemma-specific SELFDOUBT Stage-2 markers and score traces."
    )
    parser.add_argument(
        "--calibration-traces",
        required=True,
        help="Input JSONL trace file used for 90-trace unlabeled calibration (e.g., HotpotQA).",
    )
    parser.add_argument(
        "--target-traces",
        action="append",
        required=True,
        help="Target trace JSONL file to score. Repeat flag to score multiple datasets.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/selfdoubt/gemma4-31b",
        help="Directory for artifact JSON and scored JSONL outputs.",
    )
    parser.add_argument("--sample-size", type=int, default=90, help="Calibration trace sample size.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    parser.add_argument(
        "--embedding-model",
        default="BAAI/bge-m3",
        help="Embedding model ID for Stage-2 classification.",
    )
    parser.add_argument(
        "--min-trace-fraction",
        type=float,
        default=0.10,
        help="Minimum calibration-trace fraction for candidate n-gram document frequency.",
    )
    parser.add_argument(
        "--max-ngram",
        type=int,
        default=3,
        help="Max n-gram length for Stage-2 candidates.",
    )
    parser.add_argument(
        "--tau-verify",
        type=float,
        default=0.10,
        help="Stage-2 positive margin threshold for verify markers.",
    )
    parser.add_argument(
        "--tau-hedge",
        type=float,
        default=0.10,
        help="Stage-2 negative margin threshold magnitude for hedge markers.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    calibration_path = Path(args.calibration_traces)
    calibration_rows = read_jsonl(calibration_path)
    sampled = sample_calibration_traces(calibration_rows, sample_size=args.sample_size, seed=args.seed)
    min_trace_count = max(1, int(math.ceil(args.min_trace_fraction * len(sampled))))

    print(
        json.dumps(
            {
                "record_type": "selfdoubt_stage2_start",
                "calibration_path": str(calibration_path),
                "sample_size": len(sampled),
                "min_trace_count": min_trace_count,
                "embedding_model": args.embedding_model,
                "tau_verify": args.tau_verify,
                "tau_hedge": args.tau_hedge,
                "max_ngram": args.max_ngram,
            }
        ),
        flush=True,
    )

    candidates = document_frequency_candidates(
        sampled,
        min_trace_count=min_trace_count,
        max_n=args.max_ngram,
    )
    hedge_markers, verify_markers, margins = classify_stage2_markers(
        candidates=candidates,
        seed_hedge=STAGE1_HEDGE_SEEDS,
        seed_verify=STAGE1_VERIFY_SEEDS,
        embedding_model=args.embedding_model,
        tau_verify=args.tau_verify,
        tau_hedge=args.tau_hedge,
    )

    hedge_tuples = marker_token_tuples(hedge_markers)
    verify_tuples = marker_token_tuples(verify_markers)

    calibration_scores = [
        score_trace(
            trace=row,
            hedge_tuples=hedge_tuples,
            verify_tuples=verify_tuples,
            mu_hvr=0.0,
            sigma_hvr=1.0,
            mu_v=0.0,
            sigma_v=1.0,
        )
        for row in sampled
    ]
    hvr_values = [row.hvr for row in calibration_scores]
    verbal_values = [row.verbal_confidence for row in calibration_scores]
    mu_hvr, sigma_hvr = mean_std(hvr_values)
    mu_v, sigma_v = mean_std(verbal_values)

    artifact = {
        "method": "selfdoubt",
        "stage1_seed_source": "paper_appendix_table_21_fixed",
        "stage1_hedge_seeds": STAGE1_HEDGE_SEEDS,
        "stage1_verify_seeds": STAGE1_VERIFY_SEEDS,
        "embedding_model": args.embedding_model,
        "sample_size": len(sampled),
        "sample_seed": args.seed,
        "min_trace_fraction": args.min_trace_fraction,
        "min_trace_count": min_trace_count,
        "max_ngram": args.max_ngram,
        "tau_verify": args.tau_verify,
        "tau_hedge": args.tau_hedge,
        "stage2_hedge_markers": hedge_markers,
        "stage2_verify_markers": verify_markers,
        "calibration_stats": {
            "mu_hvr": mu_hvr,
            "sigma_hvr": sigma_hvr,
            "mu_v": mu_v,
            "sigma_v": sigma_v,
        },
        "calibration_episode_ids": [str(row.get("episode_id") or "") for row in sampled],
        "candidate_count": len(candidates),
        "stage2_margin_examples": sorted(
            [{"ngram": key, "margin": value} for key, value in margins.items()],
            key=lambda item: abs(item["margin"]),
            reverse=True,
        )[:200],
    }
    artifact_path = output_dir / "selfdoubt_calibration_artifact.json"
    artifact_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "record_type": "selfdoubt_stage2_done",
                "artifact_path": str(artifact_path),
                "candidate_count": len(candidates),
                "hedge_marker_count": len(hedge_markers),
                "verify_marker_count": len(verify_markers),
                "mu_hvr": mu_hvr,
                "sigma_hvr": sigma_hvr,
                "mu_v": mu_v,
                "sigma_v": sigma_v,
            }
        ),
        flush=True,
    )

    for target in args.target_traces:
        target_path = Path(target)
        rows = read_jsonl(target_path)
        scored_rows: List[Dict[str, Any]] = []
        for row in rows:
            score = score_trace(
                trace=row,
                hedge_tuples=hedge_tuples,
                verify_tuples=verify_tuples,
                mu_hvr=mu_hvr,
                sigma_hvr=sigma_hvr,
                mu_v=mu_v,
                sigma_v=sigma_v,
            )
            scored_rows.append(
                {
                    "dataset_name": score.dataset_name,
                    "task_id": score.task_id,
                    "episode_id": score.episode_id,
                    "h_count": score.h_count,
                    "v_count": score.v_count,
                    "hvr": score.hvr,
                    "verbal_confidence": score.verbal_confidence,
                    "selfdoubt_z": score.selfdoubt_z,
                    "hvr_zero_gate_accept": score.hvr_zero_gate_accept,
                }
            )

        out_name = target_path.stem + ".selfdoubt.jsonl"
        out_path = output_dir / out_name
        write_jsonl(scored_rows, out_path)
        print(
            json.dumps(
                {
                    "record_type": "selfdoubt_scored",
                    "target_path": str(target_path),
                    "output_path": str(out_path),
                    "rows": len(scored_rows),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
