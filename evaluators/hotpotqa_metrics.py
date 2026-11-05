"""HotpotQA-style answer normalization and EM/F1 scoring."""

from __future__ import annotations

import re
import string
from collections import Counter


_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    """Normalize answer text with SQuAD/HotpotQA-style rules."""
    value = str(text or "").lower()
    value = value.translate(_PUNCT_TABLE)
    value = _ARTICLES_RE.sub(" ", value)
    value = _WHITESPACE_RE.sub(" ", value).strip()
    return value


def token_f1(prediction: str, gold: str) -> float:
    """Compute token-level F1 after normalization."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def exact_match(prediction: str, gold: str) -> int:
    """Compute exact match after normalization."""
    return int(normalize_answer(prediction) == normalize_answer(gold))

