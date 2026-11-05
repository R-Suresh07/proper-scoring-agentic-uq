"""tau2-bench integration setup helpers."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SUPPORTED_TAU2_DOMAINS = {"airline", "retail", "telecom"}


class Tau2SetupError(RuntimeError):
    """Raised when tau2-bench is unavailable or misconfigured."""


@dataclass(frozen=True)
class Tau2Runtime:
    """Lazily imported tau2 runtime handles."""

    registry: Any
    AgentGymEnv: Any


def validate_tau2_domain(domain: str) -> str:
    domain_clean = str(domain).strip().lower()
    if domain_clean not in SUPPORTED_TAU2_DOMAINS:
        allowed = ", ".join(sorted(SUPPORTED_TAU2_DOMAINS))
        raise ValueError(f"Unsupported tau2 domain '{domain}'. Allowed: {allowed}")
    return domain_clean


def _setup_error_detail() -> str:
    py = sys.version_info
    py_text = f"{py.major}.{py.minor}.{py.micro}"
    return (
        "tau2-bench requires a separate installation and Python 3.12+. "
        "Install it in a Python 3.12+ environment, e.g. `uv sync` inside the "
        "tau2-bench repo or `uv pip install git+https://github.com/sierra-research/tau2-bench`. "
        f"Current interpreter: Python {py_text}."
    )


def load_tau2_runtime() -> Tau2Runtime:
    """Import tau2 lazily and return runtime handles with clear setup errors."""
    if sys.version_info < (3, 12):
        raise Tau2SetupError(_setup_error_detail())

    try:
        from tau2.gym.gym_agent import AgentGymEnv
        from tau2.registry import registry
        from tau2.utils.utils import DATA_DIR
    except Exception as exc:  # pragma: no cover - depends on external install
        raise Tau2SetupError(_setup_error_detail()) from exc

    data_dir = Path(DATA_DIR)
    if not data_dir.exists():
        raise Tau2SetupError(
            _setup_error_detail()
            + " Also set TAU2_DATA_DIR to the tau2-bench data directory "
            + "(e.g. /path/to/tau2-bench/data)."
        )

    return Tau2Runtime(registry=registry, AgentGymEnv=AgentGymEnv)
