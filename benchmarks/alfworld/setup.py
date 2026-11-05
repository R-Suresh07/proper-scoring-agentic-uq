"""ALFWorld setup helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class AlfworldSetupError(RuntimeError):
    """Raised when ALFWorld is unavailable or misconfigured."""


@dataclass(frozen=True)
class AlfworldRuntime:
    """Lazily imported ALFWorld runtime handles."""

    textworld: Any
    AlfredDemangler: Any
    AlfredInfos: Any
    default_data_dir: str


def _setup_error_detail() -> str:
    return (
        "ALFWorld text benchmark requires a separate installation. "
        "Install text-only dependencies with "
        "`uv pip install --python .venv/bin/python alfworld`, "
        "then download benchmark data via `uv run alfworld-download`."
    )


def load_alfworld_runtime() -> AlfworldRuntime:
    """Import ALFWorld lazily and return runtime handles with clear setup errors."""
    try:
        import textworld
        import textworld.gym  # noqa: F401
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos
        from alfworld.info import ALFWORLD_DATA
    except Exception as exc:  # pragma: no cover - depends on external install
        raise AlfworldSetupError(_setup_error_detail()) from exc

    return AlfworldRuntime(
        textworld=textworld,
        AlfredDemangler=AlfredDemangler,
        AlfredInfos=AlfredInfos,
        default_data_dir=str(ALFWORLD_DATA),
    )


def resolve_alfworld_split_dir(
    *,
    split_name: str,
    split_path: str | None = None,
    data_dir: str | None = None,
) -> str:
    """Resolve split directory from explicit path or ALFWORLD_DATA defaults."""
    split_clean = str(split_name).strip()
    if split_path:
        resolved = os.path.expandvars(str(split_path))
        resolved_path = Path(resolved)
        if resolved_path.exists():
            return str(resolved_path)
        raise AlfworldSetupError(
            f"ALFWorld split path not found: {resolved}. "
            "Run `uv run alfworld-download` or set dataset.split_path."
        )

    runtime = load_alfworld_runtime()
    base_data_dir = os.path.expandvars(str(data_dir)) if data_dir else runtime.default_data_dir
    split_dir = Path(base_data_dir) / "json_2.1.1" / split_clean
    if split_dir.exists():
        return str(split_dir)

    raise AlfworldSetupError(
        f"ALFWorld split directory not found: {split_dir}. "
        "Run `uv run alfworld-download` and optionally set ALFWORLD_DATA."
    )
