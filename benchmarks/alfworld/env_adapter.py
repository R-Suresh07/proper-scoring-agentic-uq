"""Adapter bridging ALFWorld text env to our episode loop."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import threading
from typing import Any, Dict, List, Optional

from benchmarks.alfworld.setup import load_alfworld_runtime


_TEXTWORLD_ENV_LOCK = threading.RLock()


@dataclass
class AlfworldResetResult:
    observation_text: str
    admissible_commands: List[str]
    info: Dict[str, Any]


@dataclass
class AlfworldStepResult:
    observation_text: str
    admissible_commands: List[str]
    score: float
    done: bool
    won: bool
    info: Dict[str, Any]


def _first(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        return value[0]
    return value


def _to_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    return {}


def _extract_observation(obs_raw: Any) -> str:
    value = _first(obs_raw)
    if value is None:
        return ""
    return str(value)


def _extract_admissible_commands(info: Dict[str, Any]) -> List[str]:
    raw = info.get("admissible_commands")
    if raw is None or isinstance(raw, (str, bytes)):
        return []

    try:
        values = list(raw) if isinstance(raw, Sequence) else []
    except TypeError:
        return []

    if not values:
        return []
    if all(isinstance(item, str) for item in values):
        return [item for item in values if item]

    first = values[0]
    if first is None or isinstance(first, (str, bytes)):
        return [str(first)] if first else []
    try:
        nested_values = list(first) if isinstance(first, Sequence) else []
    except TypeError:
        return []
    if all(isinstance(item, str) for item in nested_values):
        return [item for item in nested_values if item]
    return []


def _extract_bool(info: Dict[str, Any], key: str, default: bool = False) -> bool:
    return _coerce_bool(_first(info.get(key)), default=default)


def _coerce_bool(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return bool(default)


def _extract_score(info: Dict[str, Any], step_score: Any) -> float:
    raw_score = _first(info.get("score"))
    if raw_score is None:
        raw_score = _first(step_score)
    if isinstance(raw_score, (int, float)):
        return float(raw_score)
    return 0.0


class AlfworldEnvAdapter:
    """Single-game ALFWorld TextWorld env wrapper."""

    def __init__(
        self,
        *,
        game_file: str,
        max_env_steps: int,
    ):
        runtime = load_alfworld_runtime()
        textworld = runtime.textworld

        request_infos = textworld.EnvInfos(
            won=True,
            admissible_commands=True,
            score=True,
            max_score=True,
            intermediate_reward=True,
            extras=["gamefile"],
        )
        with _TEXTWORLD_ENV_LOCK:
            env_id = textworld.gym.register_game(
                game_file,
                request_infos,
                max_episode_steps=int(max_env_steps),
                wrappers=[runtime.AlfredDemangler(), runtime.AlfredInfos],
            )
            self._gym_env = textworld.gym.make(env_id)

    def reset(self) -> AlfworldResetResult:
        with _TEXTWORLD_ENV_LOCK:
            obs_raw, info_raw = self._gym_env.reset()
        info = _to_dict(info_raw)
        return AlfworldResetResult(
            observation_text=_extract_observation(obs_raw),
            admissible_commands=_extract_admissible_commands(info),
            info=info,
        )

    def step(self, action_text: str) -> AlfworldStepResult:
        with _TEXTWORLD_ENV_LOCK:
            obs_raw, score_raw, done_raw, info_raw = self._gym_env.step(str(action_text))
        info = _to_dict(info_raw)
        return AlfworldStepResult(
            observation_text=_extract_observation(obs_raw),
            admissible_commands=_extract_admissible_commands(info),
            score=_extract_score(info, score_raw),
            done=_coerce_bool(_first(done_raw), default=False),
            won=_extract_bool(info, "won", default=False),
            info=info,
        )

    def close(self) -> None:
        close_fn = getattr(self._gym_env, "close", None)
        if callable(close_fn):
            with _TEXTWORLD_ENV_LOCK:
                close_fn()
