"""Adapters bridging tau2 half-duplex gym environment into our episode loop."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Optional

from benchmarks.tau2.setup import load_tau2_runtime, validate_tau2_domain


@dataclass
class Tau2ResetResult:
    observation_raw: str
    incoming_user_message: Optional[str]
    info: Dict[str, Any]


@dataclass
class Tau2StepResult:
    observation_raw: str
    incoming_user_message: Optional[str]
    tool_result_raw: Optional[str]
    reward: float
    terminated: bool
    truncated: bool
    simulation_termination_reason: Optional[str]
    benchmark_result: Optional[Dict[str, Any]]
    info: Dict[str, Any]


class Tau2EnvAdapter:
    """Bridge between our loop and tau2's half-duplex environment/user simulator."""

    def __init__(
        self,
        domain: str,
        task_id: str,
        max_steps: int,
        user_llm: Optional[str] = None,
        user_llm_args: Optional[Dict[str, Any]] = None,
    ):
        runtime = load_tau2_runtime()
        self.domain = validate_tau2_domain(domain)
        self.task_id = str(task_id)

        env_constructor = runtime.registry.get_env_constructor(self.domain)
        self._domain_env = env_constructor(solo_mode=False)
        self._policy = self._domain_env.get_policy()
        self._tools = list(self._domain_env.get_tools())

        self._gym_env = runtime.AgentGymEnv(
            domain=self.domain,
            task_id=self.task_id,
            max_steps=int(max_steps),
            user_llm=user_llm,
            user_llm_args=user_llm_args,
            all_messages_as_observation=False,
        )

    def get_policy(self) -> str:
        return self._policy

    def get_tools(self):
        return list(self._tools)

    def reset(self) -> Tau2ResetResult:
        observation_raw, info = self._gym_env.reset()
        incoming_user_message, _ = self._extract_observation(observation_raw)
        return Tau2ResetResult(
            observation_raw=observation_raw,
            incoming_user_message=incoming_user_message,
            info=dict(info),
        )

    def dispatch_tool(self, tool_name: str, tool_args: Dict[str, Any]) -> Tau2StepResult:
        payload = {
            "name": str(tool_name),
            "arguments": dict(tool_args),
            "requestor": "assistant",
        }
        action = json.dumps(payload, ensure_ascii=False)
        return self._step(action=action, expect_tool_result=True)

    def send_response(self, message_text: str) -> Tau2StepResult:
        return self._step(action=str(message_text), expect_tool_result=False)

    def close(self) -> None:
        close_fn = getattr(self._gym_env, "close", None)
        if callable(close_fn):
            close_fn()

    def _step(self, action: str, expect_tool_result: bool) -> Tau2StepResult:
        observation_raw, reward, terminated, truncated, info = self._gym_env.step(action)
        incoming_user_message, tool_result_raw = self._extract_observation(observation_raw)
        if not expect_tool_result:
            tool_result_raw = None

        info_copy = dict(info)
        simulation_termination_reason = self._parse_simulation_termination_reason(info_copy)
        benchmark_result = self._parse_benchmark_result(info_copy, reward=float(reward))

        return Tau2StepResult(
            observation_raw=observation_raw,
            incoming_user_message=incoming_user_message,
            tool_result_raw=tool_result_raw,
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            simulation_termination_reason=simulation_termination_reason,
            benchmark_result=benchmark_result,
            info=info_copy,
        )

    @staticmethod
    def _extract_observation(observation_raw: str) -> tuple[Optional[str], Optional[str]]:
        if not observation_raw:
            return None, None

        incoming_user_message: Optional[str] = None
        tool_chunks = []

        for line in observation_raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            lower = stripped.lower()
            if lower.startswith("user:"):
                incoming_user_message = stripped.split(":", 1)[1].strip()
            elif lower.startswith("tool:"):
                tool_chunks.append(stripped.split(":", 1)[1].strip())

        tool_result_raw = "\n".join(tool_chunks) if tool_chunks else None
        return incoming_user_message, tool_result_raw

    @staticmethod
    def _parse_benchmark_result(
        info: Dict[str, Any],
        reward: float,
    ) -> Optional[Dict[str, Any]]:
        raw = info.get("reward_info")
        parsed: Optional[Dict[str, Any]] = None

        if isinstance(raw, dict):
            parsed = dict(raw)
        elif isinstance(raw, str) and raw.strip():
            try:
                loaded = json.loads(raw)
            except json.JSONDecodeError:
                parsed = {"reward_info_raw": raw}
            else:
                if isinstance(loaded, dict):
                    parsed = loaded
                else:
                    parsed = {"reward_info": loaded}

        if parsed == {}:
            return None
        if parsed is None:
            return None

        if "reward" not in parsed:
            parsed["reward"] = reward
        return parsed

    @staticmethod
    def _parse_simulation_termination_reason(info: Dict[str, Any]) -> Optional[str]:
        raw = info.get("simulation_run")
        simulation_data: Optional[Dict[str, Any]] = None

        if isinstance(raw, dict):
            simulation_data = raw
        elif isinstance(raw, str) and raw.strip():
            try:
                loaded = json.loads(raw)
            except json.JSONDecodeError:
                simulation_data = None
            else:
                if isinstance(loaded, dict):
                    simulation_data = loaded

        if not simulation_data:
            return None
        termination_reason = simulation_data.get("termination_reason")
        if isinstance(termination_reason, str) and termination_reason.strip():
            return termination_reason.strip()
        return None
