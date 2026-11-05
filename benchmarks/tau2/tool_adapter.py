"""Generic tau2 tool adapter for listing benchmark-native tool specs and dispatching calls."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List


@dataclass(frozen=True)
class Tau2ToolSpec:
    name: str
    description: str
    parameters_json_schema: Dict[str, Any]


class Tau2ToolAdapter:
    """Single generic adapter for tau2 tool listing and dispatch by tool name."""

    def __init__(
        self,
        tools: List[Any],
        dispatcher: Callable[[str, Dict[str, Any]], Any],
    ):
        self._tools = list(tools)
        self._dispatcher = dispatcher
        self._tool_specs = [self._to_spec(tool) for tool in self._tools]
        self._spec_by_name = {spec.name: spec for spec in self._tool_specs}

    def list_tool_specs(self) -> List[Tau2ToolSpec]:
        return sorted(self._tool_specs, key=lambda spec: spec.name)

    def format_tool_descriptions(self) -> str:
        """Render benchmark-native tool descriptions for prompt injection."""
        blocks: List[str] = []
        for idx, spec in enumerate(self.list_tool_specs(), start=1):
            schema_text = json.dumps(spec.parameters_json_schema, ensure_ascii=False)
            blocks.append(
                f"{idx}. {spec.name}\n"
                f"Description: {spec.description or 'No description provided.'}\n"
                f"Parameters JSON schema: {schema_text}"
            )
        return "\n\n".join(blocks)

    def dispatch(self, tool_name: str, tool_args: Dict[str, Any]):
        if tool_name not in self._spec_by_name:
            known = ", ".join(sorted(self._spec_by_name.keys()))
            raise ValueError(f"Unknown tau2 tool '{tool_name}'. Known tools: {known}")
        if not isinstance(tool_args, dict):
            raise ValueError("tool_args must be a JSON object (dict)")
        return self._dispatcher(tool_name, dict(tool_args))

    @staticmethod
    def _to_spec(tool: Any) -> Tau2ToolSpec:
        schema: Dict[str, Any] = {}
        description = ""
        parameters: Dict[str, Any] = {}

        openai_schema = getattr(tool, "openai_schema", None)
        if isinstance(openai_schema, dict):
            schema = openai_schema
            function_schema = schema.get("function")
            if isinstance(function_schema, dict):
                description = str(function_schema.get("description") or "")
                params_obj = function_schema.get("parameters")
                if isinstance(params_obj, dict):
                    parameters = params_obj

        if not description:
            description = str(getattr(tool, "short_desc", "") or "")
        if not description:
            description = str(getattr(tool, "__doc__", "") or "").strip()

        return Tau2ToolSpec(
            name=str(getattr(tool, "name", "")).strip(),
            description=description.strip(),
            parameters_json_schema=parameters,
        )
