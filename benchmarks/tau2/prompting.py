"""Prompt rendering helpers for tau2 ReAct runs."""

from __future__ import annotations

import os


def build_tau2_system_prompt(
    template_path: str,
    domain: str,
    domain_policy: str,
    tool_descriptions: str,
) -> str:
    if not os.path.exists(template_path):
        raise FileNotFoundError(f"Prompt file not found: {template_path}")

    with open(template_path, "r", encoding="utf-8") as f:
        template = f.read()

    rendered = (
        template.replace("{{TAU2_DOMAIN}}", str(domain))
        .replace("{{TAU2_POLICY}}", str(domain_policy))
        .replace("{{TAU2_TOOL_SPECS}}", str(tool_descriptions))
    )
    return rendered.strip()
