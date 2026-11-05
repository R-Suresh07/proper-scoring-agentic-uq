"""Prompt rendering helpers for ALFWorld runs."""

from __future__ import annotations

import os


def build_alfworld_system_prompt(
    template_path: str,
    split_name: str,
) -> str:
    if not os.path.exists(template_path):
        raise FileNotFoundError(f"Prompt file not found: {template_path}")

    with open(template_path, "r", encoding="utf-8") as f:
        template = f.read()

    return template.replace("{{ALFWORLD_SPLIT}}", str(split_name)).strip()
