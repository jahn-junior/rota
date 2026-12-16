"""Prompt composition: plain-text instructions plus workspace guardrails and prior context."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rota.trace import Contribution


def compose_prompt(
    instructions: str,
    input: str,
    output: str,
    contributions: Mapping[str, Contribution],
    *,
    read_only: bool = False,
) -> str:
    """Assemble a session prompt from plain-text instructions, workspace
    paths, and prior agent contributions."""
    out_mode = "read-only" if read_only else "writable"
    sections = [
        instructions.rstrip(),
        f"## Workspace\n- Input (read-only): {input}\n- Output ({out_mode}): {output}",
    ]
    if contributions:
        ctx_lines = ["## Prior agent context"]
        for name, c in contributions.items():
            if c.kind == "decision":
                ctx_lines.append(f"\n### {name} (decision: {c.decision})")
                if c.reason:
                    ctx_lines.append(c.reason)
            else:
                ctx_lines.append(f"\n### {name}")
                if c.text:
                    ctx_lines.append(c.text)
        sections.append("\n".join(ctx_lines))
    return "\n\n".join(sections) + "\n"
