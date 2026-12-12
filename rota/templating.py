"""Prompt rendering: the only template variables are {{ input }}, {{ output }},
and {{ context.<agent> }}. Nothing enters a prompt unless its template renders it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from jinja2 import Environment, StrictUndefined

if TYPE_CHECKING:
    from rota.trace import Contribution


def _environment() -> Environment:
    return Environment(
        undefined=StrictUndefined,
        keep_trailing_newline=True,
        autoescape=False,
    )


def template_context(
    input: str,
    output: str,
    agents: Mapping[str, Contribution | None],
    gate_agents: set[str],
) -> dict:
    """Build the Jinja context dict.

    Agents that have not run yet get placeholder values so `{% if context.x %}`
    works from the first pass: gates contribute None (falsy, and .decision/.reason
    on it raises a strict error - guard with the if), producers contribute "".
    Only genuine typos (names that are no agent at all) raise.
    """
    context: dict = {}
    for agent, contribution in agents.items():
        if contribution is None:
            context[agent] = None if agent in gate_agents else ""
        elif contribution.kind == "decision":
            context[agent] = {"decision": contribution.decision, "reason": contribution.reason}
        else:
            context[agent] = contribution.text or ""
    return context


def render(template: str, input: str, output: str, context: dict) -> str:
    env = _environment()
    return env.from_string(template).render(input=input, output=output, context=context)
