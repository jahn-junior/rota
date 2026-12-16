"""Run records: contributions, step records, and the final RunResult."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class Usage(BaseModel):
    """Token and cost figures for one step, as reported by the harness."""

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float | None = None


class Contribution(BaseModel):
    """An agent's latest contribution to the implicit context map."""

    agent: str
    kind: Literal["response", "decision"]
    text: str | None = None
    decision: str | None = None
    reason: str | None = None


class StepRecord(BaseModel):
    """One executed action: what ran, what it produced, what it cost."""

    index: int
    agent: str | None = None
    action: Literal["materialize", "session", "decide"]
    kind: str | None = None
    text: str | None = None
    decision: str | None = None
    reason: str | None = None
    usage: Usage | None = None
    duration_ms: float | None = None
    error: str | None = None


class RunErrorInfo(BaseModel):
    agent: str | None = None
    action: str | None = None
    cause: str = ""


class RunResult(BaseModel):
    name: str
    status: Literal["completed", "failed", "aborted"]
    error: RunErrorInfo | None = None
    input: str
    output: str
    context: dict[str, Contribution] = Field(default_factory=dict)
    trace: list[StepRecord] = Field(default_factory=list)
    cost: float = 0.0
    usage: Usage = Field(default_factory=Usage)
    cost_by_agent: dict[str, float] = Field(default_factory=dict)

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    def diff(self) -> str:
        """A unified diff of the input workspace against the output workspace."""
        return diff_trees(Path(self.input), Path(self.output))


def aggregate(trace: list[StepRecord]) -> tuple[float, Usage, dict[str, float]]:
    cost = 0.0
    any_priced = False
    input_tokens = 0
    output_tokens = 0
    reasoning_tokens = 0
    by_agent: dict[str, float] = {}
    for record in trace:
        u = record.usage
        if u is None:
            continue
        input_tokens += u.input_tokens
        output_tokens += u.output_tokens
        reasoning_tokens += u.reasoning_tokens
        if u.cost_usd is not None:
            any_priced = True
            cost += u.cost_usd
            if record.agent:
                by_agent[record.agent] = by_agent.get(record.agent, 0.0) + u.cost_usd
    usage = Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        cost_usd=cost if any_priced else None,
    )
    return cost, usage, by_agent


def diff_trees(input_path: Path, output_path: Path) -> str:
    """Unified diff across two files or directories. Added/removed files are listed."""
    if not output_path.exists():
        return "(no output workspace)\n"
    if input_path.is_file():
        a = input_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        b = output_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        out = list(difflib.unified_diff(a, b, fromfile=str(input_path), tofile=str(output_path)))
        return "".join(out) if out else "(no differences)\n"

    in_files = {p.relative_to(input_path) for p in input_path.rglob("*") if p.is_file()}
    out_files = {p.relative_to(output_path) for p in output_path.rglob("*") if p.is_file()}
    sections = []
    for rel in sorted(in_files | out_files):
        src = input_path / rel
        dst = output_path / rel
        if rel not in in_files:
            sections.append(f"+++ added: {rel}\n")
            continue
        if rel not in out_files:
            sections.append(f"--- removed: {rel}\n")
            continue
        a = src.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        b = dst.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        if a == b:
            continue
        sections.append("".join(difflib.unified_diff(a, b, fromfile=str(rel), tofile=str(rel))))
    return "".join(sections) if sections else "(no differences)\n"
