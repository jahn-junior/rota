"""Run records: contributions, step records, and the final RunResult."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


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
    context: dict[str, Contribution] = {}
    trace: list[StepRecord] = []
    cost: float = 0.0
    usage: Usage = Usage()
    cost_by_agent: dict[str, float] = {}

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    def diff(self) -> str:
        """A unified diff of the input workspace against the output workspace."""
        return diff_trees(Path(self.input), Path(self.output))


def _usage_of(record: StepRecord) -> Usage:
    return record.usage or Usage()


def aggregate(trace: list[StepRecord]) -> tuple[float, Usage, dict[str, float]]:
    cost = 0.0
    usage = Usage()
    by_agent: dict[str, float] = {}
    for record in trace:
        u = _usage_of(record)
        if u.cost_usd is not None:
            cost += u.cost_usd
            if record.agent:
                by_agent[record.agent] = by_agent.get(record.agent, 0.0) + u.cost_usd
        usage = Usage(
            input_tokens=usage.input_tokens + u.input_tokens,
            output_tokens=usage.output_tokens + u.output_tokens,
            reasoning_tokens=usage.reasoning_tokens + u.reasoning_tokens,
            cost_usd=cost if cost else None,
        )
    return cost, usage, by_agent


def diff_trees(input_dir: Path, output_dir: Path) -> str:
    """Unified diff across two files or directories. Added/removed files are listed."""
    if input_dir.is_file():
        out = list(
            difflib.unified_diff(
                input_dir.read_text(encoding="utf-8").splitlines(keepends=True),
                output_dir.read_text(encoding="utf-8").splitlines(keepends=True),
                fromfile=str(input_dir),
                tofile=str(output_dir),
            )
        )
        return "".join(out) if out else "(no differences)\n"

    in_files = {p.relative_to(input_dir) for p in input_dir.rglob("*") if p.is_file()}
    out_files = {p.relative_to(output_dir) for p in output_dir.rglob("*") if p.is_file()}
    sections = []
    for rel in sorted(in_files | out_files):
        src = input_dir / rel
        dst = output_dir / rel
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
