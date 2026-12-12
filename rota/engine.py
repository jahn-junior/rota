"""The run engine.

Purity contract (the Temporal seam):
  - ``RunState.begin``, ``next_action`` and ``apply`` are pure: no I/O, no clock,
    no randomness. The same inputs always produce the same outputs.
  - ``RunEnv.build`` and ``Network.run`` (in graph.py) are driver-side setup and
    execution: they may touch the filesystem and the harness.

Every side effect is an Action the engine *describes* and the driver *executes*:
  - Materialize: seed the output workspace from the input workspace.
  - Session:    run one tool-using agent session within its guardrails.
  - Decide:     commit a gate's constrained decision.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from rota.models import Condition
from rota.templating import render, template_context
from rota.trace import Contribution, RunErrorInfo, RunResult, StepRecord, Usage, aggregate

if TYPE_CHECKING:
    from rota.graph import Network


# ---------------------------------------------------------------------------
# Environment resolution (driver-side setup)
# ---------------------------------------------------------------------------


class RunEnv(BaseModel):
    """The resolved environment for one run: paths and prompt templates."""

    input: str
    output: str
    templates: dict[str, str]

    @classmethod
    def build(
        cls,
        net: Network,
        input: str | None = None,
        output: str | None = None,
        prompts: str | None = None,
    ) -> RunEnv:
        """Resolve run() kwargs over the YAML values; any key absent from both
        is an error. Reads prompt files. Driver-side I/O."""
        from rota.models import ConfigError

        missing = []
        resolved: dict[str, str] = {}
        for key, override in (("input", input), ("output", output), ("prompts", prompts)):
            value = override if override is not None else getattr(net.config, key, None)
            if value is None:
                missing.append(key)
            else:
                resolved[key] = str(Path(value).resolve())
        if missing:
            raise ConfigError(
                "run cannot start: no value for "
                + ", ".join(missing)
                + " (declare them in rota.yaml or pass them to run()/the CLI)"
            )

        in_path = Path(resolved["input"])
        if not in_path.exists():
            raise ConfigError(f"input does not exist: {in_path}")
        out_path = Path(resolved["output"])
        if out_path.exists():
            raise ConfigError(
                f"refusing to overwrite existing output {out_path}; "
                "delete it or choose another path"
            )

        prompts_dir = Path(resolved["prompts"])
        if not prompts_dir.is_dir():
            raise ConfigError(f"prompts directory does not exist: {prompts_dir}")

        problems = []
        templates: dict[str, str] = {}
        for name, spec in net.agents.items():
            path = prompts_dir / spec.prompt
            if not path.is_file():
                problems.append(f"agents.{name}: prompt file not found: {path}")
                continue
            templates[name] = path.read_text(encoding="utf-8")
        if problems:
            raise ConfigError("run cannot start: prompt files missing", problems)

        return cls(input=str(in_path), output=str(out_path), templates=templates)


# ---------------------------------------------------------------------------
# Actions and results
# ---------------------------------------------------------------------------


class Action(BaseModel):
    """A described side effect. One of exactly three kinds, in flight one at a time."""

    id: int
    kind: Literal["materialize", "session", "decide"]
    agent: str | None = None
    model: str | None = None
    prompt: str | None = None
    report: str | None = None
    vocabulary: list[str] = []
    read_only: bool = False
    input: str | None = None
    output: str | None = None


class ActionResult(BaseModel):
    """The driver's answer to an action, folded into state by apply()."""

    action_id: int
    kind: Literal["materialize", "session", "decision", "failure"]
    text: str | None = None
    decision: str | None = None
    reason: str | None = None
    usage: Usage | None = None
    duration_ms: float | None = None
    error: str | None = None

    @classmethod
    def failure(cls, action_id: int, cause: str) -> ActionResult:
        return cls(action_id=action_id, kind="failure", error=cause)


# ---------------------------------------------------------------------------
# Run state
# ---------------------------------------------------------------------------


class RunState(BaseModel):
    """The complete, JSON-serializable state of one run."""

    model_config = ConfigDict(validate_assignment=False)

    status: Literal["running", "completed", "failed", "aborted"] = "running"
    network_name: str = "network"
    input: str
    output: str
    templates: dict[str, str] = {}
    materialized: bool = False
    decide_for: str | None = None
    pending: list[str] = []
    context: dict[str, Contribution] = {}
    gate_reports: dict[str, str] = {}
    steps: int = 0
    max_steps: int | None = None
    next_action_id: int = 1
    trace: list[StepRecord] = []
    error: RunErrorInfo | None = None

    # -- lifecycle ---------------------------------------------------------

    @classmethod
    def begin(cls, net: Network, env: RunEnv, max_steps: int | None = None) -> RunState:
        if max_steps is not None and max_steps < 1:
            from rota.models import ConfigError

            raise ConfigError("max_steps must be >= 1")
        return cls(
            network_name=net.name,
            input=env.input,
            output=env.output,
            templates=env.templates,
            pending=net.entry_agents(),
            max_steps=max_steps,
        )

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    @classmethod
    def from_json(cls, raw: str) -> RunState:
        return cls.model_validate_json(raw)

    def result(self) -> RunResult:
        status = self.status if self.status != "running" else "completed"
        cost, usage, by_agent = aggregate(self.trace)
        return RunResult(
            name=self.network_name,
            status=status,
            error=self.error,
            input=self.input,
            output=self.output,
            context=self.context,
            trace=self.trace,
            cost=cost,
            usage=usage,
            cost_by_agent=by_agent,
        )


# ---------------------------------------------------------------------------
# The pure transition functions
# ---------------------------------------------------------------------------


def _render_prompt(net: Network, state: RunState, agent: str) -> str:
    gates = {n for n, spec in net.agents.items() if spec.is_gate()}
    contributions = {name: state.context.get(name) for name in net.agents}
    ctx = template_context(state.input, state.output, contributions, gates)
    return render(state.templates[agent], input=state.input, output=state.output, context=ctx)


def _derive_action(net: Network, state: RunState) -> Action | None:
    """The action that is next in flight, or None when the run is quiescent/over.

    Shared by next_action and apply so both always agree.
    """
    if state.status != "running":
        return None
    if not state.materialized:
        return Action(
            id=state.next_action_id,
            kind="materialize",
            input=state.input,
            output=state.output,
        )
    if state.decide_for is not None:
        agent = state.decide_for
        spec = net.agent(agent)
        return Action(
            id=state.next_action_id,
            kind="decide",
            agent=agent,
            model=spec.model,
            report=state.gate_reports.get(agent, ""),
            vocabulary=spec.decision or [],
        )
    if state.pending:
        agent = state.pending[0]
        spec = net.agent(agent)
        return Action(
            id=state.next_action_id,
            kind="session",
            agent=agent,
            model=spec.model,
            prompt=_render_prompt(net, state, agent),
            read_only=spec.is_gate(),
        )
    return None


def next_action(net: Network, state: RunState) -> Action | None:
    """Pure: the next action to execute, or None when the run is over."""
    return _derive_action(net, state)


def _condition_subject(contribution: Contribution) -> str:
    if contribution.kind == "decision":
        return contribution.reason or contribution.text or ""
    return contribution.text or ""


def _eval_condition(cond: Condition, subject: str) -> bool:
    if cond.contains is not None:
        return cond.contains in subject
    if cond.equals is not None:
        return subject == cond.equals
    if cond.matches is not None:
        return re.search(cond.matches, subject) is not None
    if cond.not_ is not None:
        return not _eval_condition(cond.not_, subject)
    if cond.all is not None:
        return all(_eval_condition(c, subject) for c in cond.all)
    if cond.any is not None:
        return any(_eval_condition(c, subject) for c in cond.any)
    return False


def _when_fires(when, contribution: Contribution) -> bool:
    if when is None:
        return True
    if isinstance(when, str):
        return contribution.kind == "decision" and contribution.decision == when
    return _eval_condition(when, _condition_subject(contribution))


def _fire_edges(net: Network, state: RunState, sender: str) -> None:
    """Wake targets of the sender's edges that fire. Join-on-any, definition order."""
    contribution = state.context[sender]
    order = {name: i for i, name in enumerate(net.agents)}
    for link in net.agent(sender).to:
        if not _when_fires(link.when, contribution):
            continue
        target_spec = net.agent(link.agent)
        recv = next((fl for fl in target_spec.from_ if fl.agent == sender), None)
        if recv is not None and not _when_fires(recv.when, contribution):
            continue
        if link.agent not in state.pending:
            state.pending = sorted(state.pending + [link.agent], key=lambda n: order[n])


def _record(state: RunState, **kwargs) -> None:
    state.trace.append(StepRecord(index=len(state.trace), **kwargs))


def _check_finished(state: RunState) -> None:
    """Called after each agent activation folds; decides completed vs aborted."""
    if state.decide_for is None and not state.pending:
        state.status = "completed"
    elif state.max_steps is not None and state.steps >= state.max_steps:
        state.status = "aborted"


def apply(net: Network, state: RunState, result: ActionResult) -> RunState:
    """Pure fold: the next state given the driver's result for the outstanding action."""
    action = _derive_action(net, state)
    if action is None:
        raise ValueError("apply() called but no action is in flight")
    if result.action_id != action.id:
        raise ValueError(
            f"result is for action {result.action_id}, but action {action.id} is in flight"
        )

    new = state.model_copy(deep=True)
    new.next_action_id = action.id + 1

    if result.kind == "failure":
        new.status = "failed"
        new.error = RunErrorInfo(
            agent=action.agent, action=action.kind, cause=result.error or "unknown error"
        )
        _record(
            new,
            agent=action.agent,
            action=action.kind,
            error=result.error,
            duration_ms=result.duration_ms,
        )
        return new

    if action.kind == "materialize":
        new.materialized = True
        _record(new, action="materialize", duration_ms=result.duration_ms)
        return new

    agent = action.agent
    assert agent is not None

    if action.kind == "session":
        spec = net.agent(agent)
        _record(
            new,
            agent=agent,
            action="session",
            kind="report" if spec.is_gate() else "response",
            text=result.text,
            usage=result.usage,
            duration_ms=result.duration_ms,
        )
        if spec.is_gate():
            new.gate_reports[agent] = result.text or ""
            new.decide_for = agent
        else:
            new.context[agent] = Contribution(agent=agent, kind="response", text=result.text or "")
            new.pending = new.pending[1:]
            new.steps += 1
            _fire_edges(net, new, agent)
            _check_finished(new)
        return new

    # action.kind == "decide"
    vocabulary = action.vocabulary
    if result.decision not in vocabulary:
        new.status = "failed"
        new.error = RunErrorInfo(
            agent=agent,
            action="decide",
            cause=f"decision {result.decision!r} is not in the declared vocabulary {vocabulary}",
        )
        _record(
            new,
            agent=agent,
            action="decide",
            decision=result.decision,
            reason=result.reason,
            error=new.error.cause,
            duration_ms=result.duration_ms,
        )
        return new

    report = new.gate_reports.get(agent, "")
    new.context[agent] = Contribution(
        agent=agent,
        kind="decision",
        text=report,
        decision=result.decision,
        reason=result.reason if result.reason is not None else report,
    )
    new.gate_reports[agent] = report
    new.decide_for = None
    new.pending = new.pending[1:]
    new.steps += 1
    _record(
        new,
        agent=agent,
        action="decide",
        kind="decision",
        decision=result.decision,
        reason=result.reason if result.reason is not None else report,
        usage=result.usage,
        duration_ms=result.duration_ms,
    )
    _fire_edges(net, new, agent)
    _check_finished(new)
    return new


# ---------------------------------------------------------------------------
# Driver-side action execution helpers (used by Network.run and the CLI)
# ---------------------------------------------------------------------------


def materialize_workspace(action: Action) -> None:
    """Seed the output workspace from the input workspace (driver-side file ops)."""
    src = Path(action.input)
    dst = Path(action.output)
    if src.is_dir():
        shutil.copytree(src, dst)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
