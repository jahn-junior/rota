"""The run engine.

Purity contract (the Temporal seam):
  - ``RunState.begin``, ``next_action`` and ``apply`` are pure: no I/O, no clock,
    no randomness. The same inputs always produce the same outputs.
  - ``RunEnv.build``, ``materialize_workspace``, and ``Network.run`` (in graph.py)
    are driver-side setup and execution: they may touch the filesystem and the harness.

Every side effect is an Action the engine *describes* and the driver *executes*:
  - Materialize: prepare an agent's independent workspace copy (or join incoming copies).
  - Session:     run one tool-using agent session within its guardrails.
  - Decide:      commit a gate's constrained decision.
  - Finalize:    materialize the final deliverable into the output workspace.
"""

from __future__ import annotations

import difflib
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from rota.models import Condition, ConfigError
from rota.trace import Contribution, RunErrorInfo, RunResult, StepRecord, Usage, aggregate

if TYPE_CHECKING:
    from rota.graph import Network


class WorkspaceMergeError(RuntimeError):
    """Raised when parallel branches make conflicting edits to the same path."""


class RunEnv(BaseModel):
    """The resolved environment for one run: paths, staging dir, and agent prompts."""

    input: str
    output: str
    work_dir: str
    prompts: dict[str, str]

    @classmethod
    def build(
        cls,
        net: Network,
        input: str | None = None,
        output: str | None = None,
        prompts: str | None = None,
    ) -> RunEnv:
        """Resolve run() kwargs (CWD-relative) over YAML values (rota.yaml-relative)
        and read prompt files."""
        yaml_base = net.source.parent if net.source is not None else Path.cwd()
        missing = []
        resolved: dict[str, str] = {}
        for key, override in (("input", input), ("output", output), ("prompts", prompts)):
            if override is not None:
                resolved[key] = str(Path(override).resolve())
            else:
                yaml_value = getattr(net.config, key, None)
                if yaml_value is None:
                    missing.append(key)
                else:
                    raw = Path(yaml_value)
                    resolved[key] = str((raw if raw.is_absolute() else yaml_base / raw).resolve())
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
        if out_path.is_relative_to(in_path):
            raise ConfigError(f"output path {out_path} cannot be inside input path {in_path}")

        prompts_dir = Path(resolved["prompts"])
        if not prompts_dir.is_dir():
            raise ConfigError(f"prompts directory does not exist: {prompts_dir}")

        problems = []
        agent_prompts: dict[str, str] = {}
        for name, spec in net.agents.items():
            path = prompts_dir / spec.prompt
            if not path.is_file():
                problems.append(f"agents.{name}: prompt file not found: {path}")
                continue
            agent_prompts[name] = path.read_text(encoding="utf-8")
        if problems:
            raise ConfigError("run cannot start: prompt files missing", problems)

        work_dir = out_path.parent / f".{out_path.name}.rota-work"
        return cls(
            input=str(in_path),
            output=str(out_path),
            work_dir=str(work_dir),
            prompts=agent_prompts,
        )


class Delivery(BaseModel):
    """One edge hand-off: independent workspace snapshot plus causal prompt lineage."""

    sender: str
    workspace: str
    trail: list[str] = Field(default_factory=list)
    lineage: dict[str, Contribution] = Field(default_factory=dict)
    lineage_order: dict[str, int] = Field(default_factory=dict)


class Action(BaseModel):
    """A described side effect. One in flight at a time."""

    id: int
    kind: Literal["materialize", "session", "decide", "finalize"]
    agent: str | None = None
    model: str | None = None
    prompt: str | None = None
    workspace: str | None = None
    report: str | None = None
    vocabulary: list[str] = Field(default_factory=list)
    read_only: bool = False
    input: str | None = None
    sources: list[str] = Field(default_factory=list)
    output: str | None = None

    @model_validator(mode="after")
    def _check_kind_fields(self) -> Action:
        if self.kind in ("materialize", "finalize") and (not self.input or not self.output):
            raise ValueError(f"{self.kind} action requires input and output")
        if self.kind == "session" and (
            not self.agent or not self.model or self.prompt is None or not self.workspace
        ):
            raise ValueError("session action requires agent, model, prompt, and workspace")
        if self.kind == "decide" and (not self.agent or not self.model or not self.vocabulary):
            raise ValueError("decide action requires agent, model, and vocabulary")
        return self


class ActionResult(BaseModel):
    """The driver's answer to an action, folded into state by apply()."""

    action_id: int
    kind: Literal["materialize", "session", "decision", "finalize", "failure"]
    text: str | None = None
    decision: str | None = None
    reason: str | None = None
    usage: Usage | None = None
    duration_ms: float | None = None
    error: str | None = None

    @model_validator(mode="after")
    def _check_kind_fields(self) -> ActionResult:
        if self.kind == "failure" and self.error is None:
            raise ValueError("failure result requires error")
        return self

    @classmethod
    def failure(cls, action_id: int, cause: str) -> ActionResult:
        return cls(action_id=action_id, kind="failure", error=cause)


class RunState(BaseModel):
    """The complete, JSON-serializable state of one run."""

    model_config = ConfigDict(validate_assignment=False)

    status: Literal["running", "completed", "failed"] = "running"
    network_name: str = "network"
    input: str
    output: str
    work_dir: str
    prompts: dict[str, str] = Field(default_factory=dict)
    pending: list[str] = Field(default_factory=list)
    waiting: list[str] = Field(default_factory=list)
    inbox: dict[str, list[Delivery]] = Field(default_factory=dict)
    active_workspaces: dict[str, str] = Field(default_factory=dict)
    active_trails: dict[str, list[str]] = Field(default_factory=dict)
    active_lineages: dict[str, dict[str, Contribution]] = Field(default_factory=dict)
    active_lineage_orders: dict[str, dict[str, int]] = Field(default_factory=dict)
    decide_reports: dict[str, str] = Field(default_factory=dict)
    agent_action_ids: dict[str, int] = Field(default_factory=dict)
    finalize_action_id: int | None = None
    last_workspace: str | None = None
    terminal_deliveries: list[Delivery] = Field(default_factory=list)
    finalized: bool = False
    context: dict[str, Contribution] = Field(default_factory=dict)
    next_action_id: int = 1
    trace: list[StepRecord] = Field(default_factory=list)
    error: RunErrorInfo | None = None

    @classmethod
    def begin(cls, net: Network, env: RunEnv) -> RunState:
        entries = net.entry_agents()
        return cls(
            network_name=net.name,
            input=env.input,
            output=env.output,
            work_dir=env.work_dir,
            prompts=env.prompts,
            pending=entries,
            agent_action_ids={agent: i + 1 for i, agent in enumerate(entries)},
            next_action_id=len(entries) + 1,
        )

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    @classmethod
    def from_json(cls, raw: str) -> RunState:
        return cls.model_validate_json(raw)

    def result(self) -> RunResult:
        if self.status == "running":
            raise ValueError("cannot produce RunResult while run is still running")
        cost, usage, by_agent = aggregate(self.trace)
        return RunResult(
            name=self.network_name,
            status=self.status,
            error=self.error,
            input=self.input,
            output=self.output,
            context=self.context,
            trace=self.trace,
            cost=cost,
            usage=usage,
            cost_by_agent=by_agent,
        )


def _agent_workspace_path(state: RunState, agent: str, action_id: int) -> str:
    in_path = Path(state.input)
    suffix = in_path.suffix if in_path.is_file() else ""
    return str(Path(state.work_dir) / f"{action_id}_{agent}{suffix}")


def _merge_deliveries(
    deliveries: list[Delivery], default_base: str
) -> tuple[str, list[str], list[str], dict[str, Contribution], dict[str, int]]:
    if not deliveries:
        return default_base, [], [default_base], {}, {}
    if len(deliveries) == 1:
        d = deliveries[0]
        return (
            default_base,
            [d.workspace],
            list(d.trail),
            dict(d.lineage),
            dict(d.lineage_order),
        )

    common = set.intersection(*(set(d.trail) for d in deliveries))
    base = next((p for p in reversed(deliveries[0].trail) if p in common), default_base)
    sources = [d.workspace for d in deliveries]
    trail = list(dict.fromkeys(p for d in deliveries for p in d.trail))

    lineage: dict[str, Contribution] = {}
    lineage_order: dict[str, int] = {}
    for d in deliveries:
        for agent_name, contrib in d.lineage.items():
            step = d.lineage_order.get(agent_name, 0)
            if agent_name not in lineage or step >= lineage_order[agent_name]:
                lineage[agent_name] = contrib
                lineage_order[agent_name] = step
    return base, sources, trail, lineage, lineage_order


def _compose_prompt(net: Network, state: RunState, agent: str) -> str:
    """Assemble a session prompt from plain-text instructions, workspace
    paths, and prior agent contributions from this content's lineage."""
    workspace = state.active_workspaces[agent]
    out_mode = "read-only" if net.agent(agent).is_gate() else "writable"
    sections = [
        state.prompts[agent].rstrip(),
        (f"## Workspace\n- Input (read-only): {state.input}\n- Output ({out_mode}): {workspace}"),
    ]
    agent_lineage = state.active_lineages.get(agent, {})
    prior = [(name, agent_lineage[name]) for name in net.agents if name in agent_lineage]
    if prior:
        ctx_lines = ["## Prior agent context"]
        for name, c in prior:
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


def next_actions(net: Network, state: RunState) -> list[Action]:
    """Pure: all currently ready actions that may execute concurrently."""
    if state.status != "running":
        return []
    if state.pending:
        actions: list[Action] = []
        for agent in state.pending:
            action_id = state.agent_action_ids[agent]
            spec = net.agent(agent)
            if agent in state.decide_reports:
                actions.append(
                    Action(
                        id=action_id,
                        kind="decide",
                        agent=agent,
                        model=spec.model,
                        report=state.decide_reports[agent],
                        vocabulary=spec.decision or [],
                    )
                )
            elif agent not in state.active_workspaces:
                deliveries = state.inbox.get(agent, [])
                base, sources, _, _, _ = _merge_deliveries(deliveries, state.input)
                actions.append(
                    Action(
                        id=action_id,
                        kind="materialize",
                        agent=agent,
                        input=base,
                        sources=sources,
                        output=_agent_workspace_path(state, agent, action_id),
                    )
                )
            else:
                actions.append(
                    Action(
                        id=action_id,
                        kind="session",
                        agent=agent,
                        model=spec.model,
                        prompt=_compose_prompt(net, state, agent),
                        workspace=state.active_workspaces[agent],
                        read_only=spec.is_gate(),
                    )
                )
        return actions
    if not state.finalized:
        action_id = (
            state.finalize_action_id
            if state.finalize_action_id is not None
            else state.next_action_id
        )
        base, sources, _, _, _ = _merge_deliveries(state.terminal_deliveries, state.input)
        return [
            Action(
                id=action_id,
                kind="finalize",
                input=base,
                sources=sources,
                output=state.output,
            )
        ]
    return []


def next_action(net: Network, state: RunState) -> Action | None:
    """Pure: the next action to execute, or None when the run is over."""
    actions = next_actions(net, state)
    return actions[0] if actions else None


def _condition_subject(contribution: Contribution) -> str:
    if contribution.kind == "decision":
        return contribution.reason or contribution.text or ""
    return contribution.text or ""


def _when_fires(when: str | Condition | None, contribution: Contribution) -> bool:
    if when is None:
        return True
    if isinstance(when, str):
        return contribution.kind == "decision" and contribution.decision == when
    return when.evaluate(_condition_subject(contribution))


def _can_reach(net: Network, start: str, target: str) -> bool:
    """True if `start` can reach `target` along directed edges without passing through `target`."""
    if start == target:
        return False
    seen = {start}
    stack = [start]
    while stack:
        node = stack.pop()
        for link in net.agent(node).to:
            if link.agent == target:
                return True
            if link.agent not in seen:
                seen.add(link.agent)
                stack.append(link.agent)
    return False


def _can_reach_within(net: Network, start: str, target: str, active: set[str]) -> bool:
    """True if `start` reaches `target` staying inside `active` intermediate nodes."""
    if start == target:
        return False
    seen = {start}
    stack = [start]
    while stack:
        node = stack.pop()
        for link in net.agent(node).to:
            if link.agent == target:
                return True
            if link.agent in active and link.agent not in seen:
                seen.add(link.agent)
                stack.append(link.agent)
    return False


def _blocks_waiting(net: Network, u: str, w: str, active: set[str]) -> bool:
    if u == w or not _can_reach(net, u, w):
        return False
    if not _can_reach(net, w, u):
        return True
    # Mutual cycle: keep the downstream node waiting while an upstream one in `active` leads to it.
    return _can_reach_within(net, u, w, active) and not _can_reach_within(net, w, u, active)


def _promote_ready(net: Network, state: RunState) -> None:
    """Move waiting agents to pending once no active/upstream waiting agent can reach them."""
    order = {name: i for i, name in enumerate(net.agents)}
    while True:
        active = set(state.pending) | set(state.waiting)
        promoted = []
        for w in state.waiting:
            blocked_by_pending = any(_can_reach(net, p, w) for p in state.pending)
            blocked_by_waiting = any(_blocks_waiting(net, u, w, active) for u in state.waiting)
            if not blocked_by_pending and not blocked_by_waiting:
                promoted.append(w)
        if not promoted:
            break
        for w in promoted:
            state.waiting.remove(w)
            state.pending.append(w)
            state.agent_action_ids[w] = state.next_action_id
            state.next_action_id += 1
        state.pending.sort(key=order.__getitem__)


def _deliver(state: RunState, target: str, delivery: Delivery) -> None:
    deliveries = state.inbox.setdefault(target, [])
    for i, existing in enumerate(deliveries):
        if existing.sender == delivery.sender:
            deliveries[i] = delivery
            break
    else:
        deliveries.append(delivery)
    if target not in state.waiting and target not in state.pending:
        state.waiting.append(target)


def _record(state: RunState, **kwargs) -> None:
    state.trace.append(StepRecord(index=len(state.trace), **kwargs))


def _finish_agent_step(
    net: Network, state: RunState, agent: str, contribution: Contribution, step_seq: int
) -> None:
    workspace = state.active_workspaces.pop(agent)
    trail = state.active_trails.pop(agent, [])
    lineage = state.active_lineages.pop(agent, {})
    lineage_order = state.active_lineage_orders.pop(agent, {})
    state.agent_action_ids.pop(agent, None)
    state.pending.remove(agent)

    outgoing = Delivery(
        sender=agent,
        workspace=workspace,
        trail=trail,
        lineage={**lineage, agent: contribution},
        lineage_order={**lineage_order, agent: step_seq},
    )

    fired = False
    for link in net.agent(agent).to:
        if _when_fires(link.when, contribution):
            _deliver(state, link.agent, outgoing)
            fired = True
    if not fired:
        state.terminal_deliveries.append(outgoing)
    if agent in state.inbox and agent not in state.waiting:
        state.waiting.append(agent)
    _promote_ready(net, state)
    if (
        not state.pending
        and not state.waiting
        and not state.finalized
        and state.finalize_action_id is None
    ):
        state.finalize_action_id = state.next_action_id
        state.next_action_id += 1


def apply(net: Network, state: RunState, result: ActionResult) -> RunState:
    """Pure fold: the next state given the driver's result for one in-flight action."""
    in_flight = {a.id: a for a in next_actions(net, state)}
    if not in_flight:
        raise ValueError("apply() called but no action is in flight")
    if result.action_id not in in_flight:
        raise ValueError(
            f"result is for action {result.action_id}, not in flight ({sorted(in_flight)})"
        )

    action = in_flight[result.action_id]
    new = state.model_copy(deep=True)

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

    if action.kind == "finalize":
        new.finalized = True
        new.finalize_action_id = None
        new.status = "completed"
        _record(new, action="finalize", duration_ms=result.duration_ms)
        return new

    agent = action.agent
    assert agent is not None

    if action.kind == "materialize":
        assert action.output is not None
        deliveries = new.inbox.pop(agent, [])
        _, _, trail, lineage, lineage_order = _merge_deliveries(deliveries, new.input)
        new.active_workspaces[agent] = action.output
        new.active_trails[agent] = [*trail, action.output]
        new.active_lineages[agent] = lineage
        new.active_lineage_orders[agent] = lineage_order
        new.last_workspace = action.output
        new.agent_action_ids[agent] = new.next_action_id
        new.next_action_id += 1
        _record(new, agent=agent, action="materialize", duration_ms=result.duration_ms)
        return new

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
            new.decide_reports[agent] = result.text or ""
            new.agent_action_ids[agent] = new.next_action_id
            new.next_action_id += 1
        else:
            contrib = Contribution(agent=agent, kind="response", text=result.text or "")
            new.context[agent] = contrib
            _finish_agent_step(net, new, agent, contrib, action.id)
        return new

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
            usage=result.usage,
            error=new.error.cause,
            duration_ms=result.duration_ms,
        )
        return new

    report = new.decide_reports.pop(agent, "")
    reason = result.reason if result.reason is not None else report
    contrib = Contribution(
        agent=agent,
        kind="decision",
        text=report,
        decision=result.decision,
        reason=reason,
    )
    new.context[agent] = contrib
    _record(
        new,
        agent=agent,
        action="decide",
        kind="decision",
        decision=result.decision,
        reason=reason,
        usage=result.usage,
        duration_ms=result.duration_ms,
    )
    _finish_agent_step(net, new, agent, contrib, action.id)
    return new


def copy_workspace(src: Path, dst: Path) -> None:
    """Copy a file or directory workspace from src to dst."""
    if src.is_dir():
        shutil.copytree(src, dst, symlinks=True)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _merge_text_bytes(base_bytes: bytes, variants: list[bytes], label: str) -> bytes:
    try:
        base_lines = base_bytes.decode("utf-8").splitlines(keepends=True)
        variant_lines_list = [v.decode("utf-8").splitlines(keepends=True) for v in variants]
    except UnicodeDecodeError as e:
        raise WorkspaceMergeError(f"merge conflict on binary file {label}") from e

    hunks: list[tuple[int, int, tuple[str, ...]]] = []
    for variant_lines in variant_lines_list:
        sm = difflib.SequenceMatcher(None, base_lines, variant_lines, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "equal":
                hunks.append((i1, i2, tuple(variant_lines[j1:j2])))

    # Deduplicate identical edits made by multiple branches, then sort by base span.
    unique_hunks = sorted(set(hunks), key=lambda h: (h[0], h[1]))

    merged: list[str] = []
    pos = 0
    prev_span: tuple[int, int] | None = None
    for i1, i2, rep in unique_hunks:
        if i1 < pos or (prev_span is not None and prev_span == (i1, i2) and i1 == i2):
            raise WorkspaceMergeError(
                f"merge conflict in {label}: overlapping edits from parallel branches"
            )
        merged.extend(base_lines[pos:i1])
        merged.extend(rep)
        pos = i2
        prev_span = (i1, i2)
    merged.extend(base_lines[pos:])
    return "".join(merged).encode("utf-8")


def _join_workspaces(base: Path, sources: list[Path], dst: Path) -> None:
    if len(sources) == 0:
        copy_workspace(base, dst)
        return
    if len(sources) == 1:
        copy_workspace(sources[0], dst)
        return

    if base.is_file():
        base_bytes = base.read_bytes()
        changed = [s.read_bytes() for s in sources if s.read_bytes() != base_bytes]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not changed:
            shutil.copy2(base, dst)
        elif len(set(changed)) == 1:
            dst.write_bytes(changed[0])
        else:
            dst.write_bytes(_merge_text_bytes(base_bytes, changed, label=base.name))
        return

    dst.mkdir(parents=True, exist_ok=True)
    base_files = {p.relative_to(base) for p in base.rglob("*") if p.is_file()}
    src_files_list = [{p.relative_to(s) for p in s.rglob("*") if p.is_file()} for s in sources]
    all_rels = sorted(base_files.union(*src_files_list))

    for rel in all_rels:
        base_bytes: bytes | None = (base / rel).read_bytes() if rel in base_files else None
        src_states = [
            (s / rel).read_bytes() if rel in files else None
            for s, files in zip(sources, src_files_list, strict=True)
        ]
        changes = [state for state in src_states if state != base_bytes]
        out_file = dst / rel
        if not changes:
            if base_bytes is not None:
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_bytes(base_bytes)
            continue
        if len(set(changes)) == 1:
            val = changes[0]
            if val is not None:
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_bytes(val)
            continue
        if None in changes:
            raise WorkspaceMergeError(
                f"merge conflict on {rel}: modified in one branch and deleted in another"
            )
        variant_bytes = [c for c in changes if c is not None]
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(_merge_text_bytes(base_bytes or b"", variant_bytes, label=str(rel)))


def materialize_workspace(action: Action) -> None:
    """Create or join a workspace copy (driver-side file ops)."""
    assert action.input is not None
    assert action.output is not None
    _join_workspaces(Path(action.input), [Path(s) for s in action.sources], Path(action.output))
