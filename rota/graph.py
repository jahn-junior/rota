"""The Network: a validated graph built from a RotaProject definition, plus
the direct driver loop (`Network.run`) that executes the engine's actions via
a harness.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from rota.engine import (
    ActionResult,
    RunEnv,
    RunState,
    apply,
    materialize_workspace,
    next_action,
)
from rota.harnesses import create_harness
from rota.harnesses.base import (
    DecisionRequest,
    Harness,
    SessionPermissions,
    SessionRequest,
    common_parent,
)
from rota.models import Agent, Condition, ConfigError, Link, RotaProject, parse_config
from rota.trace import RunResult

_AGENT_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class Network:
    """A validated agent network. The immutable, pure-data side of a run."""

    def __init__(self, config: RotaProject, source: Path | None = None):
        self.config = config
        self.source = source
        problems = _validate(config)
        if problems:
            raise ConfigError("network configuration is invalid", problems)

    @classmethod
    def from_dict(cls, data: dict) -> Network:
        return cls(parse_config(data))

    @classmethod
    def from_yaml(cls, data: str) -> Network:
        return cls(parse_config(data))

    @property
    def name(self) -> str:
        if self.config.name:
            return self.config.name
        if self.source is not None:
            return self.source.stem or "network"
        return "network"

    @property
    def agents(self) -> dict[str, Agent]:
        return self.config.agents

    def agent(self, name: str) -> Agent:
        return self.config.agents[name]

    def entry_agents(self) -> list[str]:
        return [n for n, spec in self.agents.items() if not spec.from_]

    def definition_order(self, name: str) -> int:
        return list(self.agents).index(name)

    def models(self) -> list[str]:
        return sorted({spec.model for spec in self.agents.values()})

    def inspect(self) -> str:
        lines = [f"{self.name}"]
        for name, spec in self.agents.items():
            attrs = f" [{'|'.join(spec.decision)}]" if spec.decision is not None else ""
            targets = []
            for link in spec.to:
                when = f" ({_when_str(link)})" if link.when is not None else ""
                targets.append(f"{link.agent}{when}")
            rhs = ", ".join(targets) if targets else "<sink>"
            lines.append(f"  {name}{attrs} -> {rhs}")
        return "\n".join(lines)

    def run(
        self,
        input: str | None = None,
        output: str | None = None,
        harness: Harness | str | None = None,
        prompts: str | None = None,
        max_steps: int | None = None,
    ) -> RunResult:
        """Execute the network. Returns a RunResult - never raises mid-run.

        Every keyword overrides its rota.yaml counterpart; a key absent from
        both is a start-up error. `harness` accepts a Harness instance or a
        built-in name.
        """
        env = RunEnv.build(self, input=input, output=output, prompts=prompts)

        owned_harness = not isinstance(harness, Harness)
        if isinstance(harness, str):
            active_harness = create_harness(harness)
        elif harness is None:
            configured = self.config.harness
            if configured is None:
                raise ConfigError(
                    "run cannot start: no harness "
                    "(declare `harness:` in rota.yaml, or pass harness=... to run())"
                )
            active_harness = create_harness(configured)
        else:
            active_harness = harness

        try:
            active_harness.validate_models(
                self.models(), location=str(common_parent([env.input, env.output]))
            )

            state = RunState.begin(self, env, max_steps=max_steps)
            while (action := next_action(self, state)) is not None:
                started = time.monotonic()
                try:
                    if action.kind == "materialize":
                        materialize_workspace(action)
                        result = ActionResult(action_id=action.id, kind="materialize")
                    elif action.kind == "session":
                        write = [] if action.read_only else [env.output]
                        session = active_harness.run_session(
                            SessionRequest(
                                agent=action.agent,
                                model=action.model,
                                prompt=action.prompt,
                                permissions=SessionPermissions(
                                    read=[env.input, env.output], write=write
                                ),
                                read_only=action.read_only,
                            )
                        )
                        result = ActionResult(
                            action_id=action.id,
                            kind="session",
                            text=session.text,
                            usage=session.usage,
                        )
                    else:
                        decided = active_harness.decide(
                            DecisionRequest(
                                agent=action.agent,
                                model=action.model,
                                report=action.report,
                                vocabulary=action.vocabulary,
                            )
                        )
                        result = ActionResult(
                            action_id=action.id,
                            kind="decision",
                            decision=decided.decision,
                            reason=decided.reason,
                            usage=decided.usage,
                        )
                except Exception as e:  # noqa: BLE001 - failures become statuses
                    failure = ActionResult.failure(action.id, f"{type(e).__name__}: {e}")
                    failure.duration_ms = (time.monotonic() - started) * 1000
                    state = apply(self, state, failure)
                    break
                result.duration_ms = (time.monotonic() - started) * 1000
                state = apply(self, state, result)
            return state.result()
        finally:
            if owned_harness:
                active_harness.close()


def _cond_str(cond: Condition) -> str:
    for key in ("contains", "equals", "matches"):
        val = getattr(cond, key, None)
        if val is not None:
            return f"{key}={val!r}"
    if cond.not_ is not None:
        return f"not({_cond_str(cond.not_)})"
    if cond.all is not None:
        return "all(" + ", ".join(_cond_str(c) for c in cond.all) + ")"
    if cond.any is not None:
        return "any(" + ", ".join(_cond_str(c) for c in cond.any) + ")"
    return ""


def _when_str(link: Link) -> str:
    if isinstance(link.when, str):
        return f"when: {link.when}"
    assert link.when is not None
    return "when: " + _cond_str(link.when)


def _validate(config: RotaProject) -> list[str]:
    problems: list[str] = []

    for name in config.agents:
        if not _AGENT_NAME_RE.match(name):
            problems.append(
                f"agents.{name}: agent names must be identifiers "
                f"(letters, digits, underscore; no leading digit) because they are "
                f"used as template context keys"
            )

    for name, spec in config.agents.items():
        for field_name, links in (("from", spec.from_), ("to", spec.to)):
            for i, link in enumerate(links):
                where = f"agents.{name}.{field_name}[{i}]"
                if link.agent not in config.agents:
                    problems.append(f"{where}: unknown agent {link.agent!r}")
                if isinstance(link.when, str):
                    sender = name if field_name == "to" else link.agent
                    sender_spec = config.agents.get(sender)
                    if sender_spec is None:
                        continue
                    if sender_spec.decision is None:
                        problems.append(
                            f"{where}: when: {link.when!r} references a decision value, but "
                            f"agent {sender!r} declares no `decision:` list"
                        )
                    elif link.when not in sender_spec.decision:
                        problems.append(
                            f"{where}: when: {link.when!r} is not one of agent "
                            f"{sender!r}'s decision values {sender_spec.decision}"
                        )

    # Pairing: both directions, by agent name.
    for name, spec in config.agents.items():
        for link in spec.to:
            target = config.agents.get(link.agent)
            if target is None:
                continue
            if not any(fl.agent == name for fl in target.from_):
                problems.append(
                    f"agents.{name}.to: agent {link.agent!r} does not declare "
                    f"`from: agent: {name!r}` (wiring must be mirrored)"
                )
        for link in spec.from_:
            source = config.agents.get(link.agent)
            if source is None:
                continue
            if not any(tl.agent == name for tl in source.to):
                problems.append(
                    f"agents.{name}.from: agent {link.agent!r} does not declare "
                    f"`to: agent: {name!r}` (wiring must be mirrored)"
                )

    if not any(not spec.from_ for spec in config.agents.values()):
        problems.append(
            "agents: the network has no entry agent "
            "(every agent declares `from`, so nothing can start the run)"
        )

    return problems
