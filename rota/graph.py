"""The Network: a validated graph built from a RotaProject definition, plus
the direct driver loop (`Network.run`) that executes the engine's actions via
a harness.
"""

from __future__ import annotations

import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rota.engine import (
    Action,
    ActionResult,
    RunEnv,
    RunState,
    apply,
    copy_workspace,
    materialize_workspace,
    next_actions,
)
from rota.harnesses import create_harness
from rota.harnesses.base import (
    DecisionRequest,
    Harness,
    SessionPermissions,
    SessionRequest,
    common_parent,
)
from rota.models import Agent, ConfigError, RotaProject
from rota.trace import RunResult


class Network:
    """A validated agent network. The immutable, pure-data side of a run."""

    def __init__(self, config: RotaProject, source: Path | None = None):
        self.config = config
        self.source = source
        problems = _validate(config)
        if problems:
            raise ConfigError("network configuration is invalid", problems)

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

    def models(self) -> list[str]:
        return sorted({spec.model for spec in self.agents.values()})

    def inspect(self) -> str:
        lines = [f"{self.name}"]
        for name, spec in self.agents.items():
            attrs = f" [{'|'.join(spec.decision)}]" if spec.is_gate() else ""
            targets = [
                f"{link.agent} (when: {link.when})" if link.when is not None else link.agent
                for link in spec.to
            ]
            rhs = ", ".join(targets) if targets else "<sink>"
            lines.append(f"  {name}{attrs} -> {rhs}")
        return "\n".join(lines)

    def run(
        self,
        input: str | None = None,
        output: str | None = None,
        harness: Harness | str | None = None,
        prompts: str | None = None,
    ) -> RunResult:
        """Execute the network. Returns a RunResult - never raises mid-run.

        Every keyword overrides its rota.yaml counterpart; a key absent from
        both is a start-up error. `harness` accepts a Harness instance or a
        built-in name.
        """
        env = RunEnv.build(self, input=input, output=output, prompts=prompts)

        if harness is None or isinstance(harness, str):
            name = harness if harness is not None else self.config.harness
            if name is None:
                raise ConfigError(
                    "run cannot start: no harness "
                    "(declare `harness:` in rota.yaml, or pass harness=... to run())"
                )
            active_harness = create_harness(name)
            owned_harness = True
        else:
            active_harness = harness
            owned_harness = False

        location = str(common_parent([env.input, env.output]))

        def execute_action(action: Action) -> ActionResult:
            started = time.monotonic()
            try:
                if action.kind in ("materialize", "finalize"):
                    materialize_workspace(action)
                    result = ActionResult(action_id=action.id, kind=action.kind)
                elif action.kind == "session":
                    assert action.agent is not None
                    assert action.model is not None
                    assert action.prompt is not None
                    assert action.workspace is not None
                    write = [] if action.read_only else [action.workspace]
                    session = active_harness.run_session(
                        SessionRequest(
                            agent=action.agent,
                            model=action.model,
                            prompt=action.prompt,
                            permissions=SessionPermissions(
                                read=[env.input, action.workspace], write=write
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
                    assert action.agent is not None
                    assert action.model is not None
                    assert action.report is not None
                    decided = active_harness.decide(
                        DecisionRequest(
                            agent=action.agent,
                            model=action.model,
                            report=action.report,
                            vocabulary=action.vocabulary,
                            location=location,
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
                return failure
            result.duration_ms = (time.monotonic() - started) * 1000
            return result

        try:
            if validate_models := getattr(active_harness, "validate_models", None):
                validate_models(self.models(), location=location)

            state = RunState.begin(self, env)
            while actions := next_actions(self, state):
                if len(actions) == 1:
                    results = [execute_action(actions[0])]
                else:
                    with ThreadPoolExecutor(max_workers=len(actions)) as pool:
                        results = list(pool.map(execute_action, actions))
                for result in results:
                    state = apply(self, state, result)
                    if state.status == "failed":
                        break
                if state.status == "failed":
                    break

            if state.status == "failed" and not Path(env.output).exists():
                if state.last_workspace and Path(state.last_workspace).exists():
                    copy_workspace(Path(state.last_workspace), Path(env.output))
            return state.result()
        finally:
            shutil.rmtree(env.work_dir, ignore_errors=True)
            if owned_harness:
                if close := getattr(active_harness, "close", None):
                    close()


def _validate(config: RotaProject) -> list[str]:
    problems: list[str] = []

    for name in config.agents:
        if not name or any(c.isspace() for c in name):
            problems.append(f"agents.{name!r}: agent names must be non-empty without whitespace")

    for name, spec in config.agents.items():
        for i, link in enumerate(spec.from_):
            if link.agent not in config.agents:
                problems.append(f"agents.{name}.from[{i}]: unknown agent {link.agent!r}")

        for i, link in enumerate(spec.to):
            where = f"agents.{name}.to[{i}]"
            if link.agent not in config.agents:
                problems.append(f"{where}: unknown agent {link.agent!r}")
            if isinstance(link.when, str):
                if not spec.is_gate():
                    problems.append(
                        f"{where}: when: {link.when!r} references a decision value, but "
                        f"agent {name!r} declares no `decision:` list"
                    )
                elif link.when not in (spec.decision or []):
                    problems.append(
                        f"{where}: when: {link.when!r} is not one of agent "
                        f"{name!r}'s decision values {spec.decision}"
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
