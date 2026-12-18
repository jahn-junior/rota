"""rota: declarative networks of LLM agents over a guarded workspace.

A network is a rota.yaml file: agents with prompt files and models, wired
together with from/to links and decision gates. Agents run as tool-using
sessions inside strict guardrails - they read the input workspace, edit the
output workspace, and gates commit constrained valid/invalid verdicts on the
work. rota is domain-agnostic: nothing in the core knows or cares what the
workspaces contain.

Public surface:
  - rota.load(path_or_dict) -> Network
  - net.run(input=..., output=..., harness=..., prompts=...) -> RunResult
  - The step protocol for durable drivers: RunState.begin / next_action / apply
  - Built-in harnesses (rota.harnesses.HARNESSES); Python callers may pass any
    Harness instance directly via run(harness=...)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rota.engine import (
    Action,
    ActionResult,
    RunEnv,
    RunState,
    WorkspaceMergeError,
    apply,
    next_action,
    next_actions,
)
from rota.graph import Network
from rota.harnesses import (
    HARNESSES,
    DecisionRequest,
    DecisionResult,
    Harness,
    HarnessError,
    OpenCodeError,
    OpenCodeHarness,
    OpenRouterError,
    OpenRouterHarness,
    SessionPermissions,
    SessionRequest,
    SessionResult,
    create_harness,
)
from rota.models import Agent, ConfigError, RotaProject, parse_config
from rota.trace import Contribution, RunErrorInfo, RunResult, StepRecord, Usage

__version__ = "0.1.0"


def load(path_or_dict: str | Path | dict[str, Any]) -> Network:
    """Load and validate a network from a rota.yaml path or an already-parsed dict.

    Topology problems raise ConfigError here; environment problems (missing
    prompt files, paths, harness) raise at run start.
    """
    if isinstance(path_or_dict, dict):
        return Network(parse_config(path_or_dict))
    path = Path(path_or_dict)
    if not path.is_file():
        raise ConfigError(f"rota.yaml not found: {path}")
    return Network(parse_config(path), source=path)


__all__ = [
    "Action",
    "ActionResult",
    "Agent",
    "ConfigError",
    "Contribution",
    "DecisionRequest",
    "DecisionResult",
    "HARNESSES",
    "Harness",
    "HarnessError",
    "Network",
    "OpenCodeError",
    "OpenCodeHarness",
    "OpenRouterError",
    "OpenRouterHarness",
    "RotaProject",
    "RunEnv",
    "RunErrorInfo",
    "RunResult",
    "RunState",
    "SessionPermissions",
    "SessionRequest",
    "SessionResult",
    "StepRecord",
    "Usage",
    "WorkspaceMergeError",
    "apply",
    "create_harness",
    "load",
    "next_action",
    "next_actions",
]
