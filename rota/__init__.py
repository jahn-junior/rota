"""rota: declarative networks of LLM agents over a guarded workspace.

A network is a rota.yaml file: agents with prompt files and models, wired
together with from/to links and decision gates. Agents run as tool-using
sessions inside strict guardrails - they read the input workspace, edit the
output workspace, and gates commit constrained valid/invalid verdicts on the
work. rota is domain-agnostic: nothing in the core knows or cares what the
workspaces contain.

Public surface:
  - rota.load(path_or_dict) -> Network
  - net.run(input=..., output=..., harness=..., prompts=..., max_steps=...) -> RunResult
  - The step protocol for durable drivers: RunState.begin / next_action / apply
  - Built-in harnesses (rota.harnesses.HARNESSES); Python callers may pass any
    Harness-protocol object directly via run(harness=...)
"""

from pathlib import Path

from rota.engine import Action, ActionResult, RunEnv, RunState, apply, next_action
from rota.graph import Network
from rota.harnesses import HARNESSES, Harness, create_harness
from rota.harnesses.base import (
    DecisionRequest,
    DecisionResult,
    SessionPermissions,
    SessionRequest,
    SessionResult,
)
from rota.harnesses.opencode import OpenCodeError, OpenCodeHarness
from rota.models import ConfigError, parse_config
from rota.trace import Contribution, RunErrorInfo, RunResult, StepRecord, Usage

__version__ = "0.1.0"


def load(path_or_dict) -> Network:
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
    "ConfigError",
    "Contribution",
    "DecisionRequest",
    "DecisionResult",
    "HARNESSES",
    "Harness",
    "Network",
    "OpenCodeError",
    "OpenCodeHarness",
    "RunEnv",
    "RunErrorInfo",
    "RunResult",
    "RunState",
    "SessionPermissions",
    "SessionRequest",
    "SessionResult",
    "StepRecord",
    "Usage",
    "apply",
    "create_harness",
    "load",
    "next_action",
]
