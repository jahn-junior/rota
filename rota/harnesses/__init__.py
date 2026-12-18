"""The harness package: model access for rota runs.

Harnesses are built-ins, added by the maintainer as time permits - there is no
user registration mechanism. The scalar `harness:` key (and run()/CLI string)
resolves through the fixed mapping below; Python callers may also pass any
object implementing the Harness protocol directly via `run(harness=...)`,
which is how test suites and embedding pipelines stub model access.
"""

from rota.harnesses.base import (
    DecisionRequest,
    DecisionResult,
    Harness,
    HarnessError,
    SessionPermissions,
    SessionRequest,
    SessionResult,
)
from rota.harnesses.opencode import OpenCodeError, OpenCodeHarness
from rota.harnesses.openrouter import OpenRouterError, OpenRouterHarness
from rota.models import ConfigError

HARNESSES: dict[str, type[Harness]] = {
    "opencode": OpenCodeHarness,
    "openrouter": OpenRouterHarness,
}


def create_harness(name: str) -> Harness:
    try:
        return HARNESSES[name]()
    except KeyError:
        raise ConfigError(f"unknown harness {name!r}; available: {sorted(HARNESSES)}") from None


__all__ = [
    "HARNESSES",
    "Harness",
    "HarnessError",
    "OpenCodeError",
    "OpenCodeHarness",
    "OpenRouterError",
    "OpenRouterHarness",
    "create_harness",
    "DecisionRequest",
    "DecisionResult",
    "SessionPermissions",
    "SessionRequest",
    "SessionResult",
]
