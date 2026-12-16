"""The Harness boundary: the only place rota touches the world.

The engine describes actions; a harness executes the model-facing ones.
All model access goes through here - the engine never imports httpx.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel

from rota.trace import Usage


class HarnessError(RuntimeError):
    """Base error raised by harness implementations."""


class SessionPermissions(BaseModel):
    """Guardrails for one session: readable roots and (for gates: empty) writable roots."""

    read: list[str]
    write: list[str]


class SessionRequest(BaseModel):
    agent: str
    model: str
    prompt: str
    permissions: SessionPermissions
    read_only: bool = False


class SessionResult(BaseModel):
    text: str
    usage: Usage | None = None


class DecisionRequest(BaseModel):
    agent: str
    model: str
    report: str
    vocabulary: list[str]


class DecisionResult(BaseModel):
    decision: str
    reason: str | None = None
    usage: Usage | None = None


class Harness(ABC):
    """Executes model-facing actions. Implement run_session and decide."""

    @abstractmethod
    def run_session(self, request: SessionRequest) -> SessionResult:
        """Run one tool-using agent session inside its guardrails; return its final text."""

    @abstractmethod
    def decide(self, request: DecisionRequest) -> DecisionResult:
        """Ask the constrained decision question; return a value from the vocabulary."""

    def validate_models(self, models: list[str], location: str | None = None) -> None:  # noqa: B027
        """Fail fast if any model ref cannot be used. Default: accept all."""

    def close(self) -> None:  # noqa: B027
        """Release any held resources (e.g. HTTP clients). Default: no-op."""


def common_parent(paths: list[str]) -> Path:
    """Common workspace directory enclosing all given input/output paths."""
    resolved = []
    for raw in paths:
        p = Path(raw).resolve()
        if p.is_file() or (not p.exists() and p.suffix):
            p = p.parent
        resolved.append(p)
    return Path(os.path.commonpath(resolved))
