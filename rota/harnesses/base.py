"""The Harness boundary: the only place rota touches the world.

The engine describes actions; a harness executes the model-facing ones.
All model access goes through here - the engine never imports httpx.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel

from rota.trace import Usage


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
        """Fail fast (raise) if any model ref cannot be used. Default: accept all.

        `location` is the run's workspace directory, for harnesses whose model
        list is location-scoped."""
