"""Schema for rota.yaml: parsing and shape validation.

Topology validation (pairing, decision references) lives in graph.py;
this module only enforces what the file's shape alone can prove.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ConfigError(Exception):
    """Raised for configuration problems, with every problem listed."""

    def __init__(self, message: str, problems: list[str] | None = None):
        self.problems = problems or []
        text = message
        if self.problems:
            text = f"{message}:\n" + "\n".join(f"  - {p}" for p in self.problems)
        super().__init__(text)


class Condition(BaseModel):
    """A text predicate: exactly one of contains/equals/matches/not/all/any."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    contains: str | None = None
    equals: str | None = None
    matches: str | None = None
    not_: Condition | None = Field(default=None, alias="not")
    all: list[Condition] | None = None
    any: list[Condition] | None = None

    @field_validator("matches")
    @classmethod
    def _valid_regex(cls, v: str | None) -> str | None:
        import re

        if v is not None:
            try:
                re.compile(v)
            except re.error as e:
                raise ValueError(f"invalid regex: {e}") from e
        return v

    def check_exactly_one(self, where: str) -> list[str]:
        """Return a list of problems if this condition is not well-formed."""
        set_keys = [
            k
            for k in ("contains", "equals", "matches", "not_", "all", "any")
            if getattr(self, k) is not None
        ]
        if len(set_keys) != 1:
            return [
                f"{where}: exactly one of contains/equals/matches/not/all/any is required, "
                f"got {len(set_keys)}"
            ]
        return []

    def walk(self):
        yield self
        for child in (self.not_,):
            if child is not None:
                yield from child.walk()
        for group in (self.all, self.any):
            if group:
                for child in group:
                    yield from child.walk()


class Link(BaseModel):
    """One wiring entry: {agent: <name>, when: <optional condition>}."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    agent: str
    when: str | Condition | None = None


class Agent(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    model: str
    prompt: str
    decision: list[str] | None = None
    from_: list[Link] = Field(default_factory=list, alias="from")
    to: list[Link] = Field(default_factory=list)

    @field_validator("model", "prompt")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("must be a non-empty string")
        return v

    @field_validator("decision")
    @classmethod
    def _unique_decisions(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return v
        if not v:
            raise ValueError("must list at least one value when present")
        if len(set(v)) != len(v):
            raise ValueError(f"contains duplicate values: {v}")
        for value in v:
            if not value or not value.strip():
                raise ValueError("decision values must be non-empty")
        return v

    def is_gate(self) -> bool:
        return self.decision is not None


class RotaProject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    harness: str | None = None
    prompts: str | None = None
    input: str | None = None
    output: str | None = None
    agents: dict[str, Agent] = Field(default_factory=dict)

    @field_validator("agents")
    @classmethod
    def _non_empty(cls, v: dict[str, Agent]) -> dict[str, Agent]:
        if not v:
            raise ValueError("at least one agent is required")
        return v


def parse_config(data: dict | str | Path) -> RotaProject:
    """Parse raw YAML (dict, string, or path) into a RotaProject.

    Raises ConfigError with pydantic's located problems on shape errors.
    """
    import pydantic

    if isinstance(data, Path):
        data = data.read_text(encoding="utf-8")
    if isinstance(data, str):
        try:
            data = yaml.safe_load(data)
        except yaml.YAMLError as e:
            raise ConfigError(f"invalid YAML: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError("rota.yaml must be a mapping at the top level")
    try:
        return RotaProject.model_validate(data)
    except pydantic.ValidationError as e:
        problems = []
        for err in e.errors():
            loc = ".".join(str(x) for x in err["loc"]) or "<root>"
            problems.append(f"{loc}: {err['msg']}")
        raise ConfigError("rota.yaml is invalid", problems) from e
