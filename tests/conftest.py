"""Shared test fixtures: the scripted FakeHarness, a small doc-refine-shaped
network, and workspaces. FakeHarness lives here - the library ships no fake
harness; stub model access belongs to the test suite."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import rota
from rota.harnesses.base import (
    DecisionRequest,
    DecisionResult,
    Harness,
    SessionRequest,
    SessionResult,
)
from rota.trace import Usage

ScriptValue = str | dict[str, Any] | Callable[[Any], str | dict[str, Any]]


class FakeHarness(Harness):
    """Scripted harness.

    Script values per agent:
      - str:        the session response (and the gate's report)
      - dict:       {"text": ..., "decision": ..., "reason": ..., "usage": Usage(...)}
      - list:       successive entries, ONE PER ACTIVATION (a gate's session and
                    decide share the same entry), for scripting loop iterations
      - callable:   called with the request, returns str or dict
    Agents without a script get a default response; gates without a script pick
    the first declared vocabulary value (advance), so a bare fake run always
    terminates.
    """

    def __init__(self, script: dict[str, ScriptValue] | None = None):
        self.script = script or {}
        self._consumed: dict[str, int] = {}
        self._current: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.calls: list[SessionRequest | DecisionRequest] = []

    def _advance(self, agent: str, request: SessionRequest | DecisionRequest) -> dict[str, Any]:
        with self._lock:
            value = self.script.get(agent)
            if isinstance(value, list):
                index = self._consumed.get(agent, 0)
                if index >= len(value):
                    raise IndexError(
                        f"FakeHarness script for {agent!r} exhausted after {len(value)} entries"
                    )
                self._consumed[agent] = index + 1
                value = value[index]
        # Invoke user callables outside the lock so concurrency barrier tests never deadlock.
        if callable(value):
            value = value(request)
        if isinstance(value, str):
            return {"text": value}
        if isinstance(value, dict):
            return value
        return {}

    def _session_entry(self, request: SessionRequest) -> dict[str, Any]:
        entry = self._advance(request.agent, request)
        with self._lock:
            self._current[request.agent] = entry
        return entry

    def _decision_entry(self, request: DecisionRequest) -> dict[str, Any]:
        # A gate's decide belongs to the activation its session started.
        with self._lock:
            cached = self._current.pop(request.agent, None)
        return cached if cached is not None else self._advance(request.agent, request)

    def run_session(self, request: SessionRequest) -> SessionResult:
        with self._lock:
            self.calls.append(request.model_copy(deep=True))
        entry = self._session_entry(request)
        text = entry.get("text", f"[fake:{request.agent}] session complete")
        usage = entry.get("usage")
        return SessionResult(text=text, usage=usage if isinstance(usage, Usage) else None)

    def decide(self, request: DecisionRequest) -> DecisionResult:
        with self._lock:
            self.calls.append(request.model_copy(deep=True))
        entry = self._decision_entry(request)
        decision = entry.get("decision")
        if decision is None:
            decision = request.vocabulary[0]
        reason = entry.get("reason")
        usage = entry.get("usage")
        return DecisionResult(
            decision=str(decision),
            reason=reason,
            usage=usage if isinstance(usage, Usage) else None,
        )


@pytest.fixture
def fake_harness_name(monkeypatch):
    """Register the test fake under the 'fake' name for CLI-path tests that
    resolve harnesses by name. The library's mapping is a fixed built-in list;
    tests patch it locally."""
    monkeypatch.setitem(rota.harnesses.HARNESSES, "fake", FakeHarness)
    return "fake"


DOC_REFINE = {
    "name": "doc-refine",
    "agents": {
        "surveyor": {
            "model": "prov/alpha",
            "prompt": "surveyor.md",
            "to": [{"agent": "polisher"}],
        },
        "polisher": {
            "model": "prov/alpha",
            "prompt": "polisher.md",
            "from": [{"agent": "surveyor"}, {"agent": "reviewer"}],
            "to": [{"agent": "reviewer"}],
        },
        "reviewer": {
            "model": "prov/beta",
            "prompt": "reviewer.md",
            "decision": ["valid", "invalid"],
            "from": [{"agent": "polisher"}],
            "to": [
                {"agent": "polisher", "when": "invalid"},
                {"agent": "auditor", "when": "valid"},
            ],
        },
        "auditor": {
            "model": "prov/alpha",
            "prompt": "auditor.md",
            "from": [{"agent": "reviewer"}],
        },
    },
}

PROMPTS = {
    "surveyor.md": "Read the input workspace. Output a plan summary.\n",
    "polisher.md": "Edit pages in the output workspace according to the plan.\n",
    "reviewer.md": "Compare output against input. Output a review report.\n",
    "auditor.md": "Audit output against input. Output a report.\n",
}


@pytest.fixture
def net() -> rota.Network:
    return rota.load(DOC_REFINE)


@pytest.fixture
def workspace(tmp_path: Path):
    """Input body, prompts dir, and a not-yet-existing output path."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "page.md").write_text("# Page\n\nOriginal text.\n", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name, text in PROMPTS.items():
        (prompts / name).write_text(text, encoding="utf-8")
    return tmp_path
