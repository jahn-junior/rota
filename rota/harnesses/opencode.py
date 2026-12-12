"""OpenCodeHarness: drives the local OpenCode background service over HTTP.

Route shapes are pinned from the service's own OpenAPI document (verified
during planning; see the design doc). All of OpenCode is contained here: a
route change is a one-file fix, and every route used is marked experimental
upstream.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import httpx

from rota.harnesses.base import (
    DecisionRequest,
    DecisionResult,
    Harness,
    SessionRequest,
    SessionResult,
)
from rota.models import ConfigError
from rota.trace import Usage

DEFAULT_URL = "http://127.0.0.1:13420"
AUTH_USER = "opencode"


class OpenCodeError(RuntimeError):
    pass


class _Retryable(Exception):
    """5xx or transport failure - worth another attempt."""


def discover_url(explicit: str | None = None) -> str:
    """Explicit URL -> `opencode service status` -> default port."""
    if explicit:
        return explicit
    try:
        out = subprocess.run(
            ["opencode", "service", "status"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        url = out.stdout.strip().splitlines()[0].strip()
        if url.startswith("http://") or url.startswith("https://"):
            return url
    except Exception:
        pass
    return DEFAULT_URL


def discover_password(explicit: str | None = None) -> str | None:
    """Explicit password -> $OPENCODE_SERVICE_PASSWORD -> the service
    registration file (~/.config/opencode/service-prod.json)."""
    if explicit:
        return explicit
    env = os.environ.get("OPENCODE_SERVICE_PASSWORD")
    if env:
        return env
    for candidate in (
        Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
        / "opencode"
        / "service-prod.json",
        Path.home() / ".config" / "opencode" / "service-prod.json",
    ):
        try:
            if candidate.is_file():
                data = json.loads(candidate.read_text(encoding="utf-8"))
                password = data.get("password")
                if password:
                    return str(password)
        except Exception:
            continue
    return None


def parse_model_ref(ref: str) -> dict:
    """'providerID/modelID' (optional '#variant') -> OpenCode Model.Ref.

    Model IDs may themselves contain slashes (e.g. 'openrouter/z-ai/glm-5.3'
    is provider 'openrouter', id 'z-ai/glm-5.3'), so the FIRST slash is the
    provider boundary.
    """
    variant = None
    if "#" in ref:
        ref, variant = ref.split("#", 1)
    if "/" not in ref:
        raise ConfigError(
            f"invalid model ref {ref!r}: expected 'providerID/modelID' "
            "(e.g. 'openrouter/z-ai/glm-5.3')"
        )
    provider_id, model_id = ref.split("/", 1)
    model: dict = {"providerID": provider_id, "id": model_id}
    if variant:
        model["variant"] = variant
    return model


def _common_parent(paths: list[str]) -> Path:
    resolved = []
    for raw in paths:
        p = Path(raw)
        p = p.parent if p.suffix or not p.is_dir() else p
        resolved.append(p.resolve())
    return Path(os.path.commonpath(resolved))


class OpenCodeHarness(Harness):
    """Runs agents as OpenCode sessions inside rota's guardrails, and commits
    gate verdicts through the constrained decisions route.

    Local services require the service password: pass `password=`, set
    $OPENCODE_SERVICE_PASSWORD, or let rota read OpenCode's own registration
    file (~/.config/opencode/service-prod.json).
    """

    def __init__(
        self,
        url: str | None = None,
        password: str | None = None,
        retries: int = 2,
        timeout: float = 600.0,
    ):
        self._url = url
        self._password = discover_password(password)
        self.retries = retries
        self.timeout = timeout
        self._client: httpx.Client | None = None

    # -- plumbing ---------------------------------------------------------

    def _base_url(self) -> str:
        if self._url is None:
            self._url = discover_url(None)
        return self._url

    def _client_auth(self):
        return (AUTH_USER, self._password) if self._password is not None else None

    def _new_client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self._base_url(),
            auth=self._client_auth(),
            timeout=httpx.Timeout(10.0, read=self.timeout, write=60.0, pool=10.0),
        )

    def _request(
        self, method: str, path: str, *, retries: int | None = None, **kwargs
    ) -> httpx.Response:
        if self._client is None:
            self._client = self._new_client()
        budget = self.retries if retries is None else retries
        if "timeout" in kwargs:
            client = httpx.Client(
                base_url=self._base_url(),
                auth=self._client_auth(),
                timeout=kwargs.pop("timeout"),
            )
        else:
            client = self._client
        attempt = 0
        while True:
            try:
                response = client.request(method, path, **kwargs)
                if response.status_code >= 500:
                    raise _Retryable(f"{method} {path} -> {response.status_code}")
                if response.status_code == 401:
                    raise OpenCodeError(
                        f"{method} {path} -> 401: the service requires a password "
                        "(pass password=, set $OPENCODE_SERVICE_PASSWORD, or make "
                        "~/.config/opencode/service-prod.json readable)"
                    )
                if response.status_code >= 400:
                    raise OpenCodeError(
                        f"{method} {path} -> {response.status_code}: {response.text[:300]}"
                    )
                return response
            except httpx.TransportError as e:
                retryable: Exception = e
            except _Retryable as e:
                retryable = e
            if attempt >= budget:
                raise OpenCodeError(
                    f"{method} {path} failed after {attempt + 1} attempt(s): {retryable}"
                ) from retryable
            time.sleep(0.5 * (2**attempt))
            attempt += 1

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    # -- guardrails --------------------------------------------------------

    @staticmethod
    def _permission_rules(request: SessionRequest, location: str) -> tuple[list[dict], list[dict]]:
        """Ordered rules; the last matching rule wins, so broad denies come last.

        Producers: read input+output, edit output only. Gates: read only.
        read_only is authoritative - a gate never gets an edit-allow rule.

        OpenCode matches INTERNAL resources (inside the session location)
        location-relative and external ones canonically absolute, so allow
        patterns are computed relative to the location (roots outside it fall
        back to absolute patterns). Returns (rules, scopes) where scopes are
        the relative+absolute prefixes the headless permission responder may
        grant per action.
        """
        read = [str(Path(r).resolve()) for r in request.permissions.read]
        write = (
            [] if request.read_only else [str(Path(r).resolve()) for r in request.permissions.write]
        )
        loc = str(Path(location).resolve())

        def scopes_for(roots: list[str]) -> list[tuple[str, str]]:
            scopes = []
            for root in roots:
                if root == loc:
                    rel = ""
                else:
                    try:
                        rel = str(Path(root).relative_to(loc))
                    except ValueError:
                        rel = ""
                scopes.append((rel, root))
            return scopes

        read_scopes = scopes_for(read)
        write_scopes = scopes_for(write)

        # Workspace-shaped allows first, then a terminal deny-all: the last
        # matching rule wins, so every action not explicitly granted above
        # (shell, automations, session management, MCP, code mode, ...) is
        # DENIED - never an ask (nothing to hang on), and never the default
        # policy's allow-everything.
        rules: list[dict] = []
        for rel, _abs_root in read_scopes:
            prefix = f"{rel}/*" if rel else "*"
            rules.append({"action": "read", "resource": prefix, "effect": "allow"})
            rules.append({"action": "glob", "resource": prefix, "effect": "allow"})
        for rel, _abs_root in write_scopes:
            prefix = f"{rel}/*" if rel else "*"
            rules.append({"action": "edit", "resource": prefix, "effect": "allow"})
        rules.append({"action": "*", "resource": "*", "effect": "deny"})

        scopes = {
            "read": read_scopes,
            "glob": read_scopes,
            "edit": write_scopes,
        }
        return rules, scopes

    @staticmethod
    def _resource_in_scope(resource: str, scopes: list[tuple[str, str]]) -> bool:
        """A request resource is grantable when it sits under one of the
        allowed prefixes - location-relative or absolute."""
        for rel, abs_root in scopes:
            if rel and (resource == rel or resource.startswith(rel + "/")):
                return True
            if abs_root and (resource == abs_root or resource.startswith(abs_root + "/")):
                return True
        return False

    def _pending_permissions(self, session_id: str) -> list[dict]:
        return self._request("GET", f"/api/session/{session_id}/permission").json().get("data", [])

    def _respond_to_permissions(self, session_id: str, scopes: dict) -> None:
        """Headless permission answering: grant exactly what the guardrails
        already allow, reject everything else with a reason. Without this, a
        session that asks anything would hang forever - nothing else replies."""
        for pending in self._pending_permissions(session_id):
            action = pending.get("action", "")
            resources = pending.get("resources", [])
            allowed_scopes = scopes.get(action)
            grantable = (
                allowed_scopes is not None
                and resources
                and all(self._resource_in_scope(r, allowed_scopes) for r in resources)
            )
            if grantable:
                decision, message = "once", None
            else:
                decision = "reject"
                message = (
                    f"rota guardrail: agent may only read the input and output "
                    f"workspaces and edit the output workspace; "
                    f"{action} {resources} is outside its permissions"
                )
            self._request(
                "POST",
                f"/api/session/{session_id}/permission/{pending['id']}/reply",
                json={"decision": decision, "message": message},
            )

    def _wait_step(self, session_id: str, seconds: float) -> bool:
        """One bounded wait call: True when the session is idle, False when
        the wait itself timed out (still busy). Timeouts are not retried."""
        try:
            self._request(
                "POST",
                f"/api/experimental/session/{session_id}/wait",
                timeout=httpx.Timeout(10.0, read=seconds, write=10.0, pool=10.0),
                retries=0,
            )
            return True
        except OpenCodeError as e:
            if "timed out" in str(e):
                return False
            raise

    def _run_to_completion(self, session_id: str, scopes: dict) -> None:
        """Wait until the session is idle, answering permission asks on the
        way. Bounded by the harness timeout instead of hanging forever.

        The wait step is a SHORT poll (2s): a paused session blocks until its
        permission ask is answered, so a long step would add its full length
        to every ask. Polling keeps ask/answer latency to ~2s."""
        deadline = time.monotonic() + self.timeout
        while True:
            self._respond_to_permissions(session_id, scopes)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                pending = self._pending_permissions(session_id)
                detail = ""
                if pending:
                    asks = ", ".join(f"{p.get('action')} {p.get('resources')}" for p in pending[:5])
                    detail = f"; pending permission requests: {asks}"
                raise OpenCodeError(
                    f"session {session_id} did not finish within {self.timeout}s{detail}"
                )
            step = self._wait_step(session_id, min(2.0, max(0.2, remaining)))
            if step and not self._pending_permissions(session_id):
                break

    # -- Harness API -------------------------------------------------------

    def run_session(self, request: SessionRequest) -> SessionResult:
        roots = request.permissions.read + request.permissions.write
        location = str(_common_parent(roots))

        rules, scopes = self._permission_rules(request, location)
        body = {
            "title": f"rota: {request.agent}",
            "model": parse_model_ref(request.model),
            "location": {"directory": location},
            "permissions": rules,
        }
        created = self._request("POST", "/api/session", json=body).json()["data"]
        session_id = created["id"]

        try:
            self._request(
                "POST",
                f"/api/session/{session_id}/prompt",
                json={"text": request.prompt},
            )
            self._run_to_completion(session_id, scopes)

            messages = self._request("GET", f"/api/session/{session_id}/message").json()["data"]
            text = _final_assistant_text(messages)

            info = self._request("GET", f"/api/session/{session_id}").json()["data"]
            usage = _usage_from_session(info)
        except Exception as e:
            # Failure forensics: keep the session on the service for inspection
            # (deleting it here would destroy the only transcript) and attach
            # a digest of its recent activity to the error.
            digest = self._session_digest(session_id)
            suffix = f"; session {session_id} kept for inspection"
            if digest:
                suffix += f". Recent activity: {digest}"
            raise OpenCodeError(f"{e}{suffix}") from e

        try:
            self._request("DELETE", f"/api/session/{session_id}")
        except OpenCodeError:
            pass  # cleanup must never mask a successful result
        return SessionResult(text=text, usage=usage)

    def _session_digest(self, session_id: str) -> str:
        """A compact digest of a session's recent messages, for failure errors.
        Must never raise: forensics cannot be allowed to mask the failure."""
        try:
            messages = (
                self._request("GET", f"/api/session/{session_id}/message").json().get("data", [])
            )
        except Exception:
            return ""
        parts = []
        for message in messages[-5:]:
            kind = message.get("type")
            if kind == "assistant":
                content = message.get("content", [])
                bits = []
                for part in content[-4:]:
                    if part.get("type") == "text":
                        bits.append("text:" + (part.get("text") or "")[:80].replace("\n", " "))
                    elif part.get("type") == "tool":
                        bits.append(f"tool:{part.get('name', '?')}")
                parts.append("assistant[" + ", ".join(bits) + "]")
            elif kind == "user":
                parts.append("user:" + (message.get("text") or "")[:80].replace("\n", " "))
        return "; ".join(parts)

    def decide(self, request: DecisionRequest) -> DecisionResult:
        """Commit a gate's verdict.

        Preferred transport: the constrained decisions route (choice question,
        answer guaranteed in-vocabulary by the server). Many deployments have
        only chat models, which that route rejects; the fallback is a one-shot
        generation whose answer is validated against the vocabulary here,
        fail-closed. Either way the engine receives a value from the declared
        vocabulary or the run fails - gate prompts never carry verdict
        instructions.
        """
        try:
            return self._decide_via_decisions_route(request)
        except OpenCodeError as e:
            if "not a decision model" not in str(e):
                raise
            return self._decide_via_text(request)

    def _decide_via_decisions_route(self, request: DecisionRequest) -> DecisionResult:
        payload = {
            "model": parse_model_ref(request.model),
            "input": [{"type": "text", "text": request.report}],
            "questions": [
                {
                    "type": "choice",
                    "name": "verdict",
                    "instructions": (
                        f"You are the decision gate for agent {request.agent!r}. "
                        f"Based on the review report, choose exactly one verdict."
                    ),
                    "choices": [{"value": value} for value in request.vocabulary],
                }
            ],
        }
        data = self._request("POST", "/api/experimental/generate/decisions", json=payload).json()[
            "data"
        ]

        usage = None
        cost = data.get("cost")
        tokens = data.get("tokens") or {}
        if cost is not None or tokens:
            usage = Usage(
                input_tokens=int(tokens.get("input", 0) or 0),
                output_tokens=int(tokens.get("output", 0) or 0),
                cost_usd=cost,
            )

        for answer in data.get("answers", []):
            if answer.get("name") != "verdict":
                continue
            if answer.get("type") == "error":
                raise OpenCodeError(
                    f"decision for {request.agent!r} came back with an error: "
                    f"{answer.get('reason')}"
                )
            choice = answer.get("choice")
            return DecisionResult(decision=str(choice), reason=None, usage=usage)
        raise OpenCodeError(f"no verdict answer returned for agent {request.agent!r}")

    def _decide_via_text(self, request: DecisionRequest) -> DecisionResult:
        vocab = ", ".join(request.vocabulary)
        prompt = (
            f"You are the decision gate for agent {request.agent!r}. "
            f"Based on the review report, answer with exactly one of: {vocab}. "
            f"Output only that single word and nothing else.\n\n"
            f"Review report:\n{request.report}"
        )
        data = self._request(
            "POST",
            "/api/experimental/generate/text",
            json={"model": parse_model_ref(request.model), "prompt": prompt},
        ).json()["data"]
        raw = (data.get("text") or "").strip()
        for value in request.vocabulary:
            if raw.casefold() == value.casefold():
                return DecisionResult(decision=value, reason=None)
        raise OpenCodeError(
            f"decision for agent {request.agent!r} came back as {raw!r}, which is not "
            f"in the declared vocabulary {request.vocabulary}"
        )

    def validate_models(self, models: list[str], location: str | None = None) -> None:
        if self._client is None:
            self._client = self._new_client()
        params = {"location[directory]": location} if location else None
        data = []
        # Cold locations resolve lazily: the first GET can return an empty
        # model list while the service builds the location; it populates on
        # subsequent calls. Poll briefly rather than fail on a cold start.
        for _ in range(6):
            data = self._request("GET", "/api/model", params=params).json()["data"] or []
            if data or not location:
                break
            time.sleep(0.5)
        known = {}
        for m in data:
            known[(m.get("providerID"), m.get("id"))] = m
            known.setdefault((m.get("providerID"), m.get("modelID")), m)

        problems = []
        for ref in models:
            model = parse_model_ref(ref)
            info = known.get((model["providerID"], model["id"]))
            if info is None:
                problems.append(f"unknown model {ref!r}")
            elif not info.get("enabled", False):
                problems.append(f"model {ref!r} is not enabled")
        if problems:
            enabled = sorted(
                f"{m.get('providerID')}/{m.get('id')}" for m in data if m.get("enabled", False)
            )
            preview = ", ".join(enabled[:25]) + (" ..." if len(enabled) > 25 else "")
            raise ConfigError(
                "model validation failed:\n"
                + "\n".join(f"  - {p}" for p in problems)
                + f"\n  enabled models include: {preview}"
            )


def _final_assistant_text(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("type") != "assistant":
            continue
        parts = [
            part.get("text", "")
            for part in message.get("content", [])
            if part.get("type") == "text"
        ]
        text = "".join(parts).strip()
        if message.get("finish") == "error" or message.get("error"):
            raise OpenCodeError(f"session ended with an error: {message.get('error')}")
        if text:
            return text
    raise OpenCodeError("session produced no assistant response")


def _usage_from_session(info: dict) -> Usage:
    tokens = info.get("tokens") or {}
    return Usage(
        input_tokens=int(tokens.get("input", 0) or 0),
        output_tokens=int(tokens.get("output", 0) or 0),
        reasoning_tokens=int(tokens.get("reasoning", 0) or 0),
        cost_usd=info.get("cost"),
    )
