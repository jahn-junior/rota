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
import threading
import time
from pathlib import Path

import httpx

from rota.harnesses.base import (
    DecisionRequest,
    DecisionResult,
    Harness,
    HarnessError,
    SessionRequest,
    SessionResult,
    common_parent,
)
from rota.models import ConfigError
from rota.trace import Usage

DEFAULT_URL = "http://127.0.0.1:13420"
AUTH_USER = "opencode"


class OpenCodeError(HarnessError):
    def __init__(
        self,
        message: str,
        *,
        tag: str | None = None,
        capability: str | None = None,
    ):
        super().__init__(message)
        self.tag = tag
        self.capability = capability


def _parse_error_info(response: httpx.Response) -> tuple[str | None, str | None]:
    """Extract OpenCode structured error `_tag` and `capability` from a JSON error body."""
    try:
        data = response.json()
    except Exception:
        return None, None
    if not isinstance(data, dict):
        return None, None
    tag = data.get("_tag")
    cap = data.get("capability")
    return (
        str(tag) if tag is not None else None,
        str(cap) if cap is not None else None,
    )


class _Retryable(Exception):
    """5xx or transport failure - worth another attempt."""


def discover_url(explicit: str | None = None) -> str:
    """Explicit URL -> $OPENCODE_SERVICE_URL -> $OPENCODE_URL ->
    `opencode service status` -> default port."""
    if explicit:
        return explicit
    for var in ("OPENCODE_SERVICE_URL", "OPENCODE_URL"):
        env = os.environ.get(var)
        if env:
            return env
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
    """Explicit password -> $OPENCODE_SERVICE_PASSWORD -> $OPENCODE_PASSWORD ->
    ~/.config/opencode/service-prod.json."""
    if explicit:
        return explicit
    for var in ("OPENCODE_SERVICE_PASSWORD", "OPENCODE_PASSWORD"):
        env = os.environ.get(var)
        if env:
            return env
    xdg = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    candidates = dict.fromkeys(
        [
            xdg / "opencode" / "service-prod.json",
            Path.home() / ".config" / "opencode" / "service-prod.json",
        ]
    )
    for candidate in candidates:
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
    """'providerID/modelID' (optional '#variant') -> OpenCode Model.Ref."""
    variant = None
    if "#" in ref:
        ref, variant = ref.split("#", 1)
    if "/" not in ref:
        raise ConfigError(
            f"invalid model ref {ref!r}: expected 'providerID/modelID' "
            "(e.g. 'openrouter/z-ai/glm-5.3')"
        )
    provider_id, model_id = ref.split("/", 1)
    if not provider_id or not model_id or (variant is not None and not variant):
        raise ConfigError(f"invalid model ref {ref!r}: expected non-empty 'providerID/modelID'")
    model: dict = {"providerID": provider_id, "id": model_id}
    if variant:
        model["variant"] = variant
    return model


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
        self._lock = threading.RLock()
        self._decision_unsupported_models: set[tuple[str, str]] = set()

    # -- plumbing ---------------------------------------------------------

    def _base_url(self) -> str:
        with self._lock:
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
        with self._lock:
            if self._client is None:
                self._client = self._new_client()
            client = self._client
        budget = self.retries if retries is None else retries
        attempt = 0
        while True:
            try:
                response = client.request(method, path, **kwargs)
                if response.status_code >= 500:
                    raise _Retryable(f"{method} {path} -> {response.status_code}")
                if response.status_code == 401:
                    tag, cap = _parse_error_info(response)
                    raise OpenCodeError(
                        f"{method} {path} -> 401: the service requires a password "
                        "(pass password=, set $OPENCODE_SERVICE_PASSWORD, or make "
                        "~/.config/opencode/service-prod.json readable)",
                        tag=tag,
                        capability=cap,
                    )
                if response.status_code >= 400:
                    tag, cap = _parse_error_info(response)
                    raise OpenCodeError(
                        f"{method} {path} -> {response.status_code}: {response.text[:300]}",
                        tag=tag,
                        capability=cap,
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
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    def __enter__(self) -> OpenCodeHarness:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    # -- guardrails --------------------------------------------------------

    @staticmethod
    def _permission_rules(
        request: SessionRequest, location: str
    ) -> tuple[list[dict], dict[str, list[tuple[str | None, str]]]]:
        """Build ordered permission rules (last match wins) and allowed scopes.

        Rules begin with a catch-all deny floor, followed by workspace-shaped
        allows: producers read input+output and edit output only; gates are
        read-only. Internal resources match location-relative; a single file
        uses its exact relative path, while a directory uses `<rel>/*`. Unlisted
        actions fall through to the initial deny floor instead of asking or
        silently allowing.
        """
        read = [str(Path(r).resolve()) for r in request.permissions.read]
        write = (
            [] if request.read_only else [str(Path(r).resolve()) for r in request.permissions.write]
        )
        loc = str(Path(location).resolve())

        def scopes_for(roots: list[str]) -> list[tuple[str | None, str]]:
            scopes: list[tuple[str | None, str]] = []
            for root in roots:
                if root == loc:
                    rel: str | None = ""
                else:
                    try:
                        rel = str(Path(root).relative_to(loc))
                    except ValueError:
                        rel = None
                scopes.append((rel, root))
            return scopes

        def add_path_rules(action: str, rel: str | None, abs_root: str) -> None:
            if rel is None:
                rules.append({"action": action, "resource": abs_root, "effect": "allow"})
                if not Path(abs_root).is_file():
                    rules.append({"action": action, "resource": f"{abs_root}/*", "effect": "allow"})
                    rules.append(
                        {
                            "action": "external_directory",
                            "resource": f"{abs_root}/*",
                            "effect": "allow",
                        }
                    )
            elif not rel:
                rules.append({"action": action, "resource": "*", "effect": "allow"})
            elif Path(abs_root).is_file():
                rules.append({"action": action, "resource": rel, "effect": "allow"})
            else:
                rules.append({"action": action, "resource": rel, "effect": "allow"})
                rules.append({"action": action, "resource": f"{rel}/*", "effect": "allow"})

        read_scopes = scopes_for(read)
        write_scopes = scopes_for(write)

        # OpenCode evaluates glob patterns and grep regexes (not paths) as their
        # permission resources, while external_directory stays denied by the
        # catch-all floor and read/edit remain strictly path-scoped.
        rules: list[dict] = [{"action": "*", "resource": "*", "effect": "deny"}]
        for rel, abs_root in read_scopes:
            add_path_rules("read", rel, abs_root)
        rules.append({"action": "glob", "resource": "*", "effect": "allow"})
        rules.append({"action": "grep", "resource": "*", "effect": "allow"})
        for rel, abs_root in write_scopes:
            add_path_rules("edit", rel, abs_root)

        scopes = {
            "read": read_scopes,
            "edit": write_scopes,
        }
        return rules, scopes

    @staticmethod
    def _resource_in_scope(resource: str, scopes: list[tuple[str | None, str]]) -> bool:
        """A request resource is grantable when it sits under one of the
        allowed prefixes - location-relative or absolute."""
        if ".." in Path(resource).parts:
            return False
        for rel, abs_root in scopes:
            if rel == "" and not resource.startswith("/"):
                return True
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
        location = str(common_parent(roots))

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

            messages = self._request(
                "GET",
                f"/api/session/{session_id}/message",
                params={"order": "desc"},
            ).json()["data"]
            text = _final_assistant_text(messages)

            info = self._request("GET", f"/api/session/{session_id}").json()["data"]
            usage = _usage_from_data(info) or Usage()
        except Exception as e:
            # Stop the server-side session so it quits burning tokens and writing
            # to the workspace, while keeping the session record for forensics.
            self._interrupt_session(session_id)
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

    def _interrupt_session(self, session_id: str) -> None:
        """Best-effort interrupt on failure so a kept session stops executing."""
        try:
            self._request(
                "POST",
                f"/api/session/{session_id}/interrupt",
                retries=0,
                timeout=httpx.Timeout(5.0),
            )
        except Exception:
            return
        try:
            self._wait_step(session_id, 2.0)
        except Exception:
            pass

    def _session_digest(self, session_id: str) -> str:
        """Compact digest of the 5 newest messages for failure errors; never raises."""
        try:
            messages = (
                self._request(
                    "GET",
                    f"/api/session/{session_id}/message",
                    params={"order": "desc"},
                    retries=0,
                    timeout=httpx.Timeout(5.0),
                )
                .json()
                .get("data", [])
            )
        except Exception:
            return ""
        parts = []
        for message in reversed(_newest_first(messages)[:5]):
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

    def _model_not_found_error(self, request: DecisionRequest, exc: OpenCodeError) -> OpenCodeError:
        loc = request.location or "<server default>"
        return OpenCodeError(
            f"model {request.model!r} was not found at location {loc!r} during gate "
            f"decision for {request.agent!r}: {exc}",
            tag=exc.tag,
            capability=exc.capability,
        )

    @staticmethod
    def _decision_prompt(request: DecisionRequest) -> str:
        vocab = ", ".join(request.vocabulary)
        return (
            f"You are the decision gate for agent {request.agent!r}. "
            f"Based on the review report, answer with exactly one of: {vocab}. "
            f"Output only that single word and nothing else.\n\n"
            f"Review report:\n{request.report}"
        )

    @staticmethod
    def _parse_vocabulary_answer(request: DecisionRequest, data: dict) -> DecisionResult:
        usage = _usage_from_data(data)
        raw = (data.get("text") or "").strip().strip("`'\".,!?:;").strip()
        for value in request.vocabulary:
            if raw.casefold() == value.casefold():
                return DecisionResult(decision=value, reason=None, usage=usage)
        raise OpenCodeError(
            f"decision for agent {request.agent!r} came back as {raw!r}, which is not "
            f"in the declared vocabulary {request.vocabulary}"
        )

    def decide(self, request: DecisionRequest) -> DecisionResult:
        """Commit a gate's verdict, strictly validated against the vocabulary.

        When `request.location` is set, uses a short-lived deny-all session at
        that location (`/api/session` + `/api/session/{id}/generate`), because
        OpenCode's one-shot `/api/experimental/generate/*` routes resolve
        against the server's default location instead of the workspace. When
        `request.location` is None, tries `generate/decisions` and falls back to
        `generate/text` on `UnsupportedModelError` (cached per model).
        """
        if request.location is not None:
            return self._decide_via_session(request)

        model_ref = parse_model_ref(request.model)
        model_key = (model_ref["providerID"], model_ref["id"])
        with self._lock:
            skip_decisions = model_key in self._decision_unsupported_models

        if skip_decisions:
            return self._decide_via_text(request)

        try:
            return self._decide_via_decisions_route(request)
        except OpenCodeError as e:
            if e.tag == "UnsupportedModelError" and e.capability in (None, "decision"):
                with self._lock:
                    self._decision_unsupported_models.add(model_key)
                return self._decide_via_text(request)
            if e.tag == "ModelNotFoundError":
                raise self._model_not_found_error(request, e) from e
            raise

    def _decide_via_session(self, request: DecisionRequest) -> DecisionResult:
        try:
            created = self._request(
                "POST",
                "/api/session",
                json={
                    "title": f"rota decide: {request.agent}",
                    "model": parse_model_ref(request.model),
                    "location": {"directory": request.location},
                    "permissions": [{"action": "*", "resource": "*", "effect": "deny"}],
                },
            ).json()["data"]
        except OpenCodeError as e:
            if e.tag == "ModelNotFoundError":
                raise self._model_not_found_error(request, e) from e
            raise

        session_id = created["id"]
        try:
            data = self._request(
                "POST",
                f"/api/session/{session_id}/generate",
                json={"prompt": self._decision_prompt(request)},
            ).json()["data"]
        except OpenCodeError as e:
            if e.tag == "ModelNotFoundError":
                raise self._model_not_found_error(request, e) from e
            raise
        finally:
            try:
                self._request("DELETE", f"/api/session/{session_id}")
            except OpenCodeError:
                pass
        return self._parse_vocabulary_answer(request, data)

    def _decide_via_decisions_route(self, request: DecisionRequest) -> DecisionResult:
        payload: dict = {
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
        usage = _usage_from_data(data)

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
        payload = {
            "model": parse_model_ref(request.model),
            "prompt": self._decision_prompt(request),
        }
        try:
            data = self._request("POST", "/api/experimental/generate/text", json=payload).json()[
                "data"
            ]
        except OpenCodeError as e:
            if e.tag == "ModelNotFoundError":
                raise self._model_not_found_error(request, e) from e
            raise
        return self._parse_vocabulary_answer(request, data)

    def validate_models(self, models: list[str], location: str | None = None) -> None:
        params = {"location[directory]": location} if location else None
        data = []
        # Cold locations resolve lazily: the first GET can return an empty
        # model list while the service builds the location; it populates on
        # subsequent calls. Poll briefly rather than fail on a cold start.
        for attempt in range(6):
            data = self._request("GET", "/api/model", params=params).json()["data"] or []
            if data or not location:
                break
            if attempt < 5:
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
                "model validation failed",
                problems + [f"enabled models include: {preview}"],
            )


def _newest_first(messages: list[dict]) -> list[dict]:
    """Return messages ordered newest-first.

    OpenCode returns messages newest-first with `order=desc`. When `time.created`
    timestamps are present, sort explicitly descending so either input order
    works; otherwise preserve newest-first array order.
    """
    if any(isinstance((m.get("time") or {}).get("created"), (int, float)) for m in messages):
        return [
            m
            for _, m in sorted(
                enumerate(messages),
                key=lambda item: (
                    -float((item[1].get("time") or {}).get("created", 0)),
                    item[0],
                ),
            )
        ]
    return list(messages)


def _final_assistant_text(messages: list[dict]) -> str:
    for message in _newest_first(messages):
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


def _usage_from_data(data: dict) -> Usage | None:
    cost = data.get("cost")
    tokens = data.get("tokens") or {}
    if cost is None and not tokens:
        return None
    return Usage(
        input_tokens=int(tokens.get("input", 0) or 0),
        output_tokens=int(tokens.get("output", 0) or 0),
        reasoning_tokens=int(tokens.get("reasoning", 0) or 0),
        cost_usd=cost,
    )
