"""OpenRouterHarness: drives OpenRouter's Chat Completions API directly over HTTP.

Designed for remote/CI environments where only an `OPENROUTER_API_KEY` secret is
available (no OpenCode service required). Runs tool-using agent sessions in
Python inside rota's strict read/write workspace guardrails.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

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

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_MAX_READ_CHARS = 200_000
_MAX_GREP_MATCHES = 200


class OpenRouterError(HarnessError):
    """Error raised when calling OpenRouter or running a tool-calling session."""


class _Retryable(Exception):
    """429, 5xx, or transport failure - worth another attempt."""


def discover_api_key(explicit: str | None = None) -> str | None:
    """Explicit key -> $OPENROUTER_API_KEY."""
    if explicit:
        return explicit
    return os.environ.get("OPENROUTER_API_KEY") or None


def discover_base_url(explicit: str | None = None) -> str:
    """Explicit base_url -> $OPENROUTER_BASE_URL -> OpenRouter API v1."""
    url = explicit or os.environ.get("OPENROUTER_BASE_URL") or DEFAULT_BASE_URL
    return url.rstrip("/")


def parse_openrouter_model(ref: str) -> tuple[str, str | None]:
    """Normalize a model ref for OpenRouter.

    Accepts both OpenRouter IDs (`z-ai/glm-5.3`) and OpenCode-style prefixed
    refs (`openrouter/z-ai/glm-5.3`), with an optional `#variant` suffix mapped
    to reasoning effort.
    """
    variant = None
    if "#" in ref:
        ref, variant = ref.split("#", 1)
        if not variant:
            raise ConfigError(f"invalid model ref {ref!r}: empty variant after '#'")
    if ref.startswith("openrouter/"):
        model_id = ref[len("openrouter/") :]
    else:
        model_id = ref
    if not model_id or "/" not in model_id or any(not part for part in model_id.split("/", 1)):
        raise ConfigError(
            f"invalid OpenRouter model ref {ref!r}: expected 'org/model' "
            "(e.g. 'z-ai/glm-5.3' or 'openrouter/z-ai/glm-5.3')"
        )
    return model_id, variant


def _resolve_in_roots(raw_path: str, roots: list[Path], base_dir: Path) -> Path:
    """Resolve `raw_path` and verify it sits inside at least one allowed root."""
    p = Path(raw_path)
    candidate = (p if p.is_absolute() else base_dir / p).resolve()
    for root in roots:
        if candidate == root or candidate.is_relative_to(root):
            return candidate
    allowed = ", ".join(str(r) for r in roots) or "<none>"
    raise PermissionError(f"path {raw_path!r} is outside allowed roots ({allowed})")


def _read_only_tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": (
                    "Read a UTF-8 text file (or list directory entries if path is a directory) "
                    "within the allowed workspace."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File or directory path"},
                        "offset": {
                            "type": "integer",
                            "description": "1-based start line (optional)",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of lines to return (optional)",
                        },
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_files",
                "description": "List files under an allowed directory matching an optional glob.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Directory path inside allowed workspace (optional)",
                        },
                        "pattern": {
                            "type": "string",
                            "description": "Glob pattern such as '**/*.md' (default '**/*')",
                        },
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "grep",
                "description": "Search files inside allowed workspace roots with a Python regex.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Regular expression"},
                        "path": {
                            "type": "string",
                            "description": "File or directory path to search (optional)",
                        },
                    },
                    "required": ["pattern"],
                },
            },
        },
    ]


def _write_tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a UTF-8 file in the writable output workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Target file path"},
                        "content": {"type": "string", "description": "Complete file contents"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace exact text inside an existing writable output file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Target file path"},
                        "old_text": {"type": "string", "description": "Exact text to replace"},
                        "new_text": {"type": "string", "description": "Replacement text"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "delete_file",
                "description": "Delete a file in the writable output workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Target file path"},
                    },
                    "required": ["path"],
                },
            },
        },
    ]


class _WorkspaceToolbox:
    """In-process workspace tools enforcing rota's read/write guardrails."""

    def __init__(self, request: SessionRequest):
        self.read_only = request.read_only
        self.read_roots = [Path(p).resolve() for p in request.permissions.read]
        self.write_roots = (
            [] if request.read_only else [Path(p).resolve() for p in request.permissions.write]
        )
        all_roots = [str(p) for p in (self.read_roots + self.write_roots)]
        self.base_dir = common_parent(all_roots) if all_roots else Path.cwd()

    def execute(self, name: str, raw_args: str) -> str:
        try:
            args = json.loads(raw_args) if raw_args else {}
        except json.JSONDecodeError as e:
            return f"error: invalid JSON arguments: {e}"
        if not isinstance(args, dict):
            return "error: tool arguments must be a JSON object"

        try:
            if name == "read_file":
                return self._read_file(**args)
            if name == "list_files":
                return self._list_files(**args)
            if name == "grep":
                return self._grep(**args)
            if self.read_only:
                return f"error: tool {name!r} is not available in a read-only gate session"
            if name == "write_file":
                return self._write_file(**args)
            if name == "edit_file":
                return self._edit_file(**args)
            if name == "delete_file":
                return self._delete_file(**args)
            return f"error: unknown tool {name!r}"
        except (PermissionError, FileNotFoundError, IsADirectoryError, ValueError, OSError) as e:
            return f"error: {e}"
        except TypeError as e:
            return f"error: invalid arguments for {name}: {e}"

    def _read_file(self, path: str, offset: int | None = None, limit: int | None = None) -> str:
        target = _resolve_in_roots(path, self.read_roots, self.base_dir)
        if not target.exists():
            raise FileNotFoundError(f"no such file or directory: {path}")
        if target.is_dir():
            entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
            return "\n".join(entries) if entries else "(empty directory)"
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, offset or 1) - 1
        end = start + limit if limit is not None else len(lines)
        sliced = lines[start:end]
        out = "\n".join(f"{i}: {line}" for i, line in enumerate(sliced, start=start + 1))
        if len(out) > _MAX_READ_CHARS:
            return out[:_MAX_READ_CHARS] + "\n... (truncated)"
        return out

    def _list_files(self, path: str | None = None, pattern: str = "**/*") -> str:
        roots = (
            [_resolve_in_roots(path, self.read_roots, self.base_dir)]
            if path is not None
            else self.read_roots
        )
        found: list[str] = []
        for root in roots:
            if root.is_file():
                found.append(str(root))
                continue
            if not root.exists():
                continue
            for match in sorted(root.glob(pattern)):
                resolved = match.resolve()
                if resolved.is_file() and (resolved == root or resolved.is_relative_to(root)):
                    found.append(str(resolved))
        return "\n".join(dict.fromkeys(found)) if found else "(no matches)"

    def _grep(self, pattern: str, path: str | None = None) -> str:
        try:
            rx = re.compile(pattern)
        except re.error as e:
            raise ValueError(f"invalid regex {pattern!r}: {e}") from e
        roots = (
            [_resolve_in_roots(path, self.read_roots, self.base_dir)]
            if path is not None
            else self.read_roots
        )
        matches: list[str] = []
        for root in roots:
            files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
            for file_path in files:
                resolved = file_path.resolve()
                if not (resolved == root or resolved.is_relative_to(root)):
                    continue
                try:
                    text = resolved.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for lineno, line in enumerate(text.splitlines(), start=1):
                    if rx.search(line):
                        matches.append(f"{resolved}:{lineno}: {line}")
                        if len(matches) >= _MAX_GREP_MATCHES:
                            return "\n".join(matches) + "\n... (match limit reached)"
        return "\n".join(matches) if matches else "(no matches)"

    def _write_file(self, path: str, content: str) -> str:
        target = _resolve_in_roots(path, self.write_roots, self.base_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {target} ({len(content)} chars)"

    def _edit_file(self, path: str, old_text: str, new_text: str) -> str:
        target = _resolve_in_roots(path, self.write_roots, self.base_dir)
        if not target.is_file():
            raise FileNotFoundError(f"file does not exist: {path}")
        text = target.read_text(encoding="utf-8")
        count = text.count(old_text)
        if count == 0:
            raise ValueError(f"old_text not found in {path}")
        if count > 1:
            raise ValueError(f"old_text matched {count} times in {path}; supply more context")
        target.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        return f"edited {target}"

    def _delete_file(self, path: str) -> str:
        target = _resolve_in_roots(path, self.write_roots, self.base_dir)
        if not target.is_file():
            raise FileNotFoundError(f"file does not exist: {path}")
        target.unlink()
        return f"deleted {target}"


class OpenRouterHarness(Harness):
    """Runs agents directly against OpenRouter's Chat Completions API.

    Reads the API key from explicit `api_key=` or `$OPENROUTER_API_KEY`.
    Enforces rota's workspace read/write guardrails in-process; read-only
    gates receive no write tools at all.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        retries: int = 2,
        timeout: float = 120.0,
        max_turns: int = 64,
    ):
        self._api_key = discover_api_key(api_key)
        self._base_url = discover_base_url(base_url)
        self.retries = retries
        self.timeout = timeout
        self.max_turns = max_turns
        self._client: httpx.Client | None = None
        self._lock = threading.RLock()

    def _require_api_key(self) -> str:
        if not self._api_key:
            raise OpenRouterError(
                "missing OpenRouter API key: set OPENROUTER_API_KEY or pass api_key= to "
                "OpenRouterHarness"
            )
        return self._api_key

    def _new_client(self) -> httpx.Client:
        key = self._require_api_key()
        return httpx.Client(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(10.0, read=self.timeout, write=30.0, pool=10.0),
        )

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        with self._lock:
            if self._client is None:
                self._client = self._new_client()
            client = self._client
        attempt = 0
        while True:
            try:
                response = client.request(method, path, **kwargs)
                if response.status_code == 429 or response.status_code >= 500:
                    raise _Retryable(f"{method} {path} -> {response.status_code}")
                if response.status_code in (401, 403):
                    raise OpenRouterError(
                        f"{method} {path} -> {response.status_code}: invalid or unauthorized "
                        "OPENROUTER_API_KEY"
                    )
                if response.status_code >= 400:
                    raise OpenRouterError(
                        f"{method} {path} -> {response.status_code}: {response.text[:300]}"
                    )
                return response
            except httpx.TransportError as e:
                retryable: Exception = e
            except _Retryable as e:
                retryable = e
            if attempt >= self.retries:
                raise OpenRouterError(
                    f"{method} {path} failed after {attempt + 1} attempt(s): {retryable}"
                ) from retryable
            time.sleep(0.5 * (2**attempt))
            attempt += 1

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    def __enter__(self) -> OpenRouterHarness:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def validate_models(self, models: list[str], location: str | None = None) -> None:
        self._require_api_key()
        parsed = [parse_openrouter_model(ref)[0] for ref in models]
        data = self._request("GET", "/models").json().get("data") or []
        known = {m.get("id") for m in data if m.get("id")}
        if not known:
            return
        problems = []
        for ref, model_id in zip(models, parsed, strict=True):
            base_id = model_id.split(":", 1)[0]
            if model_id not in known and base_id not in known:
                problems.append(f"unknown OpenRouter model {ref!r}")
        if problems:
            raise ConfigError("model validation failed", problems)

    def run_session(self, request: SessionRequest) -> SessionResult:
        model_id, variant = parse_openrouter_model(request.model)
        toolbox = _WorkspaceToolbox(request)
        tools = _read_only_tool_schemas()
        if not request.read_only:
            tools = tools + _write_tool_schemas()

        messages: list[dict[str, Any]] = [{"role": "user", "content": request.prompt}]
        totals = _UsageAccumulator()

        for _ in range(self.max_turns):
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "tools": tools,
            }
            if variant is not None:
                payload["reasoning"] = {"effort": variant}

            body = self._request("POST", "/chat/completions", json=payload).json()
            totals.add(body.get("usage"))
            message = _extract_message(body)
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                text = _message_text(message)
                if not text:
                    raise OpenRouterError("session produced no assistant response")
                return SessionResult(text=text, usage=totals.to_usage())

            messages.append(
                {
                    "role": "assistant",
                    "content": message.get("content"),
                    "tool_calls": tool_calls,
                }
            )
            for tc in tool_calls:
                fn = tc.get("function") or {}
                output = toolbox.execute(fn.get("name", ""), fn.get("arguments", ""))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "content": output,
                    }
                )

        raise OpenRouterError(f"session for {request.agent!r} exceeded max_turns={self.max_turns}")

    def decide(self, request: DecisionRequest) -> DecisionResult:
        model_id, variant = parse_openrouter_model(request.model)
        vocab = ", ".join(request.vocabulary)
        prompt = (
            f"You are the decision gate for agent {request.agent!r}. "
            f"Based on the review report, answer with exactly one of: {vocab}. "
            f"Output only that single word and nothing else.\n\n"
            f"Review report:\n{request.report}"
        )
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
        }
        if variant is not None:
            payload["reasoning"] = {"effort": variant}

        body = self._request("POST", "/chat/completions", json=payload).json()
        usage = _parse_usage(body.get("usage"))
        raw = _message_text(_extract_message(body)).strip().strip("`'\".,!?:;").strip()
        for value in request.vocabulary:
            if raw.casefold() == value.casefold():
                return DecisionResult(decision=value, reason=None, usage=usage)
        raise OpenRouterError(
            f"decision for agent {request.agent!r} came back as {raw!r}, which is not "
            f"in the declared vocabulary {request.vocabulary}"
        )


def _extract_message(body: dict[str, Any]) -> dict[str, Any]:
    choices = body.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise OpenRouterError(f"malformed OpenRouter response: missing choices ({body!r})")
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        raise OpenRouterError(f"malformed OpenRouter response: missing message ({body!r})")
    return msg


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        ]
        return "".join(parts).strip()
    return ""


def _parse_usage(raw: dict[str, Any] | None) -> Usage | None:
    if not isinstance(raw, dict):
        return None
    details = raw.get("completion_tokens_details") or {}
    cost = raw.get("cost")
    return Usage(
        input_tokens=int(raw.get("prompt_tokens", 0) or 0),
        output_tokens=int(raw.get("completion_tokens", 0) or 0),
        reasoning_tokens=int(details.get("reasoning_tokens", 0) or 0),
        cost_usd=float(cost) if cost is not None else None,
    )


class _UsageAccumulator:
    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.cost_usd = 0.0
        self.any_priced = False

    def add(self, raw: dict[str, Any] | None) -> None:
        u = _parse_usage(raw)
        if u is None:
            return
        self.input_tokens += u.input_tokens
        self.output_tokens += u.output_tokens
        self.reasoning_tokens += u.reasoning_tokens
        if u.cost_usd is not None:
            self.any_priced = True
            self.cost_usd += u.cost_usd

    def to_usage(self) -> Usage:
        return Usage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            reasoning_tokens=self.reasoning_tokens,
            cost_usd=self.cost_usd if self.any_priced else None,
        )
