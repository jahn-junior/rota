"""OpenRouterHarness tests against recorded HTTP (respx)."""

from __future__ import annotations

import json

import httpx
import pytest
import respx
import rota
from rota.harnesses.base import DecisionRequest, SessionPermissions, SessionRequest
from rota.harnesses.openrouter import (
    OpenRouterError,
    OpenRouterHarness,
    discover_api_key,
    discover_base_url,
    parse_openrouter_model,
)
from rota.models import ConfigError

BASE = "https://openrouter.example/api/v1"


def test_env_discovery(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    assert discover_api_key() is None
    assert discover_base_url() == "https://openrouter.ai/api/v1"

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://proxy.example/v1/")
    assert discover_api_key() == "sk-or-env"
    assert discover_api_key("sk-or-explicit") == "sk-or-explicit"
    assert discover_base_url() == "https://proxy.example/v1"


def test_parse_openrouter_model():
    assert parse_openrouter_model("z-ai/glm-5.3") == ("z-ai/glm-5.3", None)
    assert parse_openrouter_model("openrouter/z-ai/glm-5.3") == ("z-ai/glm-5.3", None)
    assert parse_openrouter_model("openrouter/openai/gpt-5.2#medium") == (
        "openai/gpt-5.2",
        "medium",
    )
    for bad in ("glm-5.3", "openrouter/", "openrouter/z-ai/glm-5.3#", "/glm"):
        with pytest.raises(ConfigError):
            parse_openrouter_model(bad)


def test_missing_api_key_fails_fast(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    harness = OpenRouterHarness(base_url=BASE)
    with pytest.raises(OpenRouterError, match="OPENROUTER_API_KEY"):
        harness.validate_models(["z-ai/glm-5.3"])
    with pytest.raises(OpenRouterError, match="OPENROUTER_API_KEY"):
        harness.decide(
            DecisionRequest(
                agent="gate",
                model="z-ai/glm-5.3",
                report="ok",
                vocabulary=["valid", "invalid"],
            )
        )


@respx.mock
def test_validate_models_accepts_known_and_tagged_and_rejects_unknown():
    respx.get(f"{BASE}/models").mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"id": "z-ai/glm-5.3"}, {"id": "qwen/qwen4-35b-a3b"}]},
        )
    )
    harness = OpenRouterHarness(api_key="sk-test", base_url=BASE)
    harness.validate_models(["openrouter/z-ai/glm-5.3", "qwen/qwen4-35b-a3b:free"])
    with pytest.raises(ConfigError, match="ghost/model"):
        harness.validate_models(["ghost/model"])


@respx.mock
def test_401_fails_without_retry_and_429_retries():
    harness = OpenRouterHarness(api_key="bad-key", base_url=BASE, retries=2)
    route_401 = respx.get(f"{BASE}/models").mock(return_value=httpx.Response(401))
    with pytest.raises(OpenRouterError, match="OPENROUTER_API_KEY"):
        harness.validate_models(["z-ai/glm-5.3"])
    assert route_401.call_count == 1
    harness.close()

    harness2 = OpenRouterHarness(api_key="sk-ok", base_url=BASE, retries=2)
    route_429 = respx.post(f"{BASE}/chat/completions").mock(
        side_effect=[
            httpx.Response(429),
            httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "valid"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "cost": 0.001},
                },
            ),
        ]
    )
    res = harness2.decide(
        DecisionRequest(
            agent="gate",
            model="z-ai/glm-5.3",
            report="report",
            vocabulary=["valid", "invalid"],
        )
    )
    assert res.decision == "valid"
    assert route_429.call_count == 2
    harness2.close()


@respx.mock
def test_run_session_executes_tools_inside_guardrails_and_accumulates_usage(tmp_path):
    in_dir = tmp_path / "docs"
    in_dir.mkdir()
    (in_dir / "page.rst").write_text("Hello\n", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")

    out_dir = tmp_path / "dist"
    out_dir.mkdir()
    (out_dir / "page.rst").write_text("Hello\n", encoding="utf-8")

    harness = OpenRouterHarness(api_key="sk-test", base_url=BASE)
    respx.post(f"{BASE}/chat/completions").mock(
        side_effect=[
            # Turn 1: list_files, read_file, grep, plus blocked outside read & blocked input write
            httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "tc1",
                                        "type": "function",
                                        "function": {
                                            "name": "list_files",
                                            "arguments": json.dumps({"path": str(in_dir)}),
                                        },
                                    },
                                    {
                                        "id": "tc2",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": json.dumps({"path": str(outside)}),
                                        },
                                    },
                                    {
                                        "id": "tc3",
                                        "type": "function",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": json.dumps(
                                                {"path": str(in_dir / "hack.md"), "content": "x"}
                                            ),
                                        },
                                    },
                                    {
                                        "id": "tc4",
                                        "type": "function",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": json.dumps(
                                                {
                                                    "path": str(out_dir / "page.md"),
                                                    "content": "# Hello\n",
                                                }
                                            ),
                                        },
                                    },
                                    {
                                        "id": "tc5",
                                        "type": "function",
                                        "function": {
                                            "name": "delete_file",
                                            "arguments": json.dumps(
                                                {"path": str(out_dir / "page.rst")}
                                            ),
                                        },
                                    },
                                    {
                                        "id": "tc6",
                                        "type": "function",
                                        "function": {
                                            "name": "grep",
                                            "arguments": json.dumps(
                                                {"pattern": "Hello", "path": str(out_dir)}
                                            ),
                                        },
                                    },
                                ],
                            }
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 20,
                        "completion_tokens_details": {"reasoning_tokens": 5},
                        "cost": 0.01,
                    },
                },
            ),
            # Turn 2: edit_file + finish
            httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "tc7",
                                        "type": "function",
                                        "function": {
                                            "name": "edit_file",
                                            "arguments": json.dumps(
                                                {
                                                    "path": str(out_dir / "page.md"),
                                                    "old_text": "# Hello",
                                                    "new_text": "# Hi",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "cost": 0.005},
                },
            ),
            httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "Converted page."}}],
                    "usage": {"prompt_tokens": 60, "completion_tokens": 5, "cost": 0.002},
                },
            ),
        ]
    )

    result = harness.run_session(
        SessionRequest(
            agent="translator",
            model="openrouter/z-ai/glm-5.3#low",
            prompt="Convert rst to md.",
            permissions=SessionPermissions(read=[str(in_dir), str(out_dir)], write=[str(out_dir)]),
        )
    )
    assert result.text == "Converted page."
    assert result.usage is not None
    assert result.usage.input_tokens == 210
    assert result.usage.output_tokens == 35
    assert result.usage.reasoning_tokens == 5
    assert result.usage.cost_usd == pytest.approx(0.017)

    # Guardrails held: outside file untouched, input pristine, output edited.
    assert outside.read_text(encoding="utf-8") == "TOP_SECRET"
    assert not (in_dir / "hack.md").exists()
    assert not (out_dir / "page.rst").exists()
    assert (out_dir / "page.md").read_text(encoding="utf-8") == "# Hi\n"

    # Check tool error feedback + reasoning effort sent to OpenRouter.
    turn1_req = json.loads(respx.calls[0].request.content)
    assert turn1_req["model"] == "z-ai/glm-5.3"
    assert turn1_req["reasoning"] == {"effort": "low"}
    assert respx.calls[0].request.headers["authorization"] == "Bearer sk-test"

    turn2_req = json.loads(respx.calls[1].request.content)
    tool_msgs = {
        m["tool_call_id"]: m["content"] for m in turn2_req["messages"] if m["role"] == "tool"
    }
    assert "outside allowed roots" in tool_msgs["tc2"]
    assert "outside allowed roots" in tool_msgs["tc3"]
    assert "page.md:1: # Hello" in tool_msgs["tc6"]


@respx.mock
def test_read_only_gate_exposes_no_write_tools(tmp_path):
    in_dir = tmp_path / "docs"
    in_dir.mkdir()
    harness = OpenRouterHarness(api_key="sk-test", base_url=BASE)
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Report ready."}}]},
        )
    )
    res = harness.run_session(
        SessionRequest(
            agent="reviewer",
            model="openrouter/openai/gpt-5.2",
            prompt="Review.",
            permissions=SessionPermissions(read=[str(in_dir)], write=[]),
            read_only=True,
        )
    )
    assert res.text == "Report ready."
    body = json.loads(respx.calls[0].request.content)
    tool_names = [t["function"]["name"] for t in body["tools"]]
    assert tool_names == ["read_file", "list_files", "grep"]


@respx.mock
def test_decide_fails_closed_on_out_of_vocabulary_answer():
    harness = OpenRouterHarness(api_key="sk-test", base_url=BASE)
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "probably fine"}}]},
        )
    )
    with pytest.raises(OpenRouterError, match="vocabulary"):
        harness.decide(
            DecisionRequest(
                agent="reviewer",
                model="z-ai/glm-5.3",
                report="r",
                vocabulary=["valid", "invalid"],
            )
        )


@respx.mock
def test_network_run_with_harness_openrouter_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-ci-secret")
    monkeypatch.setenv("OPENROUTER_BASE_URL", BASE)

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("hi\n", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "worker.md").write_text("do work\n", encoding="utf-8")
    (prompts / "gate.md").write_text("check\n", encoding="utf-8")

    respx.get(f"{BASE}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "z-ai/glm-5.3"}]})
    )
    respx.post(f"{BASE}/chat/completions").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "done"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.004},
                },
            ),
            httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "report"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.002},
                },
            ),
            httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "valid"}}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 1, "cost": 0.001},
                },
            ),
        ]
    )

    net = rota.load(
        {
            "harness": "openrouter",
            "agents": {
                "worker": {
                    "model": "openrouter/z-ai/glm-5.3",
                    "prompt": "worker.md",
                    "to": [{"agent": "gate"}],
                },
                "gate": {
                    "model": "z-ai/glm-5.3",
                    "prompt": "gate.md",
                    "decision": ["valid", "invalid"],
                    "from": [{"agent": "worker"}],
                },
            },
        }
    )
    result = net.run(input=str(docs), output=str(tmp_path / "dist"), prompts=str(prompts))
    assert result.status == "completed", result.error
    assert result.context["gate"].decision == "valid"
    assert result.cost == pytest.approx(0.007)
