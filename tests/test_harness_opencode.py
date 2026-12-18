"""OpenCodeHarness tests against recorded HTTP (respx). No live service needed."""

from __future__ import annotations

import httpx
import pytest
import respx
import rota
from rota.harnesses.base import DecisionRequest, SessionPermissions, SessionRequest
from rota.harnesses.opencode import OpenCodeError, discover_url, parse_model_ref
from rota.models import ConfigError

BASE = "http://testserver"


def _create_body(mock, n: int = 0) -> dict:
    """The parsed body of the nth POST /api/session call."""
    import json

    bodies = [
        json.loads(call.request.content)
        for call in mock.calls
        if call.request.method == "POST" and call.request.url.path == "/api/session"
    ]
    if not bodies:
        raise AssertionError("no POST /api/session call recorded")
    return bodies[n]


def _session_request(read_only=False, model="z-ai/glm-5.3"):
    return SessionRequest(
        agent="polisher",
        model=model,
        prompt="edit the pages",
        permissions=SessionPermissions(read=["/w/docs", "/w/dist"], write=["/w/dist"]),
        read_only=read_only,
    )


def test_parse_model_ref():
    assert parse_model_ref("z-ai/glm-5.3") == {"providerID": "z-ai", "id": "glm-5.3"}
    assert parse_model_ref("openai/gpt-5.2#mini") == {
        "providerID": "openai",
        "id": "gpt-5.2",
        "variant": "mini",
    }
    with pytest.raises(ConfigError, match="providerID/modelID"):
        parse_model_ref("glm-5.3")


def test_discover_url_explicit_and_env(monkeypatch):
    monkeypatch.delenv("OPENCODE_SERVICE_URL", raising=False)
    monkeypatch.delenv("OPENCODE_URL", raising=False)
    assert discover_url("http://custom:1234") == "http://custom:1234"

    monkeypatch.setenv("OPENCODE_URL", "http://remote-url:4096")
    assert discover_url(None) == "http://remote-url:4096"

    monkeypatch.setenv("OPENCODE_SERVICE_URL", "http://service-url:4096")
    assert discover_url(None) == "http://service-url:4096"


def test_discover_password_env(monkeypatch):
    from rota.harnesses.opencode import discover_password

    monkeypatch.delenv("OPENCODE_SERVICE_PASSWORD", raising=False)
    monkeypatch.delenv("OPENCODE_PASSWORD", raising=False)
    assert discover_password("explicit-pw") == "explicit-pw"

    monkeypatch.setenv("OPENCODE_PASSWORD", "serve-pw")
    assert discover_password(None) == "serve-pw"

    monkeypatch.setenv("OPENCODE_SERVICE_PASSWORD", "service-pw")
    assert discover_password(None) == "service-pw"


def test_discover_url_falls_back_to_default(monkeypatch):
    monkeypatch.delenv("OPENCODE_SERVICE_URL", raising=False)
    monkeypatch.delenv("OPENCODE_URL", raising=False)

    def boom(*args, **kwargs):
        raise RuntimeError("no opencode")

    monkeypatch.setattr("subprocess.run", boom)
    assert discover_url(None) == "http://127.0.0.1:13420"


def _mock_session_flow(respx_mock, *, session_id="ses_1", finish="stop", cost=0.05):
    respx_mock.post(f"{BASE}/api/session").mock(
        return_value=httpx.Response(200, json={"data": {"id": session_id}})
    )
    respx_mock.post(f"{BASE}/api/session/{session_id}/prompt").mock(
        return_value=httpx.Response(200, json={"data": {"id": "msg_1"}})
    )
    respx_mock.get(f"{BASE}/api/session/{session_id}/permission").mock(
        return_value=httpx.Response(200, json={"data": []})
    )
    respx_mock.post(f"{BASE}/api/experimental/session/{session_id}/wait").mock(
        return_value=httpx.Response(204)
    )
    respx_mock.get(f"{BASE}/api/session/{session_id}/message").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {"type": "user", "id": "u1", "text": "edit the pages"},
                    {
                        "type": "assistant",
                        "id": "a1",
                        "content": [
                            {"type": "reasoning", "text": "thinking..."},
                            {"type": "text", "text": "Edited 3 pages."},
                            {"type": "text", "text": " Done."},
                        ],
                        "finish": finish,
                    },
                ]
            },
        )
    )
    respx_mock.get(f"{BASE}/api/session/{session_id}").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": {
                    "id": session_id,
                    "cost": cost,
                    "tokens": {
                        "input": 100,
                        "output": 50,
                        "reasoning": 10,
                        "cache": {"read": 0, "write": 0},
                    },
                }
            },
        )
    )
    respx_mock.post(f"{BASE}/api/session/{session_id}/interrupt").mock(
        return_value=httpx.Response(200, json={"interrupted": True})
    )
    respx_mock.delete(f"{BASE}/api/session/{session_id}").mock(return_value=httpx.Response(204))


@respx.mock
def test_run_session_happy_path():
    harness = rota.OpenCodeHarness(url=BASE)
    _mock_session_flow(respx)
    result = harness.run_session(_session_request())
    assert result.text == "Edited 3 pages. Done."
    assert result.usage is not None
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 50
    assert result.usage.cost_usd == 0.05

    body = _create_body(respx)
    assert body["model"] == {"providerID": "z-ai", "id": "glm-5.3"}
    assert body["title"] == "rota: polisher"
    assert body["location"] == {"directory": "/w"}
    assert "agent" not in body  # sessions run as the default agent
    rules = body["permissions"]
    # deny-all floor first (last-match-wins), then location-relative allow patterns
    assert rules[0] == {"action": "*", "resource": "*", "effect": "deny"}
    allows = rules[1:]
    assert {"action": "read", "resource": "docs", "effect": "allow"} in allows
    assert {"action": "read", "resource": "docs/*", "effect": "allow"} in allows
    assert {"action": "read", "resource": "dist", "effect": "allow"} in allows
    assert {"action": "read", "resource": "dist/*", "effect": "allow"} in allows
    assert {"action": "glob", "resource": "*", "effect": "allow"} in allows
    assert {"action": "grep", "resource": "*", "effect": "allow"} in allows
    assert {"action": "edit", "resource": "dist", "effect": "allow"} in allows
    assert {"action": "edit", "resource": "dist/*", "effect": "allow"} in allows

    prompt = next(
        c.request
        for c in respx.calls
        if c.request.method == "POST" and c.request.url.path.endswith("/prompt")
    )
    assert b"edit the pages" in prompt.content


@respx.mock
def test_run_session_read_only_gate_gets_no_edit_allow():
    harness = rota.OpenCodeHarness(url=BASE)
    _mock_session_flow(respx)
    harness.run_session(_session_request(read_only=True))
    body = _create_body(respx)
    rules = body["permissions"]
    assert rules[0] == {"action": "*", "resource": "*", "effect": "deny"}
    assert not any(r["action"] == "edit" and r["effect"] == "allow" for r in rules)
    assert any(r["action"] == "read" and r["effect"] == "allow" for r in rules[1:])
    assert {"action": "glob", "resource": "*", "effect": "allow"} in rules[1:]
    assert {"action": "grep", "resource": "*", "effect": "allow"} in rules[1:]


@respx.mock
def test_run_session_error_finish_raises():
    harness = rota.OpenCodeHarness(url=BASE)
    _mock_session_flow(respx, finish="error")
    with pytest.raises(OpenCodeError, match="error"):
        harness.run_session(_session_request())


@respx.mock
def test_headless_permission_responder_grants_and_rejects():
    """A pending permission inside the guardrails is granted once; anything
    else is rejected with a reason - a headless session must never hang."""
    harness = rota.OpenCodeHarness(url=BASE)
    _mock_session_flow(respx)
    seen: list[dict] = []
    answered = {"count": 0}

    def pending_side_effect(request):
        if answered["count"] >= 2:
            return httpx.Response(200, json={"data": []})
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "pr_1",
                        "sessionID": "ses_1",
                        "action": "read",
                        "resources": ["docs/page.md"],
                    },
                    {
                        "id": "pr_2",
                        "sessionID": "ses_1",
                        "action": "shell",
                        "resources": ["rm -rf /"],
                    },
                ]
            },
        )

    def reply_side_effect(request):
        import json

        answered["count"] += 1
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={})

    respx.route(method="GET", url=f"{BASE}/api/session/ses_1/permission").mock(
        side_effect=pending_side_effect
    )
    respx.route(method="POST", url__regex=r".*/api/session/ses_1/permission/.*/reply").mock(
        side_effect=reply_side_effect
    )

    result = harness.run_session(_session_request())
    assert result.text == "Edited 3 pages. Done."
    assert len(seen) == 2
    assert seen[0]["decision"] == "once"  # read within docs/ -> granted
    assert seen[1]["decision"] == "reject"  # shell -> rejected, with a reason
    assert "guardrail" in seen[1]["message"]


@respx.mock
def test_session_timeout_is_bounded():
    """A session that never settles (here: a permission ask that keeps coming
    back) fails with the harness timeout instead of hanging forever."""
    harness = rota.OpenCodeHarness(url=BASE, timeout=0.2)
    _mock_session_flow(respx)
    respx.route(method="GET", url=f"{BASE}/api/session/ses_1/permission").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "pr_1",
                        "sessionID": "ses_1",
                        "action": "shell",
                        "resources": ["something"],
                    }
                ]
            },
        )
    )
    respx.route(method="POST", url__regex=r".*/api/session/ses_1/permission/.*/reply").mock(
        return_value=httpx.Response(200, json={})
    )

    with pytest.raises(OpenCodeError, match="did not finish"):
        harness.run_session(_session_request())


@respx.mock
def test_run_session_retries_on_500():
    harness = rota.OpenCodeHarness(url=BASE, retries=2)
    route = respx.post(f"{BASE}/api/session")
    route.side_effect = [
        httpx.Response(500, json={}),
        httpx.Response(200, json={"data": {"id": "ses_9"}}),
    ]
    _mock_session_flow(respx, session_id="ses_9")
    result = harness.run_session(_session_request())
    assert result.text == "Edited 3 pages. Done."


@respx.mock
def test_decide_returns_vocabulary_choice():
    harness = rota.OpenCodeHarness(url=BASE)
    respx.post(f"{BASE}/api/experimental/generate/decisions").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": {
                    "answers": [
                        {
                            "type": "choice",
                            "name": "verdict",
                            "choice": "invalid",
                            "probabilities": [],
                            "confidence": 0.9,
                        }
                    ],
                    "cost": 0.01,
                    "tokens": {"input": 20, "output": 2},
                }
            },
        )
    )
    result = harness.decide(
        DecisionRequest(
            agent="reviewer",
            model="prov/beta",
            report="Report: broken links.",
            vocabulary=["valid", "invalid"],
        )
    )
    assert result.decision == "invalid"
    assert result.reason is None  # the engine uses the gate session report as reason
    assert result.usage is not None and result.usage.cost_usd == 0.01

    import json

    body = json.loads(respx.calls[0].request.content)
    assert body["model"] == {"providerID": "prov", "id": "beta"}
    assert body["input"] == [{"type": "text", "text": "Report: broken links."}]
    question = body["questions"][0]
    assert question["type"] == "choice"
    assert question["choices"] == [{"value": "valid"}, {"value": "invalid"}]


@respx.mock
def test_decide_error_answer_raises():
    harness = rota.OpenCodeHarness(url=BASE)
    respx.post(f"{BASE}/api/experimental/generate/decisions").mock(
        return_value=httpx.Response(
            200,
            json={"data": {"answers": [{"type": "error", "name": "verdict", "reason": "refused"}]}},
        )
    )
    with pytest.raises(OpenCodeError, match="refused"):
        harness.decide(
            DecisionRequest(agent="reviewer", model="prov/beta", report="r", vocabulary=["valid"])
        )


@respx.mock
def test_decide_falls_back_to_text_for_chat_models():
    """A chat-only model is rejected by the decisions route; the harness falls
    back to a one-shot generation, validated against the vocabulary."""
    harness = rota.OpenCodeHarness(url=BASE)
    respx.post(f"{BASE}/api/experimental/generate/decisions").mock(
        return_value=httpx.Response(
            422,
            json={
                "_tag": "UnsupportedModelError",
                "message": "prov/beta is a chat model, not a decision model",
            },
        )
    )
    respx.post(f"{BASE}/api/experimental/generate/text").mock(
        return_value=httpx.Response(200, json={"data": {"text": " invalid\n"}})
    )
    result = harness.decide(
        DecisionRequest(
            agent="reviewer",
            model="prov/beta",
            report="Report: stale links.",
            vocabulary=["valid", "invalid"],
        )
    )
    assert result.decision == "invalid"


@respx.mock
def test_decide_text_fallback_fails_closed_on_garbage():
    harness = rota.OpenCodeHarness(url=BASE)
    respx.post(f"{BASE}/api/experimental/generate/decisions").mock(
        return_value=httpx.Response(
            422,
            json={
                "_tag": "UnsupportedModelError",
                "message": "prov/beta is a chat model, not a decision model",
            },
        )
    )
    respx.post(f"{BASE}/api/experimental/generate/text").mock(
        return_value=httpx.Response(200, json={"data": {"text": "looks fine to me!"}})
    )
    with pytest.raises(OpenCodeError, match="vocabulary"):
        harness.decide(
            DecisionRequest(
                agent="reviewer", model="prov/beta", report="r", vocabulary=["valid", "invalid"]
            )
        )


@respx.mock
def test_validate_models_rejects_unknown_and_disabled():
    harness = rota.OpenCodeHarness(url=BASE)
    respx.get(f"{BASE}/api/model").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {"providerID": "z-ai", "id": "glm-5.3", "enabled": True},
                    {"providerID": "openai", "id": "gpt-5.2", "enabled": False},
                ]
            },
        )
    )
    with pytest.raises(ConfigError) as e:
        harness.validate_models(["z-ai/glm-5.3", "openai/gpt-5.2", "ghost/model"])
    assert "unknown model 'ghost/model'" in str(e.value)
    assert "not enabled" in str(e.value)
    harness.validate_models(["z-ai/glm-5.3"])  # no raise


def test_parse_model_ref_rejects_empty_segments():
    for bad in ("openrouter/", "/glm", "openrouter/glm#"):
        with pytest.raises(ConfigError):
            parse_model_ref(bad)


@respx.mock
def test_single_file_permissions_use_exact_relative_paths(tmp_path):
    in_file = tmp_path / "in.md"
    in_file.write_text("hi", encoding="utf-8")
    out_file = tmp_path / "out.md"
    out_file.write_text("hi", encoding="utf-8")

    harness = rota.OpenCodeHarness(url=BASE)
    _mock_session_flow(respx)
    req = SessionRequest(
        agent="polisher",
        model="z-ai/glm-5.3",
        prompt="edit",
        permissions=SessionPermissions(read=[str(in_file), str(out_file)], write=[str(out_file)]),
    )
    harness.run_session(req)
    body = _create_body(respx)
    rules = body["permissions"]
    assert rules[0] == {"action": "*", "resource": "*", "effect": "deny"}
    allows = rules[1:]
    assert {"action": "read", "resource": "in.md", "effect": "allow"} in allows
    assert {"action": "read", "resource": "out.md", "effect": "allow"} in allows
    assert {"action": "edit", "resource": "out.md", "effect": "allow"} in allows
    assert not any(r["resource"].endswith("/*") for r in allows)


@respx.mock
def test_failure_keeps_session_and_attaches_digest():
    harness = rota.OpenCodeHarness(url=BASE)
    _mock_session_flow(respx, finish="error")
    delete_route = respx.delete(f"{BASE}/api/session/ses_1")
    with pytest.raises(OpenCodeError, match="kept for inspection.*tool:.*|kept for inspection"):
        harness.run_session(_session_request())
    assert delete_route.call_count == 0


@respx.mock
def test_401_fails_without_retry():
    harness = rota.OpenCodeHarness(url=BASE, retries=2)
    route = respx.get(f"{BASE}/api/model").mock(return_value=httpx.Response(401))
    with pytest.raises(OpenCodeError, match="password"):
        harness.validate_models(["z-ai/glm-5.3"])
    assert route.call_count == 1
    harness.close()


def test_resource_in_scope_handles_root_equal_to_location_and_traversal():
    scopes = [("", "/w"), ("dist", "/w/dist")]
    assert rota.OpenCodeHarness._resource_in_scope("page.md", scopes)
    assert rota.OpenCodeHarness._resource_in_scope("sub/page.md", scopes)
    assert not rota.OpenCodeHarness._resource_in_scope("../secret.md", scopes)
    assert not rota.OpenCodeHarness._resource_in_scope("/etc/passwd", scopes)
    assert not rota.OpenCodeHarness._resource_in_scope("dist/../secret.md", scopes)


def test_duck_typed_harness_is_not_closed(net, workspace):
    class DuckHarness:
        def __init__(self):
            self.closed = False

        def validate_models(self, models, location=None):
            pass

        def run_session(self, request):
            return rota.SessionResult(text="ok")

        def decide(self, request):
            return rota.DecisionResult(decision=request.vocabulary[0])

        def close(self):
            self.closed = True

    duck = DuckHarness()
    result = net.run(
        input=str(workspace / "docs"),
        output=str(workspace / "dist"),
        prompts=str(workspace / "prompts"),
        harness=duck,
    )
    assert result.status == "completed"
    assert not duck.closed


def test_minimal_duck_typed_harness_works(net, workspace):
    class MinimalDuckHarness:
        def run_session(self, request):
            return rota.SessionResult(text="ok")

        def decide(self, request):
            return rota.DecisionResult(decision=request.vocabulary[0])

    result = net.run(
        input=str(workspace / "docs"),
        output=str(workspace / "dist"),
        prompts=str(workspace / "prompts"),
        harness=MinimalDuckHarness(),
    )
    assert result.status == "completed"


@respx.mock
def test_decide_text_fallback_handles_punctuation_and_backticks():
    harness = rota.OpenCodeHarness(url=BASE)
    respx.post(f"{BASE}/api/experimental/generate/decisions").mock(
        return_value=httpx.Response(
            422,
            json={"_tag": "UnsupportedModelError", "message": "not a decision model"},
        )
    )
    respx.post(f"{BASE}/api/experimental/generate/text").mock(
        side_effect=[
            httpx.Response(200, json={"data": {"text": "valid."}}),
            httpx.Response(200, json={"data": {"text": "`invalid`"}}),
        ]
    )
    req = DecisionRequest(
        agent="reviewer", model="prov/beta", report="r", vocabulary=["valid", "invalid"]
    )
    assert harness.decide(req).decision == "valid"
    assert harness.decide(req).decision == "invalid"


@respx.mock
def test_decide_with_location_uses_session_generate_and_reports_usage():
    import json

    harness = rota.OpenCodeHarness(url=BASE)
    respx.post(f"{BASE}/api/session").mock(
        return_value=httpx.Response(200, json={"data": {"id": "ses_dec"}})
    )
    respx.post(f"{BASE}/api/session/ses_dec/generate").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": {
                    "text": "valid",
                    "tokens": {"input": 40, "output": 1, "reasoning": 5},
                    "cost": 0.002,
                }
            },
        )
    )
    del_route = respx.delete(f"{BASE}/api/session/ses_dec").mock(return_value=httpx.Response(204))

    result = harness.decide(
        DecisionRequest(
            agent="reviewer",
            model="openrouter/qwen/qwen4-35b-a3b",
            report="Report: all good.",
            vocabulary=["valid", "invalid"],
            location="/w/project",
        )
    )
    assert result.decision == "valid"
    assert result.usage is not None
    assert result.usage.input_tokens == 40
    assert result.usage.reasoning_tokens == 5
    assert result.usage.cost_usd == pytest.approx(0.002)
    assert del_route.call_count == 1

    body = json.loads(respx.calls[0].request.content)
    assert body["location"] == {"directory": "/w/project"}
    assert body["model"] == {"providerID": "openrouter", "id": "qwen/qwen4-35b-a3b"}
    assert body["permissions"] == [{"action": "*", "resource": "*", "effect": "deny"}]


@respx.mock
def test_decide_with_location_fails_closed_on_garbage_and_still_deletes():
    harness = rota.OpenCodeHarness(url=BASE)
    respx.post(f"{BASE}/api/session").mock(
        return_value=httpx.Response(200, json={"data": {"id": "ses_dec"}})
    )
    respx.post(f"{BASE}/api/session/ses_dec/generate").mock(
        return_value=httpx.Response(200, json={"data": {"text": "maybe"}})
    )
    del_route = respx.delete(f"{BASE}/api/session/ses_dec").mock(return_value=httpx.Response(204))

    with pytest.raises(OpenCodeError, match="vocabulary"):
        harness.decide(
            DecisionRequest(
                agent="reviewer",
                model="prov/m",
                report="r",
                vocabulary=["valid", "invalid"],
                location="/w/project",
            )
        )
    assert del_route.call_count == 1


@respx.mock
def test_decide_without_location_omits_location_and_uses_generate_routes():
    import json

    harness = rota.OpenCodeHarness(url=BASE)
    choice_ok = httpx.Response(
        200,
        json={"data": {"answers": [{"type": "choice", "name": "verdict", "choice": "valid"}]}},
    )
    respx.post(f"{BASE}/api/experimental/generate/decisions").mock(
        side_effect=[
            choice_ok,
            httpx.Response(
                422,
                json={
                    "_tag": "UnsupportedModelError",
                    "capability": "decision",
                    "message": "not a decision model",
                },
            ),
        ]
    )
    respx.post(f"{BASE}/api/experimental/generate/text").mock(
        return_value=httpx.Response(200, json={"data": {"text": "valid"}})
    )

    harness.decide(
        DecisionRequest(
            agent="reviewer", model="prov/d1", report="r", vocabulary=["valid", "invalid"]
        )
    )
    assert "location" not in json.loads(respx.calls[-1].request.content)

    harness.decide(
        DecisionRequest(
            agent="reviewer", model="prov/c1", report="r", vocabulary=["valid", "invalid"]
        )
    )
    assert "location" not in json.loads(respx.calls[-1].request.content)


@respx.mock
def test_decide_model_not_found_raises_with_location_and_no_fallback():
    harness = rota.OpenCodeHarness(url=BASE)
    respx.post(f"{BASE}/api/session").mock(
        return_value=httpx.Response(
            404,
            json={
                "_tag": "ModelNotFoundError",
                "providerID": "openrouter",
                "modelID": "qwen/qwen4-35b-a3b",
                "message": "Model not found: openrouter/qwen/qwen4-35b-a3b",
            },
        )
    )
    text_route = respx.post(f"{BASE}/api/experimental/generate/text").mock(
        return_value=httpx.Response(200, json={"data": {"text": "valid"}})
    )
    with pytest.raises(OpenCodeError, match="/w/my-workspace"):
        harness.decide(
            DecisionRequest(
                agent="surveyor",
                model="openrouter/qwen/qwen4-35b-a3b",
                report="r",
                vocabulary=["surveyed"],
                location="/w/my-workspace",
            )
        )
    assert text_route.call_count == 0


@respx.mock
def test_decide_unsupported_model_falls_back_and_caches_capability():
    harness = rota.OpenCodeHarness(url=BASE)
    decisions_route = respx.post(f"{BASE}/api/experimental/generate/decisions").mock(
        return_value=httpx.Response(
            422,
            json={
                "_tag": "UnsupportedModelError",
                "providerID": "openrouter",
                "modelID": "qwen/qwen4-35b-a3b",
                "capability": "decision",
                "message": "different server wording entirely",
            },
        )
    )
    text_route = respx.post(f"{BASE}/api/experimental/generate/text").mock(
        return_value=httpx.Response(200, json={"data": {"text": "valid"}})
    )

    req = DecisionRequest(
        agent="reviewer",
        model="openrouter/qwen/qwen4-35b-a3b",
        report="r",
        vocabulary=["valid", "invalid"],
    )
    assert harness.decide(req).decision == "valid"
    assert decisions_route.call_count == 1
    assert text_route.call_count == 1

    # Second call for the same model skips the doomed decisions round trip.
    assert harness.decide(req).decision == "valid"
    assert decisions_route.call_count == 1
    assert text_route.call_count == 2


def test_network_run_passes_same_location_to_validate_and_decide(tmp_path):
    from rota.harnesses.base import common_parent

    docs = tmp_path / "inputs" / "wrapt"
    docs.mkdir(parents=True)
    (docs / "a.rst").write_text("hi\n", encoding="utf-8")
    out = tmp_path / "outputs" / "wrapt"
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "surveyor.md").write_text("survey\n", encoding="utf-8")

    net = rota.load(
        {
            "agents": {
                "surveyor": {
                    "model": "prov/x",
                    "prompt": "surveyor.md",
                    "decision": ["surveyed"],
                }
            }
        }
    )

    recorded: dict[str, object] = {}

    class RecordingHarness:
        def validate_models(self, models, location=None):
            recorded["validate_location"] = location

        def run_session(self, request):
            return rota.SessionResult(text="survey report")

        def decide(self, request):
            recorded["decide_location"] = request.location
            return rota.DecisionResult(decision="surveyed")

    result = net.run(
        input=str(docs),
        output=str(out),
        prompts=str(prompts),
        harness=RecordingHarness(),
    )
    assert result.status == "completed"
    expected = str(common_parent([str(docs), str(out)]))
    assert recorded["validate_location"] == expected
    assert recorded["decide_location"] == expected


@respx.mock
def test_concurrent_opencode_sessions(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("base\n", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "a.md").write_text("a\n", encoding="utf-8")
    (prompts / "b.md").write_text("b\n", encoding="utf-8")

    net = rota.load(
        {
            "agents": {
                "a": {"model": "prov/m", "prompt": "a.md"},
                "b": {"model": "prov/m", "prompt": "b.md"},
            }
        }
    )

    respx.get(f"{BASE}/api/model").mock(
        return_value=httpx.Response(
            200, json={"data": [{"providerID": "prov", "id": "m", "enabled": True}]}
        )
    )
    respx.post(f"{BASE}/api/session").mock(
        side_effect=[
            httpx.Response(200, json={"data": {"id": "ses_a"}}),
            httpx.Response(200, json={"data": {"id": "ses_b"}}),
        ]
    )
    for sid in ("ses_a", "ses_b"):
        respx.post(f"{BASE}/api/session/{sid}/prompt").mock(
            return_value=httpx.Response(200, json={"data": {"id": "m1"}})
        )
        respx.get(f"{BASE}/api/session/{sid}/permission").mock(
            return_value=httpx.Response(200, json={"data": []})
        )
        respx.post(f"{BASE}/api/experimental/session/{sid}/wait").mock(
            return_value=httpx.Response(204)
        )
        respx.get(f"{BASE}/api/session/{sid}/message").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "type": "assistant",
                            "id": "m2",
                            "content": [{"type": "text", "text": f"done {sid}"}],
                            "finish": "stop",
                        }
                    ]
                },
            )
        )
        respx.get(f"{BASE}/api/session/{sid}").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": {
                        "id": sid,
                        "cost": 0.01,
                        "tokens": {"input": 5, "output": 2, "reasoning": 0},
                    }
                },
            )
        )
        respx.delete(f"{BASE}/api/session/{sid}").mock(return_value=httpx.Response(204))

    harness = rota.OpenCodeHarness(url=BASE)
    result = net.run(
        input=str(docs),
        output=str(tmp_path / "dist"),
        prompts=str(prompts),
        harness=harness,
    )
    assert result.status == "completed", result.error
    assert result.cost == pytest.approx(0.02)


def test_final_assistant_text_returns_newest_message():
    from rota.harnesses.opencode import _final_assistant_text

    # Un-timestamped newest-first response (matches OpenCode default order=desc)
    newest_first = [
        {"type": "assistant", "content": [{"type": "text", "text": "FINAL_REPORT"}]},
        {"type": "assistant", "content": [{"type": "text", "text": "Let me read the files."}]},
        {"type": "user", "text": "Review the directory."},
    ]
    assert _final_assistant_text(newest_first) == "FINAL_REPORT"

    # Timestamped response in chronological (asc) order still picks newest
    oldest_first_timed = [
        {"type": "user", "time": {"created": 100}, "text": "Review"},
        {
            "type": "assistant",
            "time": {"created": 200},
            "content": [{"type": "text", "text": "OPENING_NARRATION"}],
        },
        {
            "type": "assistant",
            "time": {"created": 300},
            "content": [{"type": "text", "text": "FINAL_REPORT"}],
        },
    ]
    assert _final_assistant_text(oldest_first_timed) == "FINAL_REPORT"


@respx.mock
def test_session_digest_summarizes_newest_5_messages():
    harness = rota.OpenCodeHarness(url=BASE)
    newest_first = [
        {
            "type": "assistant",
            "time": {"created": 700},
            "content": [{"type": "text", "text": "M7"}],
        },
        {
            "type": "assistant",
            "time": {"created": 600},
            "content": [{"type": "text", "text": "M6"}],
        },
        {
            "type": "assistant",
            "time": {"created": 500},
            "content": [{"type": "text", "text": "M5"}],
        },
        {
            "type": "assistant",
            "time": {"created": 400},
            "content": [{"type": "text", "text": "M4"}],
        },
        {
            "type": "assistant",
            "time": {"created": 300},
            "content": [{"type": "text", "text": "M3"}],
        },
        {
            "type": "assistant",
            "time": {"created": 200},
            "content": [{"type": "text", "text": "OLD2"}],
        },
        {"type": "user", "time": {"created": 100}, "text": "OLD1_USER"},
    ]
    respx.get(f"{BASE}/api/session/ses_1/message").mock(
        return_value=httpx.Response(200, json={"data": newest_first})
    )
    digest = harness._session_digest("ses_1")
    for token in ("M3", "M4", "M5", "M6", "M7"):
        assert token in digest
    assert "OLD1_USER" not in digest
    assert "OLD2" not in digest


@respx.mock
def test_failure_interrupts_and_keeps_session_with_newest_digest():
    harness = rota.OpenCodeHarness(url=BASE, timeout=0.2)
    _mock_session_flow(respx)
    respx.route(method="GET", url=f"{BASE}/api/session/ses_1/permission").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "pr_1",
                        "sessionID": "ses_1",
                        "action": "shell",
                        "resources": ["ls"],
                    }
                ]
            },
        )
    )
    respx.route(method="POST", url__regex=r".*/api/session/ses_1/permission/.*/reply").mock(
        return_value=httpx.Response(200, json={})
    )
    interrupt_route = respx.post(f"{BASE}/api/session/ses_1/interrupt")
    delete_route = respx.delete(f"{BASE}/api/session/ses_1")

    with pytest.raises(OpenCodeError, match="kept for inspection"):
        harness.run_session(_session_request())
    assert interrupt_route.call_count == 1
    assert delete_route.call_count == 0
