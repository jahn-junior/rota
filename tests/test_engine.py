"""Engine semantics tests (M2): the loop, gates, context, statuses, purity."""

from __future__ import annotations

import json

import pytest
import rota
from rota.engine import RunEnv, RunState, apply, next_action
from rota.models import ConfigError
from rota.trace import Usage

from conftest import FakeHarness


def _scripted_fake() -> FakeHarness:
    return FakeHarness(
        {
            "surveyor": "Plan: standardize terminology.",
            "polisher": "Polished pass.",
            "reviewer": [
                {"text": "Report: page contradicts the plan.", "decision": "invalid"},
                {"text": "Report: all plan items applied.", "decision": "valid"},
            ],
            "auditor": "Audit: clean.",
        }
    )


def _run(net, workspace, fake, outname="dist", **kw):
    return net.run(
        input=str(workspace / "docs"),
        output=str(workspace / outname),
        prompts=str(workspace / "prompts"),
        harness=fake,
        **kw,
    )


def test_full_loop_with_rejection_then_approval(net, workspace):
    result = _run(net, workspace, _scripted_fake())
    assert result.status == "completed"
    assert result.error is None

    # 6 agent activations: surveyor, polisher, reviewer, polisher, reviewer, auditor
    kinds = [(r.agent, r.action) for r in result.trace]
    assert kinds == [
        (None, "materialize"),
        ("surveyor", "session"),
        ("polisher", "session"),
        ("reviewer", "session"),
        ("reviewer", "decide"),
        ("polisher", "session"),
        ("reviewer", "session"),
        ("reviewer", "decide"),
        ("auditor", "session"),
    ]
    assert result.context["reviewer"].decision == "valid"
    assert "all plan items applied" in result.context["reviewer"].reason
    assert result.context["polisher"].text == "Polished pass."
    assert result.context["surveyor"].text == "Plan: standardize terminology."


def test_gate_feedback_reaches_the_producer(net, workspace):
    fake = _scripted_fake()
    _run(net, workspace, fake)
    surveyor_prompt = next(
        c.prompt for c in fake.calls if isinstance(c, rota.SessionRequest) and c.agent == "surveyor"
    )
    assert "Prior agent context" not in surveyor_prompt
    assert "Input (read-only):" in surveyor_prompt
    assert "Output (writable):" in surveyor_prompt

    reviewer_prompt = next(
        c.prompt for c in fake.calls if isinstance(c, rota.SessionRequest) and c.agent == "reviewer"
    )
    assert "Output (read-only):" in reviewer_prompt

    polisher_prompts = [
        c.prompt for c in fake.calls if isinstance(c, rota.SessionRequest) and c.agent == "polisher"
    ]
    assert len(polisher_prompts) == 2
    assert "Plan: standardize terminology." in polisher_prompts[0]
    assert "Report: page contradicts the plan." in polisher_prompts[1]
    assert "Report: page contradicts" not in polisher_prompts[0]
    assert "dist" in polisher_prompts[0]


def test_gate_sessions_run_read_only(net, workspace):
    fake = _scripted_fake()
    _run(net, workspace, fake)
    reviewer_requests = [
        c for c in fake.calls if isinstance(c, rota.SessionRequest) and c.agent == "reviewer"
    ]
    assert all(r.read_only for r in reviewer_requests)
    assert all(r.permissions.write == [] for r in reviewer_requests)
    producer_requests = [
        c for c in fake.calls if isinstance(c, rota.SessionRequest) and c.agent == "polisher"
    ]
    assert all(not r.read_only for r in producer_requests)


def test_fail_closed_on_undecleared_decision(net, workspace):
    fake = FakeHarness(
        {
            "surveyor": "plan",
            "polisher": "pass",
            "reviewer": {"text": "report", "decision": "maybe"},
        }
    )
    result = _run(net, workspace, fake)
    assert result.status == "failed"
    assert result.error.agent == "reviewer"
    assert "vocabulary" in result.error.cause
    # everything up to the failure is preserved
    assert any(r.agent == "polisher" for r in result.trace)


def test_harness_failure_becomes_status(net, workspace):
    def boom(request):
        raise RuntimeError("model exploded")

    fake = FakeHarness({"surveyor": "plan", "polisher": boom})
    result = _run(net, workspace, fake)
    assert result.status == "failed"
    assert result.error.agent == "polisher"
    assert "model exploded" in result.error.cause
    assert (workspace / "dist" / "page.md").exists()  # materialized, partial


def test_max_steps_aborts(net, workspace):
    result = _run(net, workspace, _scripted_fake(), max_steps=3)
    assert result.status == "aborted"
    # 3 activations ran: surveyor, polisher, reviewer(->decide)
    assert len([r for r in result.trace if r.action in ("session", "decide")]) >= 4


def test_invalid_max_steps_rejected(net, workspace):
    with pytest.raises(ConfigError):
        net.run(
            input=str(workspace / "docs"),
            output=str(workspace / "dist"),
            prompts=str(workspace / "prompts"),
            harness=FakeHarness(),
            max_steps=0,
        )


def test_missing_environment_keys_error(net, tmp_path):
    with pytest.raises(ConfigError) as e:
        net.run(harness=FakeHarness())
    assert "input" in str(e.value) and "output" in str(e.value) and "prompts" in str(e.value)


def test_missing_input_path_errors(net, workspace):
    with pytest.raises(ConfigError, match="input does not exist"):
        net.run(
            input=str(workspace / "nope"),
            output=str(workspace / "dist"),
            prompts=str(workspace / "prompts"),
            harness=FakeHarness(),
        )


def test_existing_output_refused(net, workspace):
    (workspace / "dist").mkdir()
    with pytest.raises(ConfigError, match="refusing to overwrite"):
        net.run(
            input=str(workspace / "docs"),
            output=str(workspace / "dist"),
            prompts=str(workspace / "prompts"),
            harness=FakeHarness(),
        )


def test_missing_prompt_file_errors(net, workspace):
    (workspace / "prompts" / "reviewer.md").unlink()
    with pytest.raises(ConfigError) as e:
        net.run(
            input=str(workspace / "docs"),
            output=str(workspace / "dist"),
            prompts=str(workspace / "prompts"),
            harness=FakeHarness(),
        )
    assert "reviewer" in str(e.value)


def _strip_durations(result_json: str) -> str:
    data = json.loads(result_json)
    for record in data.get("trace", []):
        record["duration_ms"] = None
    return json.dumps(data, sort_keys=True)


def _normalize_paths(result_json: str, outname: str) -> str:
    """Replace the run-specific output path so two runs on fresh workspaces
    can be compared byte-for-byte."""
    data = json.loads(result_json)
    raw = json.dumps(data)
    raw = raw.replace(f"/{outname}", "/<OUT>")
    data = json.loads(raw)
    return json.dumps(data, sort_keys=True)


def test_determinism_two_runs_identical(net, workspace):
    r1 = _run(net, workspace, _scripted_fake(), outname="dist1")
    r2 = _run(net, workspace, _scripted_fake(), outname="dist2")
    j1 = _normalize_paths(_strip_durations(r1.to_json()), "dist1")
    j2 = _normalize_paths(_strip_durations(r2.to_json()), "dist2")
    assert j1 == j2


def _drive_step_protocol(net, env, fake):
    return _drive_step_protocol_from(net, env, fake, RunState.begin(net, env))


def _drive_step_protocol_from(net, env, fake, state):
    from rota.engine import materialize_workspace

    while (action := next_action(net, state)) is not None:
        if action.kind == "materialize":
            materialize_workspace(action)
            result = rota.ActionResult(action_id=action.id, kind="materialize")
        elif action.kind == "session":
            write = [] if action.read_only else [env.output]
            session = fake.run_session(
                rota.SessionRequest(
                    agent=action.agent,
                    model=action.model,
                    prompt=action.prompt,
                    permissions=rota.SessionPermissions(read=[env.input, env.output], write=write),
                    read_only=action.read_only,
                )
            )
            result = rota.ActionResult(
                action_id=action.id, kind="session", text=session.text, usage=session.usage
            )
        else:
            decided = fake.decide(
                rota.DecisionRequest(
                    agent=action.agent,
                    model=action.model,
                    report=action.report,
                    vocabulary=action.vocabulary,
                )
            )
            result = rota.ActionResult(
                action_id=action.id, kind="decision", decision=decided.decision, usage=decided.usage
            )
        state = apply(net, state, result)
    return state.result()


def test_run_is_the_step_protocol(net, workspace):
    """Driving next_action/apply manually must reproduce net.run() exactly."""
    env = RunEnv.build(
        net,
        input=str(workspace / "docs"),
        output=str(workspace / "manual_out"),
        prompts=str(workspace / "prompts"),
    )
    manual = _drive_step_protocol(net, env, _scripted_fake())

    direct = _run(net, workspace, _scripted_fake())
    j_manual = _normalize_paths(_strip_durations(manual.to_json()), "manual_out")
    j_direct = _normalize_paths(_strip_durations(direct.to_json()), "dist")
    assert j_manual == j_direct


def test_state_json_roundtrip_mid_run(net, workspace):
    env = RunEnv.build(
        net,
        input=str(workspace / "docs"),
        output=str(workspace / "dist"),
        prompts=str(workspace / "prompts"),
    )
    fake = _scripted_fake()
    state = RunState.begin(net, env)

    action = next_action(net, state)
    assert action is not None and action.kind == "materialize"
    rota.engine.materialize_workspace(action)
    state = apply(net, state, rota.ActionResult(action_id=action.id, kind="materialize"))

    # serialize and restore mid-run; the engine must continue identically
    restored = RunState.from_json(state.to_json())
    assert next_action(net, restored) == next_action(net, state)

    # finish the run on the restored state
    result = _drive_step_protocol_from(net, env, fake, restored)
    assert result.status == "completed"


def test_next_action_is_stable_when_called_twice(net, workspace):
    env = RunEnv.build(
        net,
        input=str(workspace / "docs"),
        output=str(workspace / "dist"),
        prompts=str(workspace / "prompts"),
    )
    state = RunState.begin(net, env)
    a1 = next_action(net, state)
    a2 = next_action(net, state)
    assert a1 == a2


def test_apply_rejects_wrong_action_id(net, workspace):
    env = RunEnv.build(
        net,
        input=str(workspace / "docs"),
        output=str(workspace / "dist"),
        prompts=str(workspace / "prompts"),
    )
    state = RunState.begin(net, env)
    with pytest.raises(ValueError, match="in flight"):
        apply(net, state, rota.ActionResult(action_id=99, kind="materialize"))


def _predicate_net(when) -> rota.Network:
    return rota.load(
        {
            "agents": {
                "a": {"model": "m/x", "prompt": "a.md", "to": [{"agent": "b", "when": when}]},
                "b": {"model": "m/x", "prompt": "b.md", "from": [{"agent": "a"}]},
            }
        }
    )


def test_text_predicate_fires_on_match(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "page.md").write_text("x", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "a.md").write_text("prompt a\n", encoding="utf-8")
    (prompts / "b.md").write_text("prompt b\n", encoding="utf-8")

    checks = [
        ({"contains": "GO"}, "ready GO now", True),
        ({"contains": "GO"}, "no signal", False),
        ({"equals": "exact"}, "exact", True),
        ({"equals": "exact"}, "exactly", False),
        ({"matches": "^[0-9]+$"}, "12345", True),
        ({"matches": "^[0-9]+$"}, "12a45", False),
        ({"not": {"contains": "GO"}}, "no signal", True),
        ({"not": {"contains": "GO"}}, "GO", False),
        ({"all": [{"contains": "GO"}, {"contains": "NOW"}]}, "GO NOW", True),
        ({"all": [{"contains": "GO"}, {"contains": "NOW"}]}, "GO LATER", False),
        ({"any": [{"contains": "GO"}, {"contains": "STOP"}]}, "STOP", True),
        ({"any": [{"contains": "GO"}, {"contains": "STOP"}]}, "WAIT", False),
    ]

    for i, (when, text, expect_b_ran) in enumerate(checks):
        net = _predicate_net(when)
        out = tmp_path / f"out{i}"
        fake = FakeHarness({"a": text})
        result = net.run(input=str(docs), output=str(out), prompts=str(prompts), harness=fake)
        b_ran = any(isinstance(c, rota.SessionRequest) and c.agent == "b" for c in fake.calls)
        assert b_ran == expect_b_ran, f"{when} vs {text!r}"
        assert result.status == "completed"


def test_definition_order_for_entries(tmp_path):
    net = rota.load(
        {
            "agents": {
                "z_first": {"model": "m/x", "prompt": "a.md"},
                "a_second": {"model": "m/x", "prompt": "a.md"},
            }
        }
    )
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "p.md").write_text("x", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "a.md").write_text("p\n", encoding="utf-8")
    fake = FakeHarness()
    net.run(input=str(docs), output=str(tmp_path / "out"), prompts=str(prompts), harness=fake)
    order = [c.agent for c in fake.calls if isinstance(c, rota.SessionRequest)]
    assert order == ["z_first", "a_second"]


def test_cost_and_usage_aggregation(net, workspace):
    fake = FakeHarness(
        {
            "surveyor": {
                "text": "plan",
                "usage": Usage(input_tokens=10, output_tokens=5, cost_usd=0.10),
            },
            "polisher": {
                "text": "pass",
                "usage": Usage(input_tokens=20, output_tokens=10, cost_usd=0.20),
            },
            "reviewer": [
                {
                    "text": "bad",
                    "decision": "invalid",
                    "usage": Usage(input_tokens=1, output_tokens=1, cost_usd=0.01),
                },
                {
                    "text": "good",
                    "decision": "valid",
                    "usage": Usage(input_tokens=1, output_tokens=1, cost_usd=0.01),
                },
            ],
            "auditor": {
                "text": "audit",
                "usage": Usage(input_tokens=30, output_tokens=15, cost_usd=0.30),
            },
        }
    )
    result = _run(net, workspace, fake)
    assert result.status == "completed"
    # surveyor 0.10 + polisher 0.20*2 + reviewer 0.01*2 (session+decide? no -
    # reviewer script usage applies to both session and decide) + auditor 0.30
    assert result.cost_by_agent["surveyor"] == pytest.approx(0.10)
    assert result.cost_by_agent["polisher"] == pytest.approx(0.40)
    assert result.cost_by_agent["auditor"] == pytest.approx(0.30)
    assert result.usage.input_tokens > 0
    assert result.cost == pytest.approx(result.cost_by_agent["reviewer"] + 0.10 + 0.40 + 0.30)


def test_diff_reports_changes(net, workspace):
    result = _run(net, workspace, _scripted_fake())
    (workspace / "dist" / "page.md").write_text("# Page\n\nEdited text.\n", encoding="utf-8")
    (workspace / "dist" / "plan.md").write_text("- plan\n", encoding="utf-8")
    d = result.diff()
    assert "Original text" in d and "Edited text" in d
    assert "added: plan.md" in d


def test_single_file_workspace_materialize_and_diff(tmp_path):
    in_file = tmp_path / "doc.md"
    in_file.write_text("Hello\n", encoding="utf-8")
    out_file = tmp_path / "out.md"
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "a.md").write_text("Edit the output file.\n", encoding="utf-8")

    net = rota.load({"agents": {"a": {"model": "m/x", "prompt": "a.md"}}})
    result = net.run(
        input=str(in_file),
        output=str(out_file),
        prompts=str(prompts),
        harness=FakeHarness({"a": "done"}),
    )
    assert result.status == "completed"
    assert out_file.read_text(encoding="utf-8") == "Hello\n"
    assert result.diff() == "(no differences)\n"
    out_file.write_text("Hello world\n", encoding="utf-8")
    assert "+Hello world" in result.diff()


def test_diff_handles_missing_output_workspace(net, workspace):
    env = RunEnv.build(
        net,
        input=str(workspace / "docs"),
        output=str(workspace / "dist"),
        prompts=str(workspace / "prompts"),
    )
    state = RunState.begin(net, env)
    action = next_action(net, state)
    state = apply(net, state, rota.ActionResult.failure(action.id, "disk full"))
    assert state.result().diff() == "(no output workspace)\n"


def test_code_braces_in_prompts_pass_through_literally(tmp_path):
    """Plain-text prompts must not interpret Jinja-like syntax in code examples."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "main.go").write_text("package main\n", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    snippet = "Fix Go template `{{ .Name }}`, Jinja `{% if x %}`, and GHA `${{ secrets.TOK }}`.\n"
    (prompts / "fixer.md").write_text(snippet, encoding="utf-8")

    n = rota.load({"agents": {"fixer": {"model": "m/x", "prompt": "fixer.md"}}})
    fake = FakeHarness({"fixer": "fixed"})
    result = n.run(
        input=str(docs), output=str(tmp_path / "out"), prompts=str(prompts), harness=fake
    )
    assert result.status == "completed"
    assert snippet.strip() in fake.calls[0].prompt


def test_yaml_paths_resolve_relative_to_yaml_while_overrides_use_cwd(tmp_path, monkeypatch):
    import yaml

    project = tmp_path / "project"
    (project / "prompts").mkdir(parents=True)
    (project / "prompts" / "a.md").write_text("Go.\n", encoding="utf-8")
    (project / "docs").mkdir()
    (project / "docs" / "f.md").write_text("hi", encoding="utf-8")
    (project / "rota.yaml").write_text(
        yaml.safe_dump(
            {
                "prompts": "prompts/",
                "input": "docs/",
                "output": "dist/",
                "agents": {"a": {"model": "m/x", "prompt": "a.md"}},
            }
        ),
        encoding="utf-8",
    )

    caller_cwd = tmp_path / "elsewhere"
    caller_cwd.mkdir()
    monkeypatch.chdir(caller_cwd)

    # Pure YAML paths resolve relative to rota.yaml, not caller CWD.
    net = rota.load(project / "rota.yaml")
    r1 = net.run(harness=FakeHarness({"a": "ok"}))
    assert r1.status == "completed"
    assert (project / "dist" / "f.md").exists()

    # Runtime override resolves relative to caller CWD.
    r2 = net.run(output="cwd_dist", harness=FakeHarness({"a": "ok"}))
    assert r2.status == "completed"
    assert (caller_cwd / "cwd_dist" / "f.md").exists()


def test_multiple_from_links_from_same_sender_act_as_alternatives(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "p.md").write_text("x", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "a.md").write_text("a\n", encoding="utf-8")
    (prompts / "b.md").write_text("b\n", encoding="utf-8")

    n = rota.load(
        {
            "agents": {
                "a": {"model": "m/x", "prompt": "a.md", "to": [{"agent": "b"}]},
                "b": {
                    "model": "m/x",
                    "prompt": "b.md",
                    "from": [
                        {"agent": "a", "when": {"contains": "ALPHA"}},
                        {"agent": "a", "when": {"contains": "BETA"}},
                    ],
                },
            }
        }
    )
    fake = FakeHarness({"a": "signal BETA"})
    result = n.run(
        input=str(docs), output=str(tmp_path / "out"), prompts=str(prompts), harness=fake
    )
    assert result.status == "completed"
    assert [c.agent for c in fake.calls] == ["a", "b"]


def test_zero_cost_aggregation_preserves_zero_usd():
    from rota.trace import StepRecord, aggregate

    cost, usage, by_agent = aggregate(
        [
            StepRecord(
                index=0,
                agent="a",
                action="session",
                usage=Usage(input_tokens=10, output_tokens=5, cost_usd=0.0),
            )
        ]
    )
    assert cost == 0.0
    assert usage.cost_usd == 0.0
    assert by_agent == {"a": 0.0}
