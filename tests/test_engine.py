"""Engine semantics tests (M2): the loop, gates, context, statuses, purity."""

from __future__ import annotations

import json

import pytest
import rota
from rota.engine import RunEnv, RunState, apply, next_action, next_actions
from rota.harnesses.base import common_parent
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
        ("surveyor", "materialize"),
        ("surveyor", "session"),
        ("polisher", "materialize"),
        ("polisher", "session"),
        ("reviewer", "materialize"),
        ("reviewer", "session"),
        ("reviewer", "decide"),
        ("polisher", "materialize"),
        ("polisher", "session"),
        ("reviewer", "materialize"),
        ("reviewer", "session"),
        ("reviewer", "decide"),
        ("auditor", "materialize"),
        ("auditor", "session"),
        (None, "finalize"),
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


def test_fail_closed_on_undeclared_decision(net, workspace):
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
    raw = raw.replace(f".{outname}.rota-work", ".<OUT>.rota-work")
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
        if action.kind in ("materialize", "finalize"):
            materialize_workspace(action)
            result = rota.ActionResult(action_id=action.id, kind=action.kind)
        elif action.kind == "session":
            write = [] if action.read_only else [action.workspace]
            session = fake.run_session(
                rota.SessionRequest(
                    agent=action.agent,
                    model=action.model,
                    prompt=action.prompt,
                    permissions=rota.SessionPermissions(
                        read=[env.input, action.workspace], write=write
                    ),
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
                    location=str(common_parent([env.input, env.output])),
                )
            )
            result = rota.ActionResult(
                action_id=action.id,
                kind="decision",
                decision=decided.decision,
                reason=decided.reason,
                usage=decided.usage,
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


def test_multiple_to_links_to_same_target_act_as_alternatives(tmp_path):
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
                "a": {
                    "model": "m/x",
                    "prompt": "a.md",
                    "to": [
                        {"agent": "b", "when": {"contains": "ALPHA"}},
                        {"agent": "b", "when": {"contains": "BETA"}},
                    ],
                },
                "b": {
                    "model": "m/x",
                    "prompt": "b.md",
                    "from": [{"agent": "a"}],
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


def test_independent_copies_and_lineage_isolation(tmp_path):
    from pathlib import Path

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "page.md").write_text("base\n", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name in ("entry", "branch_a", "branch_b"):
        (prompts / f"{name}.md").write_text(f"{name}\n", encoding="utf-8")

    net = rota.load(
        {
            "agents": {
                "entry": {
                    "model": "m/x",
                    "prompt": "entry.md",
                    "to": [{"agent": "branch_a"}, {"agent": "branch_b"}],
                },
                "branch_a": {
                    "model": "m/x",
                    "prompt": "branch_a.md",
                    "from": [{"agent": "entry"}],
                },
                "branch_b": {
                    "model": "m/x",
                    "prompt": "branch_b.md",
                    "from": [{"agent": "entry"}],
                },
            }
        }
    )

    seen_in_b: dict[str, object] = {}

    def run_entry(req):
        ws = Path(req.permissions.write[0])
        (ws / "plan.md").write_text("from entry\n", encoding="utf-8")
        return "FROM_ENTRY"

    def run_a(req):
        ws = Path(req.permissions.write[0])
        (ws / "a.md").write_text("written by a\n", encoding="utf-8")
        return "FROM_A"

    def run_b(req):
        ws = Path(req.permissions.write[0])
        seen_in_b["prompt"] = req.prompt
        seen_in_b["has_a_file"] = (ws / "a.md").exists()
        seen_in_b["has_plan_file"] = (ws / "plan.md").exists()
        (ws / "b.md").write_text("written by b\n", encoding="utf-8")
        return "FROM_B"

    fake = FakeHarness({"entry": run_entry, "branch_a": run_a, "branch_b": run_b})
    out = tmp_path / "dist"
    result = net.run(input=str(docs), output=str(out), prompts=str(prompts), harness=fake)
    assert result.status == "completed", result.error

    # branch_b saw entry's workspace & prompt, NOT branch_a's workspace or prompt.
    assert seen_in_b["has_plan_file"] is True
    assert seen_in_b["has_a_file"] is False
    assert "FROM_ENTRY" in seen_in_b["prompt"]
    assert "FROM_A" not in seen_in_b["prompt"]

    # Final output contains merged files from all terminal branches.
    assert (out / "plan.md").read_text(encoding="utf-8") == "from entry\n"
    assert (out / "a.md").read_text(encoding="utf-8") == "written by a\n"
    assert (out / "b.md").read_text(encoding="utf-8") == "written by b\n"


def test_fan_in_waits_for_all_from_agents_and_joins(tmp_path):
    from pathlib import Path

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "shared.md").write_text("line1\nline2\nline3\n", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name in ("entry", "fast", "slow1", "slow2", "join"):
        (prompts / f"{name}.md").write_text(f"{name}\n", encoding="utf-8")

    # Note: join is defined BEFORE slow2 to verify join still waits for slow2!
    net = rota.load(
        {
            "agents": {
                "entry": {
                    "model": "m/x",
                    "prompt": "entry.md",
                    "to": [{"agent": "fast"}, {"agent": "slow1"}],
                },
                "fast": {
                    "model": "m/x",
                    "prompt": "fast.md",
                    "from": [{"agent": "entry"}],
                    "to": [{"agent": "join"}],
                },
                "slow1": {
                    "model": "m/x",
                    "prompt": "slow1.md",
                    "from": [{"agent": "entry"}],
                    "to": [{"agent": "slow2"}],
                },
                "join": {
                    "model": "m/x",
                    "prompt": "join.md",
                    "from": [{"agent": "fast"}, {"agent": "slow2"}],
                },
                "slow2": {
                    "model": "m/x",
                    "prompt": "slow2.md",
                    "from": [{"agent": "slow1"}],
                    "to": [{"agent": "join"}],
                },
            }
        }
    )

    join_seen: dict[str, object] = {}

    def on_fast(req):
        ws = Path(req.permissions.write[0])
        (ws / "shared.md").write_text("FAST1\nline2\nline3\n", encoding="utf-8")
        (ws / "fast.txt").write_text("f\n", encoding="utf-8")
        return "FAST_OUT"

    def on_slow1(req):
        ws = Path(req.permissions.write[0])
        (ws / "s1.txt").write_text("s1\n", encoding="utf-8")
        return "SLOW1_OUT"

    def on_slow2(req):
        ws = Path(req.permissions.write[0])
        (ws / "shared.md").write_text("line1\nline2\nSLOW3\n", encoding="utf-8")
        (ws / "s2.txt").write_text("s2\n", encoding="utf-8")
        return "SLOW2_OUT"

    def on_join(req):
        ws = Path(req.permissions.write[0])
        join_seen["prompt"] = req.prompt
        join_seen["shared"] = (ws / "shared.md").read_text(encoding="utf-8")
        join_seen["files"] = sorted(p.name for p in ws.iterdir())
        return "JOIN_OUT"

    fake = FakeHarness(
        {
            "entry": "ENTRY_OUT",
            "fast": on_fast,
            "slow1": on_slow1,
            "slow2": on_slow2,
            "join": on_join,
        }
    )
    out = tmp_path / "dist"
    result = net.run(input=str(docs), output=str(out), prompts=str(prompts), harness=fake)
    assert result.status == "completed", result.error

    ran = [r.agent for r in result.trace if r.action == "session"]
    assert ran == ["entry", "fast", "slow1", "slow2", "join"]
    assert join_seen["shared"] == "FAST1\nline2\nSLOW3\n"
    assert join_seen["files"] == ["fast.txt", "s1.txt", "s2.txt", "shared.md"]
    for token in ("ENTRY_OUT", "FAST_OUT", "SLOW1_OUT", "SLOW2_OUT"):
        assert token in join_seen["prompt"]


def test_fan_in_conflict_fails_cleanly(tmp_path):
    from pathlib import Path

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "page.md").write_text("original\n", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name in ("a", "b", "join"):
        (prompts / f"{name}.md").write_text(f"{name}\n", encoding="utf-8")

    net = rota.load(
        {
            "agents": {
                "a": {"model": "m/x", "prompt": "a.md", "to": [{"agent": "join"}]},
                "b": {"model": "m/x", "prompt": "b.md", "to": [{"agent": "join"}]},
                "join": {
                    "model": "m/x",
                    "prompt": "join.md",
                    "from": [{"agent": "a"}, {"agent": "b"}],
                },
            }
        }
    )

    def edit_a(req):
        (Path(req.permissions.write[0]) / "page.md").write_text("from A\n", encoding="utf-8")
        return "a"

    def edit_b(req):
        (Path(req.permissions.write[0]) / "page.md").write_text("from B\n", encoding="utf-8")
        return "b"

    result = net.run(
        input=str(docs),
        output=str(tmp_path / "dist"),
        prompts=str(prompts),
        harness=FakeHarness({"a": edit_a, "b": edit_b}),
    )
    assert result.status == "failed"
    assert result.error is not None
    assert "merge conflict" in result.error.cause


def test_conditional_branch_to_shared_sink_does_not_deadlock(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "p.md").write_text("x", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name in ("gate", "branch_a", "branch_b", "sink"):
        (prompts / f"{name}.md").write_text(f"{name}\n", encoding="utf-8")

    net = rota.load(
        {
            "agents": {
                "gate": {
                    "model": "m/x",
                    "prompt": "gate.md",
                    "decision": ["a", "b"],
                    "to": [
                        {"agent": "branch_a", "when": "a"},
                        {"agent": "branch_b", "when": "b"},
                    ],
                },
                "branch_a": {
                    "model": "m/x",
                    "prompt": "branch_a.md",
                    "from": [{"agent": "gate"}],
                    "to": [{"agent": "sink"}],
                },
                "branch_b": {
                    "model": "m/x",
                    "prompt": "branch_b.md",
                    "from": [{"agent": "gate"}],
                    "to": [{"agent": "sink"}],
                },
                "sink": {
                    "model": "m/x",
                    "prompt": "sink.md",
                    "from": [{"agent": "branch_a"}, {"agent": "branch_b"}],
                },
            }
        }
    )
    fake = FakeHarness({"gate": {"text": "pick a", "decision": "a"}})
    result = net.run(
        input=str(docs), output=str(tmp_path / "dist"), prompts=str(prompts), harness=fake
    )
    assert result.status == "completed"
    ran = [c.agent for c in fake.calls if isinstance(c, rota.SessionRequest)]
    assert ran == ["gate", "branch_a", "sink"]


def test_output_inside_input_rejected(net, workspace):
    with pytest.raises(ConfigError, match="cannot be inside input"):
        net.run(
            input=str(workspace / "docs"),
            output=str(workspace / "docs" / "dist"),
            prompts=str(workspace / "prompts"),
            harness=FakeHarness(),
        )


def test_running_state_result_raises(net, workspace):
    env = RunEnv.build(
        net,
        input=str(workspace / "docs"),
        output=str(workspace / "dist"),
        prompts=str(workspace / "prompts"),
    )
    state = RunState.begin(net, env)
    with pytest.raises(ValueError, match="still running"):
        state.result()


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


def test_independent_branches_actually_execute_in_parallel(tmp_path):
    """A 2-party barrier inside two independent branches would deadlock if
    they ran sequentially; succeeding proves true concurrent execution."""
    import threading
    from pathlib import Path

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "shared.md").write_text("top\nmiddle\nbottom\n", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name in ("a", "b", "join"):
        (prompts / f"{name}.md").write_text(f"{name}\n", encoding="utf-8")

    net = rota.load(
        {
            "agents": {
                "a": {"model": "m/x", "prompt": "a.md", "to": [{"agent": "join"}]},
                "b": {"model": "m/x", "prompt": "b.md", "to": [{"agent": "join"}]},
                "join": {
                    "model": "m/x",
                    "prompt": "join.md",
                    "from": [{"agent": "a"}, {"agent": "b"}],
                },
            }
        }
    )

    barrier = threading.Barrier(2, timeout=2.0)

    def on_a(req):
        barrier.wait()
        ws = Path(req.permissions.write[0])
        (ws / "shared.md").write_text("TOP_A\nmiddle\nbottom\n", encoding="utf-8")
        (ws / "only_a.md").write_text("from a\n", encoding="utf-8")
        return "A_DONE"

    def on_b(req):
        barrier.wait()
        ws = Path(req.permissions.write[0])
        (ws / "shared.md").write_text("top\nmiddle\nBOTTOM_B\n", encoding="utf-8")
        (ws / "only_b.md").write_text("from b\n", encoding="utf-8")
        return "B_DONE"

    join_saw = {}

    def on_join(req):
        ws = Path(req.permissions.write[0])
        join_saw["shared"] = (ws / "shared.md").read_text(encoding="utf-8")
        join_saw["files"] = sorted(p.name for p in ws.iterdir())
        return "JOIN_DONE"

    out = tmp_path / "dist"
    result = net.run(
        input=str(docs),
        output=str(out),
        prompts=str(prompts),
        harness=FakeHarness({"a": on_a, "b": on_b, "join": on_join}),
    )
    assert result.status == "completed", result.error
    assert join_saw["shared"] == "TOP_A\nmiddle\nBOTTOM_B\n"
    assert join_saw["files"] == ["only_a.md", "only_b.md", "shared.md"]
    assert (out / "shared.md").read_text(encoding="utf-8") == "TOP_A\nmiddle\nBOTTOM_B\n"


def test_out_of_order_apply_via_next_actions(tmp_path):
    from pathlib import Path

    from rota.engine import materialize_workspace

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "f.md").write_text("base\n", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name in ("a", "b", "join"):
        (prompts / f"{name}.md").write_text(f"{name}\n", encoding="utf-8")

    net = rota.load(
        {
            "agents": {
                "a": {"model": "m/x", "prompt": "a.md", "to": [{"agent": "join"}]},
                "b": {"model": "m/x", "prompt": "b.md", "to": [{"agent": "join"}]},
                "join": {
                    "model": "m/x",
                    "prompt": "join.md",
                    "from": [{"agent": "a"}, {"agent": "b"}],
                },
            }
        }
    )
    out = tmp_path / "dist"
    env = RunEnv.build(net, input=str(docs), output=str(out), prompts=str(prompts))
    state = RunState.begin(net, env)

    # Wave 1: materialize a and b, apply b BEFORE a.
    batch1 = next_actions(net, state)
    assert [a.agent for a in batch1] == ["a", "b"]
    for act in batch1:
        materialize_workspace(act)
    state = apply(net, state, rota.ActionResult(action_id=batch1[1].id, kind="materialize"))
    # a's outstanding materialize ID must remain unchanged while b advances to session.
    batch_mid = next_actions(net, state)
    assert any(act.id == batch1[0].id and act.kind == "materialize" for act in batch_mid)
    assert any(act.agent == "b" and act.kind == "session" for act in batch_mid)

    state = apply(net, state, rota.ActionResult(action_id=batch1[0].id, kind="materialize"))

    # Finish sessions out-of-order too (b before a).
    sessions = {a.agent: a for a in next_actions(net, state)}
    (Path(sessions["a"].workspace) / "a.txt").write_text("a\n", encoding="utf-8")
    (Path(sessions["b"].workspace) / "b.txt").write_text("b\n", encoding="utf-8")
    state = apply(
        net, state, rota.ActionResult(action_id=sessions["b"].id, kind="session", text="B")
    )
    # join must STILL wait for a!
    assert [a.agent for a in next_actions(net, state)] == ["a"]
    state = apply(
        net, state, rota.ActionResult(action_id=sessions["a"].id, kind="session", text="A")
    )

    # Now join runs and merges both!
    join_mat = next_actions(net, state)
    assert len(join_mat) == 1 and join_mat[0].agent == "join" and join_mat[0].kind == "materialize"
    materialize_workspace(join_mat[0])
    state = apply(net, state, rota.ActionResult(action_id=join_mat[0].id, kind="materialize"))
    join_sess = next_actions(net, state)[0]
    assert (Path(join_sess.workspace) / "a.txt").exists()
    assert (Path(join_sess.workspace) / "b.txt").exists()


def test_cycle_with_multi_sender_handoff_orders_upstream_before_downstream(tmp_path):
    """sd-proto shape: validator rejects to both translator and culler, while
    translator -> culler. translator must run before culler (not in parallel)."""
    from pathlib import Path

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "doc.md").write_text("raw\n", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name in ("surveyor", "translator", "culler", "validator"):
        (prompts / f"{name}.md").write_text(f"{name}\n", encoding="utf-8")

    net = rota.load(
        {
            "agents": {
                "surveyor": {
                    "model": "m/x",
                    "prompt": "surveyor.md",
                    "decision": ["surveyed"],
                    "to": [{"agent": "translator", "when": "surveyed"}],
                },
                "translator": {
                    "model": "m/x",
                    "prompt": "translator.md",
                    "from": [{"agent": "surveyor"}, {"agent": "validator"}],
                    "to": [{"agent": "culler"}],
                },
                "culler": {
                    "model": "m/x",
                    "prompt": "culler.md",
                    "from": [{"agent": "translator"}, {"agent": "validator"}],
                    "to": [{"agent": "validator"}],
                },
                "validator": {
                    "model": "m/x",
                    "prompt": "validator.md",
                    "decision": ["valid", "invalid"],
                    "from": [{"agent": "culler"}],
                    "to": [
                        {"agent": "translator", "when": "invalid"},
                        {"agent": "culler", "when": "invalid"},
                    ],
                },
            }
        }
    )

    def on_translator(req):
        p = Path(req.permissions.write[0]) / "doc.md"
        p.write_text(p.read_text(encoding="utf-8") + "translated\n", encoding="utf-8")
        return "translated"

    def on_culler(req):
        p = Path(req.permissions.write[0]) / "doc.md"
        p.write_text(p.read_text(encoding="utf-8") + "culled\n", encoding="utf-8")
        return "culled"

    fake = FakeHarness(
        {
            "surveyor": {"text": "survey", "decision": "surveyed"},
            "translator": on_translator,
            "culler": on_culler,
            "validator": [
                {"text": "needs another pass", "decision": "invalid"},
                {"text": "looks good", "decision": "valid"},
            ],
        }
    )
    out = tmp_path / "dist"
    result = net.run(input=str(docs), output=str(out), prompts=str(prompts), harness=fake)
    assert result.status == "completed", result.error
    ran = [r.agent for r in result.trace if r.action == "session"]
    assert ran == [
        "surveyor",
        "translator",
        "culler",
        "validator",
        "translator",
        "culler",
        "validator",
    ]
    assert (out / "doc.md").read_text(encoding="utf-8") == (
        "raw\ntranslated\nculled\ntranslated\nculled\n"
    )


def test_self_loop_and_multi_hop_join_waiting(tmp_path):
    """A self-looping branch must finish before a downstream join runs, even
    when another entry branch has already delivered to the join."""
    from pathlib import Path

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "file.txt").write_text("0\n", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name in ("fast", "gate", "worker", "join"):
        (prompts / f"{name}.md").write_text(f"{name}\n", encoding="utf-8")

    net = rota.load(
        {
            "agents": {
                "fast": {"model": "m/x", "prompt": "fast.md", "to": [{"agent": "join"}]},
                "gate": {
                    "model": "m/x",
                    "prompt": "gate.md",
                    "decision": ["go"],
                    "to": [{"agent": "worker", "when": "go"}],
                },
                "worker": {
                    "model": "m/x",
                    "prompt": "worker.md",
                    "from": [{"agent": "gate"}, {"agent": "worker"}],
                    "to": [
                        {"agent": "worker", "when": {"not": {"contains": "DONE"}}},
                        {"agent": "join", "when": {"contains": "DONE"}},
                    ],
                },
                "join": {
                    "model": "m/x",
                    "prompt": "join.md",
                    "from": [{"agent": "fast"}, {"agent": "worker"}],
                },
            }
        }
    )

    def on_fast(req):
        (Path(req.permissions.write[0]) / "fast.txt").write_text("ok\n", encoding="utf-8")
        return "fast"

    def w1(req):
        (Path(req.permissions.write[0]) / "file.txt").write_text("1\n", encoding="utf-8")
        return "pass1"

    def w2(req):
        (Path(req.permissions.write[0]) / "file.txt").write_text("2\n", encoding="utf-8")
        return "DONE"

    join_saw = {}

    def on_join(req):
        ws = Path(req.permissions.write[0])
        join_saw["file"] = (ws / "file.txt").read_text(encoding="utf-8")
        join_saw["fast"] = (ws / "fast.txt").exists()
        return "joined"

    fake = FakeHarness(
        {
            "fast": on_fast,
            "gate": {"text": "ok", "decision": "go"},
            "worker": [w1, w2],
            "join": on_join,
        }
    )
    out = tmp_path / "dist"
    result = net.run(input=str(docs), output=str(out), prompts=str(prompts), harness=fake)
    assert result.status == "completed", result.error
    assert [r.agent for r in result.trace if r.action == "session"] == [
        "fast",
        "gate",
        "worker",
        "worker",
        "join",
    ]
    assert join_saw == {"file": "2\n", "fast": True}
