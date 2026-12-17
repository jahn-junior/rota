"""Config and topology validation tests (M1)."""

from __future__ import annotations

import pytest
import rota
from rota.models import ConfigError

from conftest import DOC_REFINE


def _agents(**overrides):
    base = {
        "a": {"model": "m/x", "prompt": "a.md", "to": [{"agent": "b"}]},
        "b": {"model": "m/x", "prompt": "b.md", "from": [{"agent": "a"}]},
    }
    base.update(overrides)
    return base


def _load(agents, **top):
    return rota.load({"agents": agents, **top})


def test_valid_network_loads(net):
    assert net.name == "doc-refine"
    assert list(net.agents) == ["surveyor", "polisher", "reviewer", "auditor"]
    assert net.entry_agents() == ["surveyor"]
    assert sorted(net.models()) == ["prov/alpha", "prov/beta"]


def test_name_defaults_to_network_without_key():
    net = rota.load({"agents": _agents()})
    assert net.name == "network"


def test_name_falls_back_to_file_stem(tmp_path):
    import yaml

    p = tmp_path / "my-pipeline.yaml"
    p.write_text(yaml.safe_dump({"agents": _agents()}), encoding="utf-8")
    net = rota.load(p)
    assert net.name == "my-pipeline"


def test_empty_optional_top_level_fields_rejected():
    for field in ("name", "harness", "prompts", "input", "output"):
        with pytest.raises(ConfigError, match=field):
            _load(_agents(), **{field: "   "})


def test_extra_top_level_key_rejected():
    with pytest.raises(ConfigError, match="version"):
        _load(_agents(), version=1)


def test_extra_agent_key_rejected():
    agents = {
        "a": {"model": "m/x", "prompt": "a.md", "system": "nope", "to": [{"agent": "b"}]},
        "b": {"model": "m/x", "prompt": "b.md", "from": [{"agent": "a"}]},
    }
    with pytest.raises(ConfigError, match="system"):
        _load(agents)


def test_missing_model_or_prompt_rejected():
    with pytest.raises(ConfigError, match="model"):
        _load({"a": {"prompt": "a.md"}, "b": {"model": "m/x", "prompt": "b.md"}})


def test_empty_agents_rejected():
    with pytest.raises(ConfigError, match="at least one agent"):
        rota.load({"agents": {}})


def test_unknown_link_agent():
    agents = {
        "a": {"model": "m/x", "prompt": "a.md", "to": [{"agent": "ghost"}]},
    }
    with pytest.raises(ConfigError, match="unknown agent 'ghost'"):
        _load(agents)


def test_unmirrored_to_rejected():
    agents = {
        "a": {"model": "m/x", "prompt": "a.md", "to": [{"agent": "b"}]},
        "b": {"model": "m/x", "prompt": "b.md"},  # missing from
    }
    with pytest.raises(ConfigError, match="does not declare `from: agent: 'a'`"):
        _load(agents)


def test_unmirrored_from_rejected():
    agents = {
        "a": {"model": "m/x", "prompt": "a.md"},
        "b": {"model": "m/x", "prompt": "b.md", "from": [{"agent": "a"}]},  # missing to
    }
    with pytest.raises(ConfigError, match="does not declare `to: agent: 'b'`"):
        _load(agents)


def test_no_entry_agents_rejected():
    agents = {
        "a": {"model": "m/x", "prompt": "a.md", "from": [{"agent": "b"}], "to": [{"agent": "b"}]},
        "b": {"model": "m/x", "prompt": "b.md", "from": [{"agent": "a"}], "to": [{"agent": "a"}]},
    }
    with pytest.raises(ConfigError, match="no entry agent"):
        _load(agents)


def test_hyphenated_agent_names_allowed():
    net = _load({"doc-refine": {"model": "m/x", "prompt": "a.md"}})
    assert list(net.agents) == ["doc-refine"]


def test_whitespace_or_empty_agent_name_rejected():
    for bad in ("", " ", "bad name", "bad\nname"):
        with pytest.raises(ConfigError, match="whitespace"):
            _load({bad: {"model": "m/x", "prompt": "a.md"}})


def test_duplicate_decision_values_rejected():
    with pytest.raises(ConfigError, match="duplicate"):
        _load(
            {
                "gate": {"model": "m/x", "prompt": "a.md", "decision": ["valid", "valid"]},
            }
        )


def test_string_when_requires_sender_decision():
    agents = {
        "a": {"model": "m/x", "prompt": "a.md", "to": [{"agent": "b", "when": "valid"}]},
        "b": {"model": "m/x", "prompt": "b.md", "from": [{"agent": "a"}]},
    }
    with pytest.raises(ConfigError, match="declares no `decision:` list"):
        _load(agents)


def test_string_when_must_be_in_vocabulary():
    agents = {
        "gate": {
            "model": "m/x",
            "prompt": "a.md",
            "decision": ["valid", "invalid"],
            "to": [{"agent": "b", "when": "maybe"}],
        },
        "b": {"model": "m/x", "prompt": "b.md", "from": [{"agent": "gate"}]},
    }
    with pytest.raises(ConfigError, match="not one of agent 'gate''s decision values"):
        _load(agents)


def test_when_on_from_rejected():
    agents = {
        "gate": {
            "model": "m/x",
            "prompt": "a.md",
            "decision": ["valid", "invalid"],
            "to": [{"agent": "b"}],
        },
        "b": {"model": "m/x", "prompt": "b.md", "from": [{"agent": "gate", "when": "valid"}]},
    }
    with pytest.raises(ConfigError, match="Extra inputs are not permitted"):
        _load(agents)


def test_bad_regex_rejected():
    with pytest.raises(ConfigError, match="regex"):
        _load(
            {
                "a": {
                    "model": "m/x",
                    "prompt": "a.md",
                    "to": [{"agent": "b", "when": {"matches": "["}}],
                },
                "b": {
                    "model": "m/x",
                    "prompt": "b.md",
                    "from": [{"agent": "a"}],
                },
            }
        )


def test_condition_needs_exactly_one_key():
    with pytest.raises(ConfigError, match="exactly one"):
        _load(
            {
                "a": {
                    "model": "m/x",
                    "prompt": "a.md",
                    "to": [{"agent": "b", "when": {"contains": "x", "equals": "y"}}],
                },
                "b": {"model": "m/x", "prompt": "b.md", "from": [{"agent": "a"}]},
            }
        )


def test_load_from_path(tmp_path):
    import yaml

    p = tmp_path / "rota.yaml"
    p.write_text(yaml.safe_dump(DOC_REFINE), encoding="utf-8")
    net = rota.load(p)
    assert net.name == "doc-refine"
    assert net.source == p


def test_load_missing_file():
    with pytest.raises(ConfigError, match="not found"):
        rota.load("/nonexistent/rota.yaml")


def test_inspect_renders_graph(net):
    text = net.inspect()
    assert "doc-refine" in text
    assert "surveyor -> polisher" in text
    assert "reviewer [valid|invalid] -> polisher (when: invalid), auditor (when: valid)" in text
    assert "auditor -> <sink>" in text


def test_inspect_renders_nested_conditions():
    n = rota.load(
        {
            "agents": {
                "a": {
                    "model": "m/x",
                    "prompt": "a.md",
                    "to": [{"agent": "b", "when": {"not": {"contains": "STOP"}}}],
                },
                "b": {"model": "m/x", "prompt": "b.md", "from": [{"agent": "a"}]},
            }
        }
    )
    assert "a -> b (when: not(contains='STOP'))" in n.inspect()


def test_self_loop_must_be_mirrored():
    # Mirrored self-loop with an entry feeding it: valid.
    good = {
        "entry": {"model": "m/x", "prompt": "e.md", "to": [{"agent": "loopy"}]},
        "loopy": {
            "model": "m/x",
            "prompt": "l.md",
            "decision": ["again", "done"],
            "from": [{"agent": "entry"}, {"agent": "loopy"}],
            "to": [{"agent": "loopy", "when": "again"}, {"agent": "done_sink", "when": "done"}],
        },
        "done_sink": {"model": "m/x", "prompt": "d.md", "from": [{"agent": "loopy"}]},
    }
    net = rota.load({"agents": good})
    assert net.entry_agents() == ["entry"]

    # Self-loop listed in `to` but not in `from`: pairing error.
    bad = {
        "entry": {"model": "m/x", "prompt": "e.md", "to": [{"agent": "loopy"}]},
        "loopy": {
            "model": "m/x",
            "prompt": "l.md",
            "decision": ["again", "done"],
            "from": [{"agent": "entry"}],
            "to": [{"agent": "loopy", "when": "again"}],
        },
    }
    with pytest.raises(ConfigError, match="does not declare `from: agent: 'loopy'`"):
        rota.load({"agents": bad})
